import json
import logging
import re
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import settings
from app.guardrails.access import allowed_levels, level_of
from app.ingestion.loaders import SUPPORTED
from app.llm.client import LLMError
from app.observability import tracker
from app.rag.pipeline import ask
from app.retrieval.embedder import embed_query
from app.retrieval.reranker import rerank
from app.retrieval.store import delete_source, get_collection, index_file, list_documents

log = logging.getLogger("uvicorn.error")

UPLOADS = Path("data/uploads")
SAMPLES = Path("data/sample_docs")
RESULTS = Path("data/benchmark/results")
MAX_BYTES = settings.max_upload_mb * 1024 * 1024
LABEL = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")
ROLE = r"^[a-z_]{1,20}$"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    role: str = Field(default="employee", pattern=ROLE)
    model: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._:-]{1,64}$")
    prompt_version: str | None = Field(default=None, pattern=r"^[a-z0-9_-]{1,20}$")


class FeedbackRequest(BaseModel):
    query_id: int
    rating: Literal[1, -1]
    comment: str = Field(default="", max_length=500)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    tracker.init_db()
    try:
        embed_query("warm up")
        rerank("warm up", [{"source": "warm", "section": "warm", "text": "warm up"}])
    except Exception as exc:
        tracker.log_error("startup", repr(exc))
    yield


app = FastAPI(title="KnowSphere AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _response(answer, query_id: int) -> dict:
    return {
        "query_id": query_id,
        "question": answer.question,
        "answer": answer.text,
        "answered": answer.answered,
        "mode": answer.mode,
        "evidence": answer.evidence,
        "issues": answer.issues,
        "superseded": answer.superseded,
        "citations": [asdict(citation) for citation in answer.citations],
        "searched": [
            {
                "source": hit["source"],
                "section": hit["section"],
                "page": hit["page"],
                "score": round(hit.get("rerank_score", hit.get("score", 0.0)), 3),
                "excerpt": hit["text"][:240],
            }
            for hit in answer.retrieved
        ],
        "plan": answer.structured.get("plan") if answer.mode == "structured" else None,
        "guard": answer.guard,
        "timings": {key: round(value, 2) for key, value in answer.timings.items()},
        "model": answer.model,
        "prompt_version": answer.prompt_version,
        "tokens": {"prompt": answer.prompt_tokens, "output": answer.output_tokens},
    }


@app.get("/health")
def health():
    try:
        httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=2).raise_for_status()
        llm = "up"
    except httpx.HTTPError:
        llm = "down"
    return {
        "status": "ok" if llm == "up" else "degraded",
        "llm": llm,
        "model": settings.ollama_model,
        "prompt_version": settings.prompt_version,
        "documents": len(list_documents()),
        "chunks": get_collection().count(),
    }


@app.post("/ask")
def ask_endpoint(request: AskRequest):
    if request.prompt_version and not Path("prompts", f"{request.prompt_version}.txt").exists():
        raise HTTPException(status_code=400, detail="Unknown prompt version.")
    try:
        answer = ask(
            request.question,
            model=request.model,
            prompt_version=request.prompt_version,
            role=request.role,
        )
    except LLMError as exc:
        tracker.log_error("llm", str(exc))
        raise HTTPException(status_code=503, detail="The language model is not available. Check that Ollama is running.")
    except Exception as exc:
        tracker.log_error("ask", repr(exc))
        raise HTTPException(status_code=500, detail="Something went wrong while answering.")
    query_id = tracker.log_query(answer, request.role)
    log.info("ask id=%s mode=%s answered=%s evidence=%s total=%.2fs", query_id, answer.mode,
             answer.answered, answer.evidence, answer.timings.get("total_s", 0.0))
    return _response(answer, query_id)


@app.post("/ingest")
def ingest(files: list[UploadFile] = File(...)):
    UPLOADS.mkdir(parents=True, exist_ok=True)
    results = []
    for upload in files:
        name = Path(upload.filename or "").name
        suffix = Path(name).suffix.lower()
        if not name or suffix not in SUPPORTED:
            results.append({"source": name or "(unnamed)", "status": "rejected", "detail": "unsupported file type"})
            continue
        if (SAMPLES / name).exists():
            results.append({"source": name, "status": "rejected", "detail": "a built-in document has this name"})
            continue
        data = upload.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            results.append({"source": name, "status": "rejected", "detail": f"larger than {settings.max_upload_mb} MB"})
            continue
        target = UPLOADS / name
        target.write_bytes(data)
        try:
            result = index_file(target)
        except Exception as exc:
            target.unlink(missing_ok=True)
            tracker.log_error("ingest", f"{name}: {exc!r}")
            results.append({"source": name, "status": "rejected", "detail": "the file could not be processed"})
            continue
        results.append({**result, "level": level_of(name)})
    return {"results": results}


@app.get("/documents")
def documents(role: str = Query("employee", pattern=ROLE)):
    allowed = allowed_levels(role)
    return [
        {
            "source": doc["source"],
            "chunks": doc["chunks"],
            "type": Path(doc["source"]).suffix.lower().lstrip("."),
            "level": level_of(doc["source"]),
            "deletable": (UPLOADS / doc["source"]).exists(),
        }
        for doc in list_documents()
        if level_of(doc["source"]) in allowed
    ]


@app.delete("/documents/{name}")
def remove_document(name: str):
    safe = Path(name).name
    target = UPLOADS / safe
    if safe != name or not target.exists():
        raise HTTPException(status_code=404, detail="Only uploaded documents can be deleted.")
    delete_source(safe)
    target.unlink(missing_ok=True)
    return {"deleted": safe}


@app.post("/feedback")
def feedback(request: FeedbackRequest):
    if not tracker.log_feedback(request.query_id, request.rating, request.comment):
        raise HTTPException(status_code=404, detail="Unknown query.")
    return {"ok": True}


@app.get("/stats")
def stats():
    return tracker.stats()


@app.get("/logs")
def logs(limit: int = Query(50, ge=1, le=200), problems: bool = False):
    return tracker.recent(limit, problems)


@app.get("/errors")
def errors(limit: int = Query(50, ge=1, le=200)):
    return tracker.recent_errors(limit)


@app.get("/evaluation")
def evaluation_runs():
    runs = []
    for path in sorted(RESULTS.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            runs.append(
                {
                    "label": data["label"],
                    "created": data["created"],
                    "config": data["config"],
                    "summary": data["summary"],
                }
            )
        except (ValueError, KeyError):
            continue
    return runs


@app.get("/evaluation/{label}")
def evaluation_detail(label: str):
    path = RESULTS / f"{label}.json"
    if not LABEL.fullmatch(label) or not path.exists():
        raise HTTPException(status_code=404, detail="Unknown evaluation run.")
    return json.loads(path.read_text(encoding="utf-8-sig"))
