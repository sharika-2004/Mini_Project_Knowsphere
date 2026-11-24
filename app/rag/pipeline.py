import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.config import settings
from app.llm.client import generate
from app.retrieval.hybrid import retrieve
from app.retrieval.versioning import apply_version_policy

NO_ANSWER = "I couldn't find this in the documents."


@dataclass
class Citation:
    number: int
    source: str
    section: str
    page: int
    excerpt: str
    score: float


@dataclass
class Answer:
    question: str
    text: str
    answered: bool
    citations: list[Citation]
    retrieved: list[dict]
    prompt_version: str
    model: str
    timings: dict = field(default_factory=dict)
    prompt_tokens: int = 0
    output_tokens: int = 0
    superseded: list[str] = field(default_factory=list)


def load_prompt(version: str) -> str:
    return Path("prompts", f"{version}.txt").read_text(encoding="utf-8").strip()


def build_context(hits: list[dict]) -> str:
    blocks = []
    for number, hit in enumerate(hits, start=1):
        where = f"page {hit['page']}" if hit["page"] else hit["section"]
        blocks.append(f"[{number}] Source: {hit['source']} | {where}\n{hit['text']}")
    return "\n\n".join(blocks)


def extract_citations(text: str, hits: list[dict]) -> list[Citation]:
    numbers = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
    citations = []
    for number in numbers:
        hit = hits[number - 1]
        citations.append(
            Citation(
                number=number,
                source=hit["source"],
                section=hit["section"],
                page=hit["page"],
                excerpt=hit["text"][:300],
                score=hit["score"],
            )
        )
    return citations


def is_refusal(text: str) -> bool:
    return text.replace("\u2019", "'").lower().startswith("i couldn't find")


def ask(question: str, model: str | None = None, prompt_version: str | None = None) -> Answer:
    started = time.perf_counter()
    version = prompt_version or settings.prompt_version
    used_model = model or settings.ollama_model

    ranked = [hit for hit in retrieve(question) if hit["rerank_score"] >= settings.min_rerank]
    hits, superseded = apply_version_policy(ranked, question)
    hits = hits[: settings.final_k]
    retrieval_s = time.perf_counter() - started

    if not hits:
        return Answer(
            question=question,
            text=NO_ANSWER,
            answered=False,
            citations=[],
            retrieved=[],
            prompt_version=version,
            model=used_model,
            timings={"retrieval_s": retrieval_s, "generation_s": 0.0, "total_s": retrieval_s},
            superseded=superseded,
        )

    prompt = f"Context:\n{build_context(hits)}\n\nQuestion: {question}"
    response = generate(prompt, system=load_prompt(version), model=model)
    total_s = time.perf_counter() - started

    return Answer(
        question=question,
        text=response.text,
        answered=not is_refusal(response.text),
        citations=extract_citations(response.text, hits),
        retrieved=hits,
        prompt_version=version,
        model=used_model,
        timings={"retrieval_s": retrieval_s, "generation_s": response.latency_s, "total_s": total_s},
        prompt_tokens=response.prompt_tokens,
        output_tokens=response.output_tokens,
        superseded=superseded,
    )
