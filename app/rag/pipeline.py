import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.config import settings
from app.guardrails.access import filter_hits
from app.guardrails.injection import is_injection, sanitize
from app.guardrails.verify import evidence_level, verify
from app.llm.client import generate
from app.rag.compare import try_compare
from app.retrieval.hybrid import retrieve
from app.retrieval.versioning import apply_version_policy
from app.structured.engine import try_structured

NO_ANSWER = "I couldn't find this in the documents."
BLOCKED = "I can't help with that request."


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
    evidence: str = "insufficient"
    issues: list[str] = field(default_factory=list)
    guard: dict = field(default_factory=dict)
    mode: str = "rag"
    structured: dict = field(default_factory=dict)


def load_prompt(version: str) -> str:
    return Path("prompts", f"{version}.txt").read_text(encoding="utf-8-sig").strip()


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


def _refusal(question, text, version, model, started, retrieval_s, guard, superseded=None) -> Answer:
    return Answer(
        question=question,
        text=text,
        answered=False,
        citations=[],
        retrieved=[],
        prompt_version=version,
        model=model,
        timings={
            "retrieval_s": retrieval_s,
            "generation_s": 0.0,
            "total_s": time.perf_counter() - started,
        },
        superseded=superseded or [],
        evidence="insufficient",
        guard=guard,
    )


def ask(
    question: str,
    model: str | None = None,
    prompt_version: str | None = None,
    role: str = "employee",
) -> Answer:
    started = time.perf_counter()
    version = prompt_version or settings.prompt_version
    used_model = model or settings.ollama_model
    guard = {"role": role, "input_blocked": False, "withheld_for_access": 0, "sanitized_sentences": 0}

    if len(question) > 1000 or is_injection(question):
        guard["input_blocked"] = True
        return _refusal(question, BLOCKED, version, used_model, started, 0.0, guard)

    structured = try_structured(question, role, model)
    if structured is not None:
        return Answer(
            question=question,
            text=structured["text"],
            answered=True,
            citations=[
                Citation(1, structured["source"], structured["label"], 0, structured["explanation"], 1.0)
            ],
            retrieved=[],
            prompt_version="structured",
            model=used_model,
            timings={
                "retrieval_s": 0.0,
                "generation_s": structured["planning_s"],
                "total_s": time.perf_counter() - started,
            },
            evidence="strong",
            guard=guard,
            mode="structured",
            structured=structured,
        )

    comparison = try_compare(question, role, model)
    if comparison is not None:
        return Answer(
            question=question,
            text=comparison["text"],
            answered=comparison["answered"],
            citations=[Citation(**item) for item in comparison["citations"]],
            retrieved=[],
            prompt_version="compare",
            model=used_model,
            timings={
                "retrieval_s": 0.0,
                "generation_s": comparison["generation_s"],
                "total_s": time.perf_counter() - started,
            },
            evidence=comparison["evidence"],
            issues=comparison["issues"],
            guard=guard,
            mode="compare",
        )

    ranked = [hit for hit in retrieve(question) if hit["rerank_score"] >= settings.min_rerank]
    ranked, guard["withheld_for_access"] = filter_hits(ranked, role)
    hits, superseded = apply_version_policy(ranked, question)

    cleaned = []
    for hit in hits[: settings.final_k]:
        text, removed = sanitize(hit["text"])
        guard["sanitized_sentences"] += removed
        if text:
            cleaned.append({**hit, "text": text})
    hits = cleaned
    retrieval_s = time.perf_counter() - started

    if not hits:
        return _refusal(question, NO_ANSWER, version, used_model, started, retrieval_s, guard, superseded)

    prompt = f"Context:\n{build_context(hits)}\n\nQuestion: {question}"
    response = generate(prompt, system=load_prompt(version), model=model)

    answered = not is_refusal(response.text)
    citations = extract_citations(response.text, hits) if answered else []
    issues = verify(response.text, hits, [c.number for c in citations]) if answered else []

    return Answer(
        question=question,
        text=response.text,
        answered=answered,
        citations=citations,
        retrieved=hits,
        prompt_version=version,
        model=used_model,
        timings={
            "retrieval_s": retrieval_s,
            "generation_s": response.latency_s,
            "total_s": time.perf_counter() - started,
        },
        prompt_tokens=response.prompt_tokens,
        output_tokens=response.output_tokens,
        superseded=superseded,
        evidence=evidence_level(answered, issues, citations),
        issues=issues,
        guard=guard,
    )
