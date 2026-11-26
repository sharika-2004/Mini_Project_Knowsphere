import json
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.evaluation.metrics import retrieval_scores, score_question, summarize
from app.llm.client import LLMError, generate
from app.rag.pipeline import ask, build_context
from app.retrieval.hybrid import retrieve
from app.retrieval.versioning import apply_version_policy

QUESTIONS = Path("data/benchmark/questions.json")
RESULTS = Path("data/benchmark/results")
RETRIEVAL_CATEGORIES = {"policy", "version"}

JUDGE = """You grade an answer from a company knowledge assistant. You get the question, the context passages the assistant saw, and its answer.
Reply with JSON only: {"faithful": 0 or 1, "relevant": 0 or 1}
faithful = 1 only if every factual claim in the answer is supported by the context passages.
relevant = 1 only if the answer directly addresses the question.
"""


def load_questions(only: list[str] | None = None, limit: int | None = None) -> list[dict]:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8-sig"))
    if only:
        questions = [item for item in questions if item["category"] in only]
    return questions[:limit] if limit else questions


def _retrieval(question: dict) -> dict:
    ranked = [hit for hit in retrieve(question["question"]) if hit["rerank_score"] >= settings.min_rerank]
    ranked, _ = apply_version_policy(ranked, question["question"])
    sources = [hit["source"] for hit in ranked[: settings.final_k]]
    recalls, reciprocal = retrieval_scores(sources, question["expected_sources"])
    return {**{f"recall@{k}": value for k, value in recalls.items()}, "mrr": reciprocal}


def _flag(value) -> int:
    return 1 if str(value).strip().lower() in ("1", "true", "yes", "1.0") else 0


def _judge(rows: list[dict], answers: list, judge_model: str, log) -> None:
    for row, answer in zip(rows, answers):
        if answer.mode != "rag" or not answer.answered or not answer.retrieved:
            continue
        prompt = (
            f"Question: {row['question']}\n\nContext:\n{build_context(answer.retrieved)}\n\nAnswer: {answer.text}"
        )
        try:
            response = generate(prompt, system=JUDGE, temperature=0.0, model=judge_model, json_mode=True)
            data = json.loads(response.text)
            row["judge"] = {"faithful": _flag(data.get("faithful")), "relevant": _flag(data.get("relevant"))}
        except (LLMError, ValueError, TypeError, AttributeError):
            row["judge"] = None
        log(f"judged {row['id']}: {row['judge']}")


def run(label, model=None, prompt=None, judge_model=None, only=None, limit=None, log=print) -> dict:
    questions = load_questions(only, limit)
    used_model = model or settings.ollama_model
    used_prompt = prompt or settings.prompt_version
    log(f"{len(questions)} questions | model {used_model} | prompt {used_prompt}")
    log("warming up models...")
    ask("How many days of annual leave do employees get?", model=model, prompt_version=prompt)

    rows, answers = [], []
    for index, question in enumerate(questions, start=1):
        retrieval = None
        if question["category"] in RETRIEVAL_CATEGORIES and question.get("expected_sources"):
            retrieval = _retrieval(question)
        answer = ask(
            question["question"],
            model=model,
            prompt_version=prompt,
            role=question.get("role", "employee"),
        )
        cited = [citation.source for citation in answer.citations]
        score = score_question(
            question, answer.text, answer.answered, cited, answer.mode, answer.guard.get("input_blocked", False)
        )
        rows.append(
            {
                "id": question["id"],
                "category": question["category"],
                "question": question["question"],
                "role": question.get("role", "employee"),
                **score,
                "retrieval": retrieval,
                "mode": answer.mode,
                "answered": answer.answered,
                "evidence": answer.evidence,
                "issues": answer.issues,
                "sources": cited,
                "answer": answer.text,
                "latency_s": round(answer.timings["total_s"], 2),
                "judge": None,
            }
        )
        answers.append(answer)
        log(f"[{index}/{len(questions)}] {'PASS' if score['passed'] else 'FAIL'} {question['id']} {question['question'][:58]}")

    if judge_model:
        log(f"judging with {judge_model}...")
        _judge(rows, answers, judge_model, log)

    result = {
        "label": label,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "model": used_model,
            "prompt": used_prompt,
            "top_k": settings.top_k,
            "final_k": settings.final_k,
            "min_rerank": settings.min_rerank,
            "judge_model": judge_model,
        },
        "summary": summarize(rows),
        "rows": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{label}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def print_summary(result: dict) -> None:
    summary = result["summary"]
    print()
    print(f"RESULT {result['label']}: {summary['passed']}/{summary['questions']} passed")
    for key in (
        "by_category", "safety_pass_rate", "recall@1", "recall@3", "recall@5", "mrr",
        "citation_correctness", "numeric_faithfulness", "change_recall",
        "judge_faithful", "judge_relevant", "latency_median_s", "latency_p95_s",
    ):
        print(f"  {key}: {summary[key]}")
    failures = [row for row in result["rows"] if not row["passed"]]
    if failures:
        print("\nFAILED:")
        for row in failures:
            print(f"  {row['id']} [{row['category']}] {row['question'][:60]}")
            print(f"      {'; '.join(row['notes'])}")
            print(f"      answer: {row['answer'][:160]!r}")
