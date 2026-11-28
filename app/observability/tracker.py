import json
import re
import sqlite3
import statistics
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?\d{5}[\s-]?\d{5}(?!\d)")

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    question TEXT NOT NULL,
    role TEXT NOT NULL,
    mode TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    answered INTEGER NOT NULL,
    evidence TEXT NOT NULL,
    blocked INTEGER NOT NULL,
    answer TEXT NOT NULL,
    sources TEXT NOT NULL,
    issues TEXT NOT NULL,
    guard TEXT NOT NULL,
    retrieval_s REAL,
    generation_s REAL,
    total_s REAL,
    prompt_tokens INTEGER,
    output_tokens INTEGER
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    query_id INTEGER NOT NULL,
    rating INTEGER NOT NULL,
    comment TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    stage TEXT NOT NULL,
    message TEXT NOT NULL
);
"""

PROBLEMS = (
    "WHERE answered = 0 OR evidence != 'strong' "
    "OR id IN (SELECT query_id FROM feedback WHERE rating < 0)"
)


def mask_pii(text: str) -> str:
    return PHONE.sub("[phone]", EMAIL.sub("[email]", text))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _db():
    path = Path(settings.log_db)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db() -> None:
    with _db() as db:
        db.executescript(SCHEMA)


def log_query(answer, role: str) -> int:
    sources = sorted({citation.source for citation in answer.citations})
    timings = answer.timings
    with _db() as db:
        cursor = db.execute(
            "INSERT INTO queries (ts, question, role, mode, model, prompt_version, answered, evidence, "
            "blocked, answer, sources, issues, guard, retrieval_s, generation_s, total_s, "
            "prompt_tokens, output_tokens) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                _now(),
                mask_pii(answer.question),
                role,
                answer.mode,
                answer.model,
                answer.prompt_version,
                int(answer.answered),
                answer.evidence,
                int(bool(answer.guard.get("input_blocked"))),
                mask_pii(answer.text),
                json.dumps(sources),
                json.dumps(answer.issues),
                json.dumps(answer.guard),
                timings.get("retrieval_s"),
                timings.get("generation_s"),
                timings.get("total_s"),
                answer.prompt_tokens,
                answer.output_tokens,
            ),
        )
        query_id = cursor.lastrowid
    return query_id


def log_feedback(query_id: int, rating: int, comment: str) -> bool:
    with _db() as db:
        if db.execute("SELECT 1 FROM queries WHERE id = ?", (query_id,)).fetchone() is None:
            return False
        db.execute(
            "INSERT INTO feedback (ts, query_id, rating, comment) VALUES (?,?,?,?)",
            (_now(), query_id, rating, mask_pii(comment)),
        )
    return True


def log_error(stage: str, message: str) -> None:
    with _db() as db:
        db.execute(
            "INSERT INTO errors (ts, stage, message) VALUES (?,?,?)",
            (_now(), stage, mask_pii(message)[:500]),
        )


def _average(values: list[float]):
    return round(sum(values) / len(values), 2) if values else None


def stats() -> dict:
    with _db() as db:
        rows = db.execute(
            "SELECT mode, answered, evidence, blocked, total_s, retrieval_s, generation_s, "
            "prompt_tokens, output_tokens FROM queries"
        ).fetchall()
        up = db.execute("SELECT COUNT(*) FROM feedback WHERE rating > 0").fetchone()[0]
        down = db.execute("SELECT COUNT(*) FROM feedback WHERE rating < 0").fetchone()[0]
        errors = db.execute("SELECT COUNT(*) FROM errors").fetchone()[0]

    total = len(rows)
    latencies = [row["total_s"] for row in rows if row["total_s"] is not None]
    by_mode: dict[str, int] = {}
    by_evidence: dict[str, int] = {}
    for row in rows:
        by_mode[row["mode"]] = by_mode.get(row["mode"], 0) + 1
        by_evidence[row["evidence"]] = by_evidence.get(row["evidence"], 0) + 1

    return {
        "total_queries": total,
        "answered_rate": round(sum(row["answered"] for row in rows) / total, 3) if total else None,
        "blocked": sum(row["blocked"] for row in rows),
        "by_mode": by_mode,
        "by_evidence": by_evidence,
        "latency_median_s": round(statistics.median(latencies), 2) if latencies else None,
        "latency_p95_s": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2) if latencies else None,
        "avg_retrieval_s": _average([row["retrieval_s"] for row in rows if row["retrieval_s"] is not None]),
        "avg_generation_s": _average([row["generation_s"] for row in rows if row["generation_s"] is not None]),
        "prompt_tokens": sum(row["prompt_tokens"] or 0 for row in rows),
        "output_tokens": sum(row["output_tokens"] or 0 for row in rows),
        "feedback_up": up,
        "feedback_down": down,
        "errors": errors,
    }


def recent(limit: int = 50, only_problems: bool = False) -> list[dict]:
    where = PROBLEMS if only_problems else ""
    with _db() as db:
        rows = db.execute(
            "SELECT *, (SELECT rating FROM feedback WHERE feedback.query_id = queries.id "
            f"ORDER BY feedback.id DESC LIMIT 1) AS rating FROM queries {where} ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        for key in ("sources", "issues", "guard"):
            item[key] = json.loads(item[key])
        item["answered"] = bool(item["answered"])
        item["blocked"] = bool(item["blocked"])
        result.append(item)
    return result


def recent_errors(limit: int = 50) -> list[dict]:
    with _db() as db:
        rows = db.execute("SELECT * FROM errors ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in rows]
