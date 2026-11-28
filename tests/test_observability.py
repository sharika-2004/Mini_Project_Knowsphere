from types import SimpleNamespace

import pytest

from app.config import settings
from app.observability import tracker


@pytest.fixture(autouse=True)
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "log_db", str(tmp_path / "test.db"))
    tracker.init_db()


def _answer(answered=True, evidence="strong", blocked=False, text="22 days [1]"):
    return SimpleNamespace(
        question="How many days? call 9876543210",
        text=text,
        answered=answered,
        mode="rag",
        model="m",
        prompt_version="v2",
        evidence=evidence,
        issues=[],
        guard={"input_blocked": blocked},
        citations=[SimpleNamespace(source="policy.docx")],
        timings={"retrieval_s": 1.0, "generation_s": 2.0, "total_s": 3.0},
        prompt_tokens=100,
        output_tokens=20,
    )


def test_mask_email():
    assert tracker.mask_pii("write to a.b@corp.example now") == "write to [email] now"


def test_mask_phone():
    assert tracker.mask_pii("call 9876543210 or +91 98765 43210") == "call [phone] or [phone]"


def test_dates_and_ids_are_not_masked():
    text = "employee ABC1017 joined 2024-07-13 for INR 100,000"
    assert tracker.mask_pii(text) == text


def test_log_query_and_stats():
    tracker.log_query(_answer(), "employee")
    tracker.log_query(_answer(answered=False, evidence="insufficient"), "hr")
    stats = tracker.stats()
    assert stats["total_queries"] == 2
    assert stats["answered_rate"] == 0.5
    assert stats["latency_median_s"] == 3.0
    assert stats["prompt_tokens"] == 200
    stored = tracker.recent(1)[0]["question"]
    assert "[phone]" in stored and "9876543210" not in stored


def test_feedback_for_unknown_query_is_rejected():
    assert tracker.log_feedback(999, 1, "") is False


def test_feedback_is_counted():
    query_id = tracker.log_query(_answer(), "employee")
    assert tracker.log_feedback(query_id, -1, "wrong")
    assert tracker.stats()["feedback_down"] == 1
    assert tracker.recent(1)[0]["rating"] == -1


def test_problem_filter_includes_refusals_weak_evidence_and_thumbs_down():
    good = tracker.log_query(_answer(), "employee")
    tracker.log_query(_answer(answered=False, evidence="insufficient"), "employee")
    tracker.log_query(_answer(evidence="partial"), "employee")
    assert len(tracker.recent(10, only_problems=True)) == 2
    tracker.log_feedback(good, -1, "")
    assert len(tracker.recent(10, only_problems=True)) == 3
