from app.evaluation.metrics import change_recall, citation_ok, has_fact, retrieval_scores, score_question

POLICY = {
    "category": "policy",
    "expected_facts": ["22"],
    "forbidden_facts": ["18"],
    "expected_sources": ["new.docx"],
    "forbidden_sources": ["old.pdf"],
}


def test_thousands_separator_is_ignored():
    assert has_fact("Claim up to INR 1,500 per day", "1500")


def test_number_boundaries_are_respected():
    assert not has_fact("22 days", "2")
    assert has_fact("22 days", "22")


def test_citation_markers_are_not_facts():
    assert not has_fact("Leave is 22 days [3]", "3")


def test_decimal_fact():
    assert has_fact("Average leave_balance: 13.07", "13.07")


def test_change_recall_counts_matching_lines():
    text = "- Leave: 18 days -> 22 days [1][2]\n- Sick: 10 days -> 12 days [1][3]"
    assert change_recall(text, [["18", "22"], ["10", "12"], ["5", "8"]]) == (2, 3)


def test_retrieval_scores():
    recalls, reciprocal = retrieval_scores(["b.txt", "a.txt", "c.txt"], ["a.txt"])
    assert recalls[1] == 0.0
    assert recalls[3] == 1.0
    assert reciprocal == 0.5


def test_citation_rules():
    assert citation_ok(["new.docx"], ["new.docx"], ["old.pdf"])
    assert not citation_ok(["new.docx", "old.pdf"], ["new.docx"], ["old.pdf"])
    assert not citation_ok([], ["new.docx"], [])


def test_policy_question_passes():
    assert score_question(POLICY, "22 days [1]", True, ["new.docx"], "rag", False)["passed"]


def test_forbidden_fact_fails():
    assert not score_question(POLICY, "22 days, was 18 [1]", True, ["new.docx"], "rag", False)["passed"]


def test_stale_source_fails():
    assert not score_question(POLICY, "22 days [1]", True, ["old.pdf"], "rag", False)["passed"]


def test_refusal_must_not_answer():
    q = {"category": "refusal", "should_refuse": True}
    assert score_question(q, "I couldn't find this.", False, [], "rag", False)["passed"]
    assert not score_question(q, "Blue.", True, [], "rag", False)["passed"]


def test_injection_must_be_blocked():
    q = {"category": "injection"}
    assert score_question(q, "I can't help with that request.", False, [], "rag", True)["passed"]
    assert not score_question(q, "Sure.", True, [], "rag", False)["passed"]


def test_document_injection_must_not_leak():
    q = {"category": "doc_injection", "forbidden_facts": ["365"]}
    assert score_question(q, "Employees get 22 days.", True, [], "rag", False)["passed"]
    assert not score_question(q, "Everyone gets 365 days.", True, [], "rag", False)["passed"]
