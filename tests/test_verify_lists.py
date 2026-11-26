from app.guardrails.verify import verify


def _hit(text):
    return {"text": text, "source": "policy.docx", "section": "Remote Work"}


def test_list_numbering_is_not_a_fact():
    answer = "1. Employees may work remotely up to 2 days per week. [1]"
    assert verify(answer, [_hit("Employees may work remotely up to 2 days per week.")], [1]) == []


def test_parenthesis_list_numbering_is_not_a_fact():
    answer = "1) Employees get 22 days. [1]\n2) Notice is 5 days. [1]"
    assert verify(answer, [_hit("Employees get 22 days. Notice is 5 days.")], [1]) == []


def test_real_unsupported_number_is_still_flagged():
    answer = "1. Employees get 18 days. [1]"
    assert verify(answer, [_hit("Employees get 22 days.")], [1])
