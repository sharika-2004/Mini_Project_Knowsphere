from app.rag.compare import topic_supported, verify_change

OLD = "Employees get 18 days of annual leave. Notice period is 3 working days."
NEW = "Employees get 22 days of annual leave.\nSick leave is 12 days.\nRemote work is allowed 2 days per week."


def test_claim_mentioning_wrong_topic_is_rejected():
    item = {"topic": "Sick leave", "old": "18 days", "new": "22 days of sick leave"}
    assert not verify_change(item, OLD, NEW)


def test_number_without_matching_words_is_rejected():
    item = {"topic": "Leave", "old": "3 working days", "new": "99 days"}
    assert not verify_change(item, OLD, NEW)


def test_changes_without_numbers_need_text_support():
    item = {"topic": "Dress code", "old": "Not mentioned", "new": "Casual dress is allowed"}
    assert not verify_change(item, OLD, NEW)


def test_new_topic_already_in_old_is_rejected():
    item = {"topic": "Leave", "old": "Not mentioned", "new": "18 days of annual leave"}
    assert not verify_change(item, OLD, "Employees get 18 days of annual leave.")


def test_topic_matching_is_confirmed():
    item = {"topic": "Annual leave", "old": "18 days", "new": "22 days"}
    assert topic_supported(item, NEW)


def test_wrong_topic_label_is_flagged():
    item = {"topic": "Sick leave", "old": "10 days", "new": "22 days"}
    assert not topic_supported(item, "Employees get 22 days of annual leave.")


def test_pdf_style_line_breaks_still_verify():
    old = "Employees get 18 days of annual leave per year. Leave\nrequests need 3 working days\nnotice."
    item = {"topic": "Notice", "old": "3 working days", "new": "5 working days"}
    assert verify_change(item, old, "Requests need 5 working days notice.")
