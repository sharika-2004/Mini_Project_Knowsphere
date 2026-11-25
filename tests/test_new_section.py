from app.rag.compare import _new_section

OLD = "Annual Leave\nEmployees get 18 days.\nSick Leave\n10 days.\nRequests need 3 working days notice."


def test_new_section_is_detected():
    item = _new_section("5. Remote Work", "Employees may work remotely up to 2 days per week.", OLD)
    assert item["old"] == "Not mentioned"
    assert item["topic"] == "New section: Remote Work"
    assert "2 days" in item["new"]


def test_existing_section_is_not_new():
    assert _new_section("2. Sick Leave", "Employees receive 12 days.", OLD) is None


def test_heading_without_words_is_ignored():
    assert _new_section("1.", "Some text.", OLD) is None
