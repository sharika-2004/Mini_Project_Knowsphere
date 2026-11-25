from app.rag.compare import pick_family, pick_versions, verify_change

GROUPS = {
    "hr_leave_policy": {2025: "hr_leave_policy_2025.pdf", 2026: "hr_leave_policy_2026.docx"},
    "expense_policy": {2024: "expense_policy_2024.txt", 2025: "expense_policy_2025.txt"},
}
OLD = "Employees get 18 days of annual leave. Notice period is 3 working days."
NEW = "Employees get 22 days of annual leave. Notice period is 5 working days."


def test_family_leave():
    assert pick_family("What changed in the leave policy between 2025 and 2026?", GROUPS) == "hr_leave_policy"


def test_family_expense():
    assert pick_family("Compare the expense policy 2024 and 2025", GROUPS) == "expense_policy"


def test_unrelated_question_has_no_family():
    assert pick_family("How do I change my password?", GROUPS) is None


def test_generic_words_do_not_pick_a_family():
    assert pick_family("What changed in the policy between 2025 and 2026?", GROUPS) is None


def test_single_family_with_year():
    assert pick_family("What changed in 2026?", {"hr_leave_policy": GROUPS["hr_leave_policy"]}) == "hr_leave_policy"


def test_latest_two_versions_by_default():
    versions = {2024: "a", 2025: "b", 2026: "c"}
    assert pick_versions("What changed?", versions) == (2025, 2026)


def test_two_years_asked():
    versions = {2024: "a", 2025: "b", 2026: "c"}
    assert pick_versions("Compare 2024 and 2026", versions) == (2024, 2026)


def test_one_year_asked_uses_previous_version():
    versions = {2024: "a", 2025: "b", 2026: "c"}
    assert pick_versions("What changed in 2025?", versions) == (2024, 2025)


def test_valid_change_is_accepted():
    assert verify_change({"topic": "Leave", "old": "18 days", "new": "22 days"}, OLD, NEW)


def test_invented_old_number_is_rejected():
    assert not verify_change({"topic": "Leave", "old": "20 days", "new": "22 days"}, OLD, NEW)


def test_invented_new_number_is_rejected():
    assert not verify_change({"topic": "Leave", "old": "18 days", "new": "25 days"}, OLD, NEW)


def test_identical_values_are_rejected():
    assert not verify_change({"topic": "Leave", "old": "22 days", "new": "22 days"}, NEW, NEW)


def test_new_topic_is_accepted():
    assert verify_change({"topic": "Remote work", "old": "Not mentioned", "new": "2 days"}, OLD, "Remote work is allowed 2 days per week.")
