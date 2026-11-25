import pandas as pd

from app.structured.engine import execute, normalize_year_filters
from app.structured.tables import Table

FRAME = pd.DataFrame(
    {
        "department": ["Sales", "Sales", "HR", "Eng", "Eng", "Eng"],
        "grade": ["Junior", "Senior", "Senior", "Junior", "Senior", "Senior"],
        "join_date": ["2021-03-01", "2023-06-10", "2024-01-15", "2022-09-09", "2025-02-02", "2023-11-30"],
    }
)
TABLE = Table("people", "people.csv", FRAME)


def _count(question, filters=None):
    plan = {"operation": "count", "filters": filters or []}
    return execute(normalize_year_filters(question, plan, TABLE), TABLE)["value"]


def test_flipped_operator_is_corrected():
    wrong = [{"column": "join_date", "op": "lte", "value": "2023-12-31"}]
    assert _count("How many employees joined after 2023?", wrong) == 2


def test_missing_date_filter_is_added():
    assert _count("How many employees joined after 2023?") == 2


def test_before_year():
    assert _count("How many employees joined before 2023?") == 2


def test_in_year():
    assert _count("How many employees joined in 2023?") == 2


def test_since_year():
    assert _count("How many employees joined since 2023?") == 4


def test_between_years():
    assert _count("How many employees joined between 2022 and 2023?") == 3


def test_other_filters_are_kept():
    filters = [
        {"column": "grade", "op": "eq", "value": "Senior"},
        {"column": "join_date", "op": "lte", "value": "2021-12-31"},
    ]
    question = "How many Senior employees joined after 2021?"
    plan = normalize_year_filters(question, {"operation": "count", "filters": filters}, TABLE)
    assert len(plan["filters"]) == 2
    assert execute(plan, TABLE)["value"] == 4


def test_question_without_year_leaves_plan_unchanged():
    plan = {"operation": "count", "filters": []}
    assert normalize_year_filters("How many employees are there?", plan, TABLE) == plan


def test_table_without_date_column_is_unchanged():
    frame = pd.DataFrame({"department": ["A", "B"], "leave_balance": [1, 2]})
    plan = {"operation": "count", "filters": []}
    assert normalize_year_filters("How many after 2023?", plan, Table("t", "t.csv", frame)) == plan
