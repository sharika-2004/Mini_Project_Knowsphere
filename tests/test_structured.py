import pandas as pd
import pytest

from app.structured.engine import PlanError, execute, find_candidates, normalize_year_filters
from app.structured.tables import Table

FRAME = pd.DataFrame(
    {
        "department": ["Sales", "Sales", "HR", "Eng", "Eng", "Eng"],
        "grade": ["Junior", "Senior", "Senior", "Junior", "Senior", "Senior"],
        "leave_balance": [10, 20, 5, 8, 12, 14],
        "join_date": ["2021-03-01", "2023-06-10", "2024-01-15", "2022-09-09", "2025-02-02", "2023-11-30"],
    }
)
TABLE = Table("people", "people.csv", FRAME)


def test_count_with_case_insensitive_filter():
    plan = {"operation": "count", "filters": [{"column": "grade", "op": "eq", "value": "senior"}]}
    assert execute(plan, TABLE)["value"] == 4


def test_sum_with_filter():
    plan = {
        "operation": "sum",
        "column": "leave_balance",
        "filters": [{"column": "department", "op": "eq", "value": "Eng"}],
    }
    assert execute(plan, TABLE)["value"] == 34


def test_year_filter_compares_years():
    plan = {"operation": "count", "filters": [{"column": "join_date", "op": "gt", "value": "2023"}]}
    assert execute(plan, TABLE)["value"] == 2


def test_group_count_top_one():
    plan = {"operation": "count", "group_by": "department", "sort": "desc", "limit": 1}
    assert execute(plan, TABLE)["items"] == [("Eng", 3.0)]


def test_group_mean_highest():
    plan = {"operation": "mean", "column": "leave_balance", "group_by": "department", "sort": "desc", "limit": 1}
    assert execute(plan, TABLE)["items"] == [("Sales", 15.0)]


def test_ties_are_all_returned():
    frame = pd.DataFrame({"department": ["A", "A", "B", "B", "C"]})
    plan = {"operation": "count", "group_by": "department", "sort": "desc", "limit": 1}
    result = execute(plan, Table("t", "t.csv", frame))
    assert len(result["items"]) == 2


def test_unknown_column_is_rejected():
    with pytest.raises(PlanError):
        execute({"operation": "count", "filters": [{"column": "salary", "op": "gt", "value": 1}]}, TABLE)


def test_sum_needs_numeric_column():
    with pytest.raises(PlanError):
        execute({"operation": "sum", "column": "department"}, TABLE)


def test_none_operation_is_rejected():
    with pytest.raises(PlanError):
        execute({"operation": "none"}, TABLE)


def test_router_accepts_calculation_question():
    found = find_candidates("Which department has the highest headcount?", {"people": TABLE})
    assert [table.name for table in found] == ["people"]


def test_router_accepts_value_plus_subject():
    found = find_candidates("How many Senior people are there?", {"people": TABLE})
    assert [table.name for table in found] == ["people"]


def test_router_ignores_policy_question():
    assert find_candidates("How many days of annual leave do people get?", {"people": TABLE}) == []


def test_router_needs_an_aggregation_word():
    assert find_candidates("Which department is Sam in?", {"people": TABLE}) == []


def test_router_accepts_joined_after_year_question():
    found = find_candidates(
        "How many employees joined after 2023?",
        {"people": TABLE},
    )
    assert [table.name for table in found] == ["people"]


def test_year_filter_normalizes_after_calendar_year():
    plan = {
        "operation": "count",
        "filters": [
            {"column": "join_date", "op": "gt", "value": "2023-01-01"}
        ],
    }
    normalized = normalize_year_filters(
        "How many employees joined after 2023?",
        plan,
        TABLE,
    )
    assert normalized["filters"][0]["value"] == "2023"
    assert execute(normalized, TABLE)["value"] == 2