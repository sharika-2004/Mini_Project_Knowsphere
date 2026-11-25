import json
import re
import time

import pandas as pd

from app.guardrails.access import allowed_levels, level_of
from app.llm.client import LLMError, generate
from app.structured.tables import Table, categorical_columns, load_tables

AGGREGATIONS = re.compile(
    r"\b(how many|number of|count|total|sum|average|avg|mean|highest|lowest|most|least|"
    r"maximum|minimum|max|min|largest|smallest|top)\b",
    re.I,
)
OPERATIONS = {"count", "sum", "mean", "min", "max", "list"}
NUMERIC_OPERATIONS = {"sum", "mean", "min", "max"}
FILTER_OPS = {"eq", "ne", "gt", "gte", "lt", "lte", "contains"}
SYMBOLS = {"eq": "=", "ne": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "contains": "contains"}
MAX_ROWS = 20

PLANNER = """You convert a question into a JSON query plan over tables. Reply with JSON only.
Plan format:
{"table": "<table name>", "operation": "count|sum|mean|min|max|list|none", "column": "<column or null>", "group_by": "<column or null>", "filters": [{"column": "<column>", "op": "eq|ne|gt|gte|lt|lte|contains", "value": "<value>"}], "sort": "desc|asc|null", "limit": <integer or null>}
Rules:
- Use only the table and column names listed below, spelled exactly.
- count counts rows and needs no column. sum, mean, min and max need a numeric column.
- Use group_by for per-group results. For example, the department with the most people is count with group_by department, sort desc, limit 1.
- Use filters to restrict rows, for example only Senior employees.
- If the question cannot be answered from these tables, use operation none.
Examples on a different table named staff with columns dept, role, salary:
Question: How many people work in Sales? -> {"table": "staff", "operation": "count", "column": null, "group_by": null, "filters": [{"column": "dept", "op": "eq", "value": "Sales"}], "sort": null, "limit": null}
Question: Which dept has the highest average salary? -> {"table": "staff", "operation": "mean", "column": "salary", "group_by": "dept", "filters": [], "sort": "desc", "limit": 1}
Question: What is the total salary of managers? -> {"table": "staff", "operation": "sum", "column": "salary", "group_by": null, "filters": [{"column": "role", "op": "eq", "value": "Manager"}], "sort": null, "limit": null}
"""


class PlanError(Exception):
    pass


def _mentions(question: str, phrase: str) -> bool:
    return re.search(r"\b" + re.escape(phrase) + r"(s|es)?\b", question, re.I) is not None


def find_candidates(question: str, tables: dict[str, Table]) -> list[Table]:
    if not AGGREGATIONS.search(question):
        return []
    found = []
    for table in tables.values():
        words = [w for w in re.findall(r"[a-z]+", table.name.lower()) if len(w) > 3]
        stems = [w[:-1] if w.endswith("s") else w for w in words]
        subject = any(_mentions(question, stem) for stem in stems)
        phrases = [
            str(column).replace("_", " ").lower()
            for column in table.frame.columns
            if len(str(column)) >= 5
        ]
        aliases = {
            "join_date": ("joined", "joining", "hire date", "hired"),
        }
        alias_hit = any(
            _mentions(question, alias)
            for column in table.frame.columns
            for alias in aliases.get(str(column).lower(), ())
        )
        column_hit = any(_mentions(question, phrase) for phrase in phrases) or alias_hit
        values = {
            str(value).lower()
            for column in categorical_columns(table.frame)
            for value in table.frame[column].dropna().unique()
        }
        value_hit = any(_mentions(question, value) for value in values)
        if column_hit or (value_hit and subject):
            found.append(table)
    return found


def _schema(tables: list[Table]) -> str:
    parts = []
    for table in tables:
        categories = categorical_columns(table.frame)
        lines = [f"Table: {table.name} ({len(table.frame)} rows)"]
        for column in table.frame.columns:
            series = table.frame[column]
            kind = "number" if pd.api.types.is_numeric_dtype(series) else "text"
            line = f"  {column} ({kind})"
            if column in categories:
                line += " values: " + ", ".join(sorted(str(v) for v in series.dropna().unique()))
            elif kind == "text":
                line += " example: " + str(series.dropna().iloc[0]) if len(series.dropna()) else ""
            lines.append(line)
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _parse(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _resolve(frame: pd.DataFrame, name):
    if name is None or str(name).lower() in ("", "null", "none"):
        return None
    for column in frame.columns:
        if str(column).lower() == str(name).lower():
            return column
    raise PlanError(f"unknown column: {name}")


def _apply_filters(frame: pd.DataFrame, filters) -> pd.DataFrame:
    for item in filters or []:
        column = _resolve(frame, item.get("column"))
        op = item.get("op")
        if column is None or op not in FILTER_OPS:
            raise PlanError("invalid filter")
        value = item.get("value")
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise PlanError("filter value must be numeric")
            masks = {
                "eq": series == number,
                "ne": series != number,
                "gt": series > number,
                "gte": series >= number,
                "lt": series < number,
                "lte": series <= number,
            }
            if op not in masks:
                raise PlanError("unsupported filter for a numeric column")
            mask = masks[op]
        else:
            text = series.astype(str).str.lower()
            target = str(value).lower()
            if re.fullmatch(r"\d{4}", target) and text.str.match(r"\d{4}-").all():
                text = text.str[:4]
            masks = {
                "eq": lambda: text == target,
                "ne": lambda: text != target,
                "gt": lambda: text > target,
                "gte": lambda: text >= target,
                "lt": lambda: text < target,
                "lte": lambda: text <= target,
                "contains": lambda: text.str.contains(re.escape(target)),
            }
            mask = masks[op]()
        frame = frame[mask]
    return frame


def _date_columns(frame: pd.DataFrame) -> list:
    columns = []
    for column in frame.columns:
        series = frame[column].dropna()
        if series.empty or pd.api.types.is_numeric_dtype(series):
            continue
        if series.astype(str).str.match(r"\d{4}-\d{2}-\d{2}").all():
            columns.append(column)
    return columns


def normalize_year_filters(question: str, plan: dict, table: Table) -> dict:
    dates = _date_columns(table.frame)
    if len(dates) != 1:
        return plan
    column = dates[0]
    year = r"((?:19|20)\d{2})"
    derived = []
    between = re.search(r"\bbetween\s+" + year + r"\s+and\s+" + year + r"\b", question, re.I)
    if between:
        derived = [
            {"column": column, "op": "gte", "value": between.group(1)},
            {"column": column, "op": "lte", "value": between.group(2)},
        ]
    else:
        for word, op in (("after", "gt"), ("before", "lt"), ("since", "gte"), ("in", "eq"), ("during", "eq")):
            match = re.search(r"\b" + word + r"\s+" + year + r"\b", question, re.I)
            if match:
                derived = [{"column": column, "op": op, "value": match.group(1)}]
                break
    if not derived:
        return plan
    kept = [
        item
        for item in plan.get("filters") or []
        if str(item.get("column", "")).lower() != str(column).lower()
    ]
    return {**plan, "filters": kept + derived}


def execute(plan: dict, table: Table) -> dict:
    operation = plan.get("operation")
    if operation not in OPERATIONS:
        raise PlanError("the question cannot be answered by a calculation")
    frame = _apply_filters(table.frame, plan.get("filters"))
    column = _resolve(frame, plan.get("column"))
    group = _resolve(frame, plan.get("group_by"))
    if operation in NUMERIC_OPERATIONS and (
        column is None or not pd.api.types.is_numeric_dtype(frame[column])
    ):
        raise PlanError("this operation needs a numeric column")

    sort = plan.get("sort")
    limit = plan.get("limit")
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit <= 0:
        limit = None
    else:
        limit = int(limit)
    base = {"rows_used": len(frame), "column": column, "group": group, "operation": operation}

    if operation == "list":
        rows = frame
        if column is not None and sort in ("asc", "desc"):
            rows = rows.sort_values(column, ascending=(sort == "asc"))
        rows = rows.head(min(limit or MAX_ROWS, MAX_ROWS))
        return {**base, "kind": "rows", "rows": rows.to_dict("records")}

    if group is not None:
        grouped = frame.groupby(group)
        series = grouped.size() if operation == "count" else getattr(grouped[column], operation)()
        if sort in ("asc", "desc"):
            series = series.sort_values(ascending=(sort == "asc"), kind="stable")
        if limit == 1 and sort in ("asc", "desc") and len(series):
            series = series[series == series.iloc[0]]
        elif limit:
            series = series.head(limit)
        items = [(str(key), float(value)) for key, value in series.items()]
        return {**base, "kind": "group", "items": items}

    value = len(frame) if operation == "count" else getattr(frame[column], operation)()
    if pd.isna(value):
        raise PlanError("no rows match")
    return {**base, "kind": "scalar", "value": float(value)}


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


def _filters_text(plan: dict) -> str:
    parts = [
        f"{f.get('column')} {SYMBOLS.get(f.get('op'), '?')} {f.get('value')}"
        for f in plan.get("filters") or []
    ]
    return " where " + " and ".join(parts) if parts else ""


def _label(result: dict) -> str:
    column = result["column"]
    return {
        "count": "Number of rows",
        "sum": f"Total {column}",
        "mean": f"Average {column}",
        "min": f"Minimum {column}",
        "max": f"Maximum {column}",
        "list": "Matching rows",
    }[result["operation"]]


def _answer_text(plan: dict, result: dict) -> str:
    label = _label(result)
    filters = _filters_text(plan)
    if result["kind"] == "scalar":
        return f"{label}{filters}: {_number(result['value'])}"
    if result["kind"] == "group":
        if not result["items"]:
            return "No rows match."
        lines = [f"- {key}: {_number(value)}" for key, value in result["items"]]
        return f"{label} by {result['group']}{filters}:\n" + "\n".join(lines)
    if not result["rows"]:
        return "No rows match."
    lines = ["; ".join(f"{k}: {v}" for k, v in row.items()) for row in result["rows"]]
    header = f"{label}{filters} ({result['rows_used']} total, showing {len(lines)}):"
    return header + "\n" + "\n".join(f"- {line}" for line in lines)


def try_structured(question: str, role: str, model: str | None = None) -> dict | None:
    tables = load_tables()
    allowed = allowed_levels(role)
    candidates = [
        table
        for table in find_candidates(question, tables)
        if level_of(table.source) in allowed
    ]
    if not candidates:
        return None
    try:
        response = generate(
            f"Tables:\n{_schema(candidates)}\n\nQuestion: {question}",
            system=PLANNER,
            temperature=0.0,
            model=model,
            json_mode=True,
        )
        plan = _parse(response.text)
        if plan is None:
            return None
        by_name = {table.name.lower(): table for table in candidates}
        table = by_name.get(str(plan.get("table", "")).lower())
        if table is None and len(candidates) == 1:
            table = candidates[0]
        if table is None:
            return None
        plan = normalize_year_filters(question, plan, table)
        result = execute(plan, table)
    except (PlanError, LLMError, KeyError, ValueError, TypeError, AttributeError):
        return None

    return {
        "text": _answer_text(plan, result) + " [1]",
        "source": table.source,
        "label": f"computed: {_label(result).lower()}",
        "explanation": (
            f"Calculated with pandas on {table.source}: {result['rows_used']} of "
            f"{len(table.frame)} rows after filters. Plan: {json.dumps(plan)}"
        ),
        "plan": plan,
        "planning_s": response.latency_s,
        "rows_used": result["rows_used"],
    }
