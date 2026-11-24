import re

from app.retrieval.store import list_documents

YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
COMPARE = re.compile(
    r"\b(compare|comparison|change|changed|changes|difference|differences|differ|versus|vs|previous|previously|earlier|history|old)\b",
    re.I,
)


def year_of(source: str) -> int:
    match = YEAR.search(source)
    return int(match.group(1)) if match else 0


def family(source: str) -> str:
    stem = source.rsplit(".", 1)[0]
    return re.sub(r"[_\-\s]*" + YEAR.pattern, "", stem).lower()


def latest_versions() -> dict[str, int]:
    newest: dict[str, int] = {}
    for doc in list_documents():
        year = year_of(doc["source"])
        if year:
            key = family(doc["source"])
            newest[key] = max(newest.get(key, 0), year)
    return newest


def apply_version_policy(hits: list[dict], question: str) -> tuple[list[dict], list[str]]:
    if COMPARE.search(question):
        return hits, []

    asked = {int(year) for year in YEAR.findall(question)}
    if asked:
        kept = [hit for hit in hits if year_of(hit["source"]) in asked or not year_of(hit["source"])]
        return kept, []

    newest = latest_versions()
    kept, superseded = [], set()
    for hit in hits:
        year = year_of(hit["source"])
        if year and year < newest.get(family(hit["source"]), year):
            superseded.add(hit["source"])
        else:
            kept.append(hit)
    return kept, sorted(superseded)
