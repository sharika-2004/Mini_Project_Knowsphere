import re

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
MARKER = re.compile(r"\[\d+\]")
LIST_NUMBER = re.compile(r"^\s*\d+[.)]\s+", re.M)


def _numbers(text: str) -> set[str]:
    return {value.replace(",", "") for value in NUMBER.findall(text)}


def verify(text: str, hits: list[dict], cited_numbers: list[int]) -> list[str]:
    if not cited_numbers:
        return ["the answer has no valid citations"]
    cited = [hits[number - 1] for number in cited_numbers]
    haystack = " ".join(f"{hit['source']} {hit['section']} {hit['text']}" for hit in cited)
    unsupported = _numbers(LIST_NUMBER.sub("", MARKER.sub("", text))) - _numbers(haystack)
    return [f"number {value} is not in the cited passages" for value in sorted(unsupported)]


def evidence_level(answered: bool, issues: list[str], citations: list) -> str:
    if not answered or not citations:
        return "insufficient"
    if issues:
        return "partial"
    return "strong" if max(citation.score for citation in citations) >= 0.8 else "partial"
