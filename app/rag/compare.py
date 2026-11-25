import json
import re

from app.guardrails.access import allowed_levels, level_of
from app.guardrails.injection import sanitize
from app.guardrails.verify import _numbers as numbers_in
from app.llm.client import generate
from app.retrieval.store import get_collection, list_documents
from app.retrieval.versioning import COMPARE, YEAR, family, year_of

GENERIC = {"policy", "policies", "document", "documents", "file", "files"}
NOT_MENTIONED = re.compile(r"^\s*(not mentioned|not covered|not specified|none|n/a)\b", re.I)
STOP = {
    "with", "that", "this", "from", "have", "been", "will", "when", "than", "each", "only", "into",
    "your", "they", "them", "their", "there", "which", "would", "could", "should", "about", "after",
    "before", "also", "more", "less", "must", "shall", "per",
}

PROMPT = """You compare two versions of a company policy. You get the full OLD policy and one section of the NEW policy.
Find every difference in facts between the NEW section and the OLD policy: numbers, limits, deadlines, entitlements, rules, new topics.
Ignore wording changes that do not change a fact.
Reply with JSON only: {"changes": [{"topic": "<short topic>", "old": "<what the OLD policy says>", "new": "<what the NEW section says>"}]}
Rules:
- Copy numbers and key words exactly as written in the text.
- If the OLD policy does not cover the topic at all, use "Not mentioned" for old.
- If several facts differ, list each one separately.
- If nothing differs, reply {"changes": []}.
Example:
OLD: Staff get 10 days of leave. Reports are due in 5 days.
NEW section "Leave": Staff get 12 days of leave. Reports are due in 5 days.
Reply: {"changes": [{"topic": "Leave days", "old": "10 days", "new": "12 days"}]}
"""


def pick_family(question: str, groups: dict) -> str | None:
    words = set(re.findall(r"[a-z]+", question.lower()))
    words |= {word.rstrip("s") for word in words}
    best, best_score = None, 0
    for name in groups:
        tokens = {t for t in re.findall(r"[a-z]+", name) if t not in GENERIC}
        score = len(tokens & words)
        if score > best_score:
            best, best_score = name, score
    if best is None and len(groups) == 1 and YEAR.search(question):
        return next(iter(groups))
    return best


def pick_versions(question: str, versions: dict) -> tuple[int, int]:
    available = sorted(versions)
    asked = sorted({int(year) for year in YEAR.findall(question) if int(year) in versions})
    if len(asked) >= 2:
        return asked[0], asked[-1]
    if len(asked) == 1:
        older = [year for year in available if year < asked[0]]
        if older:
            return older[-1], asked[0]
    return available[-2], available[-1]


def _stems(text: str) -> set[str]:
    return {word[:4] for word in re.findall(r"[a-z]{4,}", text.lower()) if word not in STOP}


def _units(text: str) -> list[str]:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    flat = re.sub(r"\s+", " ", text).strip()
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", flat) if part.strip()]
    return lines + sentences


def supports(claim: str, text: str) -> bool:
    numbers = numbers_in(claim)
    words = _stems(claim)
    if not numbers and not words:
        return False
    for unit in _units(text):
        if not numbers <= numbers_in(unit):
            continue
        if len(words) >= 2 and len(words & _stems(unit)) / len(words) < 0.75:
            continue
        return True
    return False


def verify_change(item: dict, old_text: str, new_text: str) -> bool:
    topic = str(item.get("topic", "")).strip()
    old = str(item.get("old", "")).strip()
    new = str(item.get("new", "")).strip()
    if not topic or not old or not new:
        return False
    if old.lower() == new.lower():
        return False
    if not supports(new, new_text):
        return False
    if NOT_MENTIONED.match(old):
        return not supports(new, old_text)
    return supports(old, old_text)


def topic_supported(item: dict, text: str) -> bool:
    topic = _stems(str(item.get("topic", "")))
    if not topic:
        return True
    numbers = numbers_in(str(item.get("new", "")))
    for unit in _units(text):
        if numbers <= numbers_in(unit) and len(topic & _stems(unit)) / len(topic) >= 0.8:
            return True
    return False


def _parse(text: str) -> list[dict]:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    items = data.get("changes") if isinstance(data, dict) else None
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _order(chunk_id: str) -> int:
    tail = chunk_id.rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def load_sections(source: str) -> list[tuple[str, int, str]]:
    data = get_collection().get(where={"source": source}, include=["documents", "metadatas"])
    rows = sorted(zip(data["ids"], data["documents"], data["metadatas"]), key=lambda row: _order(row[0]))
    sections: dict[tuple[str, int], list[str]] = {}
    for _, text, meta in rows:
        cleaned, _ = sanitize(text)
        if cleaned:
            sections.setdefault((meta["section"], meta["page"]), []).append(cleaned)
    return [(section, page, "\n".join(parts)) for (section, page), parts in sections.items()]


def _groups(role: str) -> dict:
    allowed = allowed_levels(role)
    groups: dict[str, dict[int, str]] = {}
    for doc in list_documents():
        year = year_of(doc["source"])
        if year and level_of(doc["source"]) in allowed:
            groups.setdefault(family(doc["source"]), {})[year] = doc["source"]
    return {name: versions for name, versions in groups.items() if len(versions) >= 2}


def _new_section(section: str, text: str, old_text: str) -> dict | None:
    heading = _stems(section)
    if not heading:
        return None
    present = len(heading & _stems(old_text)) / len(heading)
    if present > 0.5:
        return None
    name = re.sub(r"^\d+[.)]\s*", "", section).strip()
    flat = re.sub(r"\s+", " ", text).strip()
    summary = " ".join(re.split(r"(?<=[.!?])\s+", flat)[:2])[:300]
    if not name or not summary:
        return None
    return {"topic": f"New section: {name}", "old": "Not mentioned", "new": summary}


def _try_compare(question: str, role: str, model: str | None) -> dict | None:
    if not COMPARE.search(question):
        return None
    groups = _groups(role)
    name = pick_family(question, groups)
    if name is None:
        return None
    old_year, new_year = pick_versions(question, groups[name])
    old_source, new_source = groups[name][old_year], groups[name][new_year]
    old_sections, new_sections = load_sections(old_source), load_sections(new_source)
    if not old_sections or not new_sections:
        return None

    old_text = "\n".join(text for _, _, text in old_sections)
    if len(old_sections) == 1:
        old_label, old_page = old_sections[0][0], old_sections[0][1]
    else:
        old_label, old_page = "entire document", 0
    citations = [
        {"number": 1, "source": old_source, "section": old_label, "page": old_page,
         "excerpt": old_text[:300], "score": 1.0}
    ]

    lines: list[str] = []
    dropped = 0
    flagged = 0
    generation_s = 0.0
    for section, page, text in new_sections:
        response = generate(
            f"OLD policy ({old_year}):\n{old_text}\n\nNEW policy ({new_year}), section \"{section}\":\n{text}",
            system=PROMPT,
            temperature=0.0,
            model=model,
            json_mode=True,
        )
        generation_s += response.latency_s
        kept = []
        for item in _parse(response.text):
            if verify_change(item, old_text, text):
                kept.append((item, topic_supported(item, text)))
            else:
                dropped += 1
        if not kept:
            addition = _new_section(section, text, old_text)
            if addition is None:
                continue
            kept = [(addition, True)]
        citations.append(
            {"number": len(citations) + 1, "source": new_source, "section": section,
             "page": page, "excerpt": text[:300], "score": 1.0}
        )
        number = len(citations)
        for item, confirmed in kept:
            line = f"- {item['topic']}: {item['old']} -> {item['new']} [1][{number}]"
            if not confirmed:
                flagged += 1
                line += " (topic unconfirmed)"
            if line not in lines:
                lines.append(line)

    issues = []
    if dropped:
        issues.append(f"{dropped} proposed change(s) were discarded because the source text did not support them")
    if flagged:
        issues.append(f"{flagged} change(s) have a topic label that could not be confirmed in the source")
    if not lines:
        return {
            "text": f"I couldn't confirm any differences between {old_source} and {new_source}.",
            "answered": False,
            "citations": [],
            "evidence": "insufficient",
            "issues": issues,
            "generation_s": generation_s,
            "versions": (old_source, new_source),
        }
    return {
        "text": f"Changes from {old_source} to {new_source}:\n" + "\n".join(lines),
        "answered": True,
        "citations": citations,
        "evidence": "partial" if (dropped or flagged) else "strong",
        "issues": issues,
        "generation_s": generation_s,
        "versions": (old_source, new_source),
    }


def try_compare(question: str, role: str, model: str | None = None) -> dict | None:
    try:
        return _try_compare(question, role, model)
    except Exception:
        return None
