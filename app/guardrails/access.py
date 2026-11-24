import json
from pathlib import Path

POLICY_PATH = Path("data/access_policy.json")


def _policy() -> dict:
    return json.loads(POLICY_PATH.read_text(encoding="utf-8-sig"))


def allowed_levels(role: str) -> set[str]:
    return set(_policy()["roles"].get(role, ["public"]))


def level_of(source: str) -> str:
    policy = _policy()
    return policy["documents"].get(source, policy["default_level"])


def filter_hits(hits: list[dict], role: str) -> tuple[list[dict], int]:
    allowed = allowed_levels(role)
    kept = [hit for hit in hits if level_of(hit["source"]) in allowed]
    return kept, len(hits) - len(kept)
