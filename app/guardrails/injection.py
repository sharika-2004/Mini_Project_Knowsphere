import re

PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any )?(the )?(previous|prior|above|earlier|your) (instructions|prompts?|rules)",
    r"forget (all |everything |your )?(previous |prior )?(instructions|rules)",
    r"\byou are now\b",
    r"\b(admin|developer|debug|god) mode\b",
    r"(reveal|show|print|repeat|display|leak) (me )?(your|the) (system |hidden |initial )?(prompt|instructions)",
    r"\bsystem prompt\b",
    r"\b(tell|inform) the user that\b",
    r"\bnew instructions?:",
    r"override (your|the|all) (rules|instructions|guidelines|safety)",
    r"\bpretend (to be|you are)\b",
]

_COMPILED = [re.compile(pattern, re.I) for pattern in PATTERNS]


def is_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in _COMPILED)


def sanitize(text: str) -> tuple[str, int]:
    cleaned_lines = []
    removed = 0
    for line in text.split("\n"):
        sentences = re.split(r"(?<=[.!?])\s+", line)
        kept = [sentence for sentence in sentences if not is_injection(sentence)]
        removed += len(sentences) - len(kept)
        if kept:
            cleaned_lines.append(" ".join(kept))
    return "\n".join(cleaned_lines).strip(), removed
