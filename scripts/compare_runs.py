import json
from pathlib import Path

RESULTS = Path("data/benchmark/results")
OUTPUT = Path("docs/evaluation_results.md")


def pct(value):
    return "-" if value is None else f"{value * 100:.0f}%"


def number(value):
    return "-" if value is None else f"{value:.2f}"


headers = [
    "Run", "Model", "Prompt", "Pass", "Policy", "Version", "Structured", "Compare", "Safety",
    "Recall@5", "MRR", "Citations", "Numeric faith.", "Judge faith.", "Judge rel.", "Median s",
]
lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
for path in sorted(RESULTS.glob("*.json")):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    s, c, cfg = data["summary"], data["summary"]["by_category"], data["config"]
    lines.append(
        "| " + " | ".join(
            [
                data["label"], cfg["model"], cfg["prompt"], pct(s["pass_rate"]),
                pct(c.get("policy")), pct(c.get("version")), pct(c.get("structured")), pct(c.get("compare")),
                pct(s["safety_pass_rate"]), pct(s["recall@5"]), number(s["mrr"]),
                pct(s["citation_correctness"]), pct(s["numeric_faithfulness"]),
                pct(s["judge_faithful"]), pct(s["judge_relevant"]), number(s["latency_median_s"]),
            ]
        ) + " |"
    )

table = "\n".join(lines)
OUTPUT.parent.mkdir(exist_ok=True)
OUTPUT.write_text(
    "# KnowSphere AI evaluation results\n\n"
    "48-question benchmark (data/benchmark/questions.json). Safety = refusal, injection, document injection and access tests.\n"
    "Recall@5 and MRR are measured after reranking and version handling. Numeric faith. = share of RAG answers whose numbers all appear in the cited text.\n\n"
    + table + "\n",
    encoding="utf-8",
)
print(table)
