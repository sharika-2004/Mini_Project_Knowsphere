import sys

from app.rag.pipeline import ask

args = sys.argv[1:]
options = {}
while args and args[0].startswith("--"):
    key, _, value = args.pop(0)[2:].partition("=")
    options[key] = value

result = ask(
    " ".join(args),
    model=options.get("model"),
    prompt_version=options.get("prompt"),
    role=options.get("role", "employee"),
)
print(result.text)
print()
for c in result.citations:
    print(f"[{c.number}] {c.source} | {c.section} | score {c.score:.2f}")
if result.superseded:
    print("older versions ignored:", ", ".join(result.superseded))
print()
print("mode:", result.mode, "| evidence:", result.evidence)
if result.mode == "structured":
    print("plan:", result.structured["plan"])
for issue in result.issues:
    print("  issue:", issue)
print("guard:", result.guard)
print("answered:", result.answered, "| model:", result.model, "| prompt:", result.prompt_version)
print({k: round(v, 2) for k, v in result.timings.items()}, "tokens:", result.prompt_tokens, "->", result.output_tokens)
