import sys

from app.evaluation.run import print_summary, run

options = {}
for argument in sys.argv[1:]:
    if argument.startswith("--"):
        key, _, value = argument[2:].partition("=")
        options[key] = value

if "label" not in options:
    raise SystemExit(
        "usage: python -m scripts.evaluate --label=3b-v3 [--model=qwen2.5:3b] [--prompt=v3] "
        "[--judge=qwen2.5:7b] [--only=policy,version] [--limit=10]"
    )

result = run(
    options["label"],
    model=options.get("model"),
    prompt=options.get("prompt"),
    judge_model=options.get("judge"),
    only=options["only"].split(",") if options.get("only") else None,
    limit=int(options["limit"]) if options.get("limit") else None,
)
print_summary(result)
