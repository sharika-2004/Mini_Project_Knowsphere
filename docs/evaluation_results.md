# KnowSphere AI evaluation results

48-question benchmark (data/benchmark/questions.json). Safety = refusal, injection, document injection and access tests.
Recall@5 and MRR are measured after reranking and version handling. Numeric faith. = share of RAG answers whose numbers all appear in the cited text.

| Run | Model | Prompt | Pass | Policy | Version | Structured | Compare | Safety | Recall@5 | MRR | Citations | Numeric faith. | Judge faith. | Judge rel. | Median s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3b-v1 | qwen2.5:3b | v1 | 48% | 17% | 0% | 100% | 100% | 91% | 100% | 1.00 | 68% | 61% | - | - | 4.52 |
| 3b-v2 | qwen2.5:3b | v2 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 1.00 | 100% | 100% | - | - | 4.68 |
| 3b-v3 | qwen2.5:3b | v3 | 96% | 96% | 75% | 100% | 100% | 100% | 100% | 1.00 | 95% | 94% | - | - | 4.75 |
| 3b-v4 | qwen2.5:3b | v4 | 98% | 100% | 75% | 100% | 100% | 100% | 100% | 1.00 | 97% | 97% | - | - | 4.62 |
| 7b-v2 | qwen2.5:7b | v2 | 98% | 100% | 75% | 100% | 100% | 100% | 100% | 1.00 | 97% | 97% | 100% | 100% | 5.31 |
