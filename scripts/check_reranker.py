import time

from app.retrieval.reranker import rerank

question = "How many days of annual leave do employees get?"
hits = [
    {"source": "policy.txt", "section": "Leave", "text": "Employees get 22 days of paid annual leave per year."},
    {"source": "canteen.txt", "section": "Hours", "text": "The office cafeteria opens at 9 am on weekdays."},
]
for hit in rerank(question, [dict(h) for h in hits]):
    print(round(hit["rerank_score"], 4), hit["source"])

start = time.perf_counter()
rerank(question, [dict(h) for h in hits * 10])
print("20 candidates:", round(time.perf_counter() - start, 2), "s")
