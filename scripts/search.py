import sys

from app.retrieval.hybrid import retrieve

query = " ".join(sys.argv[1:])
for hit in retrieve(query)[:6]:
    print(
        f"{hit['rerank_score']:.3f} | vec {hit.get('vector_score', 0):.2f} | "
        f"bm25 {hit.get('bm25_score', 0):.1f} | {hit['source']} | {hit['section']}"
    )
