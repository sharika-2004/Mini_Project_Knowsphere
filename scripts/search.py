import sys

from app.retrieval.store import search

query = " ".join(sys.argv[1:])
for hit in search(query, k=4):
    print(f"{hit['score']:.3f} | {hit['source']} | {hit['section']}")
    print("    " + hit["text"][:170].replace("\n", " "))
