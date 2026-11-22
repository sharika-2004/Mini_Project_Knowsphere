import sys
from pathlib import Path

from app.ingestion.loaders import SUPPORTED
from app.retrieval.store import index_file, list_documents

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample_docs")
for path in sorted(folder.iterdir()):
    if path.suffix.lower() in SUPPORTED:
        result = index_file(path)
        print(f"{result['status']:<10} {result['source']} ({result['chunks']} chunks)")

print()
for doc in list_documents():
    print(doc["source"], doc["chunks"])
