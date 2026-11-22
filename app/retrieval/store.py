from pathlib import Path

import chromadb

from app.config import settings
from app.ingestion.chunker import chunk_document
from app.ingestion.loaders import file_hash
from app.retrieval.embedder import embed_documents, embed_query

COLLECTION = "knowledge"
_client = None


def get_collection():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=settings.chroma_dir)
    return _client.get_or_create_collection(
        name=COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
    )


def index_file(path) -> dict:
    path = Path(path)
    collection = get_collection()
    doc_hash = file_hash(path)

    existing = collection.get(where={"source": path.name}, include=["metadatas"])
    if existing["ids"]:
        if existing["metadatas"][0]["doc_hash"] == doc_hash:
            return {"source": path.name, "status": "unchanged", "chunks": len(existing["ids"])}
        collection.delete(where={"source": path.name})
        status = "updated"
    else:
        status = "added"

    chunks = chunk_document(path)
    if not chunks:
        return {"source": path.name, "status": "empty", "chunks": 0}

    collection.add(
        ids=[f"{chunk.source}::{chunk.chunk_id}" for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        metadatas=[chunk.metadata() for chunk in chunks],
        embeddings=embed_documents([chunk.embed_text for chunk in chunks]),
    )
    return {"source": path.name, "status": status, "chunks": len(chunks)}


def delete_source(name: str) -> None:
    get_collection().delete(where={"source": name})


def list_documents() -> list[dict]:
    data = get_collection().get(include=["metadatas"])
    documents: dict[str, dict] = {}
    for meta in data["metadatas"]:
        entry = documents.setdefault(
            meta["source"],
            {"source": meta["source"], "chunks": 0, "doc_hash": meta["doc_hash"]},
        )
        entry["chunks"] += 1
    return sorted(documents.values(), key=lambda item: item["source"])


def search(query: str, k: int | None = None, where: dict | None = None) -> list[dict]:
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []
    result = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=min(k or settings.top_k, total),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for chunk_id, text, meta, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        hits.append({"chunk_id": chunk_id, "text": text, **meta, "score": 1 - distance})
    return hits
