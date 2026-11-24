import re

from rank_bm25 import BM25Okapi

from app.config import settings
from app.retrieval.reranker import rerank
from app.retrieval.store import get_collection
from app.retrieval.store import search as vector_search

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "how", "do", "does", "i", "my", "of", "to",
    "in", "can", "for", "and", "or", "if", "me", "we", "our", "it", "be", "on", "at", "by", "with",
}

_cache: dict = {"signature": None, "ids": [], "docs": [], "metas": [], "bm25": None}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def _index() -> dict:
    collection = get_collection()
    metas = collection.get(include=["metadatas"])["metadatas"]
    signature = (len(metas), hash(frozenset(meta["doc_hash"] for meta in metas)))
    if _cache["signature"] != signature:
        data = collection.get(include=["documents", "metadatas"])
        corpus = [
            _tokens(f"{meta['source']} {meta['section']} {doc}")
            for doc, meta in zip(data["documents"], data["metadatas"])
        ]
        _cache.update(
            signature=signature,
            ids=data["ids"],
            docs=data["documents"],
            metas=data["metadatas"],
            bm25=BM25Okapi(corpus) if corpus else None,
        )
    return _cache


def keyword_search(query: str, k: int) -> list[dict]:
    index = _index()
    if index["bm25"] is None:
        return []
    scores = index["bm25"].get_scores(_tokens(query))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        {
            "chunk_id": index["ids"][i],
            "text": index["docs"][i],
            **index["metas"][i],
            "bm25_score": float(scores[i]),
        }
        for i in order
        if scores[i] > 0
    ]


def _fuse(rankings: list[list[dict]], constant: int = 60) -> list[dict]:
    fused: dict[str, dict] = {}
    for ranking in rankings:
        for position, hit in enumerate(ranking):
            entry = fused.setdefault(hit["chunk_id"], {**hit, "rrf": 0.0})
            entry.update({key: hit[key] for key in ("vector_score", "bm25_score") if key in hit})
            entry["rrf"] += 1 / (constant + position + 1)
    return sorted(fused.values(), key=lambda hit: hit["rrf"], reverse=True)


def retrieve(query: str) -> list[dict]:
    vector_hits = vector_search(query, k=settings.top_k)
    for hit in vector_hits:
        hit["vector_score"] = hit.pop("score")
    keyword_hits = keyword_search(query, settings.top_k)
    candidates = _fuse([vector_hits, keyword_hits])[: settings.top_k]
    return rerank(query, candidates)
