from functools import lru_cache

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from app.config import settings


@lru_cache(maxsize=1)
def _model() -> CrossEncoder:
    return CrossEncoder(settings.rerank_model, device=settings.embed_device)


def rerank(query: str, hits: list[dict]) -> list[dict]:
    if not hits:
        return []
    pairs = [(query, f"{hit['source']} | {hit['section']}\n{hit['text']}") for hit in hits]
    scores = _model().predict(
        pairs,
        batch_size=16,
        show_progress_bar=False,
        activation_fn=torch.nn.Sigmoid(),
    )
    for hit, score in zip(hits, np.asarray(scores, dtype=float)):
        hit["rerank_score"] = float(score)
        hit["score"] = float(score)
    return sorted(hits, key=lambda hit: hit["rerank_score"], reverse=True)
