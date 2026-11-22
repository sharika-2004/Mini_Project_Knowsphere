from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import settings

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(settings.embed_model, device=settings.embed_device)


def embed_documents(texts: list[str]) -> list[list[float]]:
    vectors = _model().encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    vector = _model().encode(QUERY_PREFIX + text, normalize_embeddings=True)
    return vector.tolist()
