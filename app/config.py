from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_backend: str = "ollama"
    ollama_model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = 4096

    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_device: str = "cpu"
    rerank_model: str = "BAAI/bge-reranker-base"

    chroma_dir: str = "chroma_db"
    log_db: str = "logs/knowsphere.db"

    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 20
    final_k: int = 5

    prompt_version: str = "v1"
    min_rerank: float = 0.1

    api_url: str = "http://localhost:8000"
    max_upload_mb: int = 10


settings = Settings()
