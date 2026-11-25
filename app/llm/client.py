import httpx
from dataclasses import dataclass

from app.config import settings


class LLMError(Exception):
    pass


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    output_tokens: int
    latency_s: float


def generate(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.1,
    model: str | None = None,
    json_mode: bool = False,
) -> LLMResponse:
    if settings.llm_backend == "ollama":
        return _ollama(prompt, system, temperature, model, json_mode)
    raise LLMError(f"Unknown LLM backend: {settings.llm_backend}")


def _ollama(prompt, system, temperature, model, json_mode) -> LLMResponse:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model or settings.ollama_model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": settings.ollama_num_ctx,
        },
    }
    if json_mode:
        payload["format"] = "json"

    try:
        response = httpx.post(
            f"{settings.ollama_base_url}/api/chat",
            json=payload,
            timeout=180,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise LLMError(f"Ollama request failed: {exc}") from exc

    data = response.json()
    return LLMResponse(
        text=data["message"]["content"].strip(),
        prompt_tokens=data.get("prompt_eval_count", 0),
        output_tokens=data.get("eval_count", 0),
        latency_s=data.get("total_duration", 0) / 1e9,
    )
