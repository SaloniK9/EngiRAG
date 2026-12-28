"""OpenAI chat-completions client for generation while keeping Ollama for embeddings."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.embeddings.ollama import OllamaClient


class OpenAIHybridClient:
    """Routes .generate() to OpenAI API and delegates .embed()/.health() to OllamaClient."""

    def __init__(
        self,
        ollama_client: OllamaClient,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 120,
    ) -> None:
        self._ollama = ollama_client
        self._api_key = api_key.strip()
        self.embedding_model = ollama_client.embedding_model
        self.generation_model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        return self._ollama.embed(texts, model=model)

    def health(self) -> dict[str, object]:
        return self._ollama.health()

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float | None = None,
        format: str | None = None,
        num_ctx: int | None = None,
    ) -> str:
        del num_ctx  # OpenAI manages context length server-side.
        if not self._api_key:
            raise ValueError(
                "OpenAI API key missing. Add EngiRag=sk-... to .env and restart the server."
            )
        payload: dict[str, Any] = {
            "model": model or self.generation_model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if format == "json":
            payload["response_format"] = {"type": "json_object"}

        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"OpenAI request failed ({error.code}): {detail[:400] or error.reason}"
            ) from error
        except (URLError, TimeoutError, OSError) as error:
            raise RuntimeError(
                f"Could not connect to OpenAI API at {self.base_url}: {error}"
            ) from error
        except json.JSONDecodeError as error:
            raise RuntimeError("OpenAI API returned invalid JSON.") from error

        choices = result.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("OpenAI API returned no choices.")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenAI API returned an empty answer.")
        return content.strip()
