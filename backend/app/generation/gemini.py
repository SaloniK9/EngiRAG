import os
from typing import Any

from google.genai.errors import APIError


class GeminiUnavailableError(RuntimeError):
    pass


class GeminiClient:
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        sdk_client: Any | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        self._sdk_client = sdk_client

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> str:
        if self._sdk_client is None:
            if not self._api_key:
                raise GeminiUnavailableError(
                    "Gemini generation requires GEMINI_API_KEY to be set locally."
                )
            from google import genai

            self._sdk_client = genai.Client(api_key=self._api_key)

        generation_config: dict[str, object] = {
            "temperature": temperature,
            "max_output_tokens": 512,
            "thinking_level": "low",
        }
        request: dict[str, object] = {
            "model": model or self.model,
            "input": prompt,
            "generation_config": generation_config,
        }
        if json_mode:
            request["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
            }

        try:
            response = self._sdk_client.interactions.create(**request)
        except APIError as error:
            detail = str(error)
            if self._api_key:
                detail = detail.replace(self._api_key, "[redacted]")
            raise GeminiUnavailableError(
                f"Gemini API request failed ({error.code}): {detail}"
            ) from error
        except (TimeoutError, OSError) as error:
            raise GeminiUnavailableError(
                f"Gemini API request could not be completed: {error}"
            ) from error

        answer = getattr(response, "output_text", None)
        if not isinstance(answer, str) or not answer.strip():
            raise GeminiUnavailableError("Gemini returned an empty answer.")
        return answer.strip()
