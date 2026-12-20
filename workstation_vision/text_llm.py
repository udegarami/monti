"""Text-only LLM client for the live coach and Monti's spoken answers.

Two local backends:
  * colibri: OpenAI-compatible /v1/chat/completions (default for text roles)
  * ollama:  /api/chat

Vision always stays on Ollama (see providers.LocalModels): Colibri has no image input.
Colibri documents no schema-constrained decoding, so JSON replies are parsed tolerantly
and validated by the caller; anything invalid is rejected, never guessed.
"""

import json
import re
from collections.abc import Callable

import httpx

from .connection import ProviderError, loopback_url
from .settings import Settings


THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)


def parse_json_object(text: str) -> dict:
    """Return the first JSON object in a model reply (code fences and think blocks allowed)."""
    text = THINK_BLOCK.sub("", text or "")
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text, index)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("The model reply contains no JSON object.")


class TextLLM:
    def __init__(self, settings: Settings, *, timeout: float | None = None, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self.timeout = timeout or settings.model_timeout
        self.transport = transport  # tests pass an httpx.MockTransport

    @property
    def backend(self) -> str:
        return "colibri" if self.settings.llm_backend == "colibri" else "ollama"

    @property
    def model(self) -> str:
        return self.settings.text_model

    @property
    def base_url(self) -> str:
        return self.settings.colibri_url if self.backend == "colibri" else self.settings.ollama_url

    def describe(self) -> dict:
        return {"backend": self.backend, "model": self.model, "url": self.base_url, "configured": bool(self.model)}

    def _check(self) -> None:
        if not self.model:
            name = "MONTI_COLIBRI_MODEL" if self.backend == "colibri" else "MONTI_DECISION_MODEL"
            raise ProviderError(f"Kein lokales Textmodell eingerichtet. Setze {name} in .env und starte Monti neu.")
        if not loopback_url(self.base_url):
            raise ProviderError("Das Textmodell muss auf diesem Computer laufen (eine Loopback-Adresse wie 127.0.0.1).")

    # ------------------------------------------------------------------ requests

    def _payload(self, messages: list[dict], *, stream: bool, json_mode: bool, max_tokens: int, temperature: float) -> tuple[str, dict]:
        if self.backend == "colibri":
            return self.base_url + "/chat/completions", {
                "model": self.model, "messages": messages, "stream": stream,
                "temperature": temperature, "max_tokens": max_tokens,
            }
        payload = {
            "model": self.model, "messages": messages, "stream": stream, "think": False, "keep_alive": "10m",
            # num_ctx stays constant, or Ollama reloads the model.
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192},
        }
        if json_mode:
            payload["format"] = "json"
        return self.base_url + "/api/chat", payload

    def _content(self, result: dict) -> tuple[str, str | None]:
        if self.backend == "colibri":
            choice = result["choices"][0]
            return choice["message"].get("content") or "", choice.get("finish_reason")
        return result["message"].get("content") or "", result.get("done_reason")

    def _delta(self, line: str) -> tuple[str, bool]:
        """One streamed line -> (text delta, finished)."""
        if self.backend == "colibri":
            if not line.startswith("data:"):
                return "", False
            data = line[5:].strip()
            if data == "[DONE]":
                return "", True
            chunk = json.loads(data)
            if chunk.get("error"):
                raise ProviderError(f"Colibri meldet einen Fehler: {chunk['error']}")
            choices = chunk.get("choices") or []
            delta = (choices[0].get("delta") or {}).get("content") or "" if choices else ""
            return delta, bool(choices and choices[0].get("finish_reason"))
        chunk = json.loads(line)
        if chunk.get("error"):
            raise ProviderError(f"Ollama meldet einen Fehler: {chunk['error']}")
        return (chunk.get("message") or {}).get("content") or "", bool(chunk.get("done"))

    def _error(self, exc: Exception) -> ProviderError:
        name = "Colibri" if self.backend == "colibri" else "Ollama"
        if isinstance(exc, httpx.TimeoutException):
            return ProviderError(f"Das lokale Textmodell ({name}) hat zu lange gebraucht.")
        if isinstance(exc, httpx.HTTPStatusError):
            return ProviderError(f"Das lokale Textmodell ({name}) meldet HTTP {exc.response.status_code}. Prüfe, ob {self.model} geladen ist.")
        if isinstance(exc, httpx.RequestError):
            hint = "Starte es mit ./run.sh oder prüfe MONTI_COLIBRI_URL." if self.backend == "colibri" else "Starte Ollama und prüfe MONTI_OLLAMA_URL."
            return ProviderError(f"Das lokale Textmodell ({name}) ist nicht erreichbar. {hint}")
        return ProviderError(f"Das lokale Textmodell ({name}) hat ungültig geantwortet.")

    # ------------------------------------------------------------------ sync API (voice pipeline)

    def chat(self, messages: list[dict], *, json_mode: bool = False, on_delta: Callable[[str], None] | None = None,
             on_start: Callable[[], None] | None = None, max_tokens: int = 1024, temperature: float = 0.0) -> str:
        self._check()
        stream = on_delta is not None and not json_mode
        url, payload = self._payload(messages, stream=stream, json_mode=json_mode, max_tokens=max_tokens, temperature=temperature)
        if on_start:
            on_start()
        try:
            with httpx.Client(timeout=self.timeout, trust_env=False, transport=self.transport) as client:
                if not stream:
                    response = client.post(url, json=payload)
                    response.raise_for_status()
                    content, finish = self._content(response.json())
                    if finish == "length":
                        print("Warnung: Die Antwort wurde am Token-Limit abgeschnitten.", flush=True)
                    return THINK_BLOCK.sub("", content).strip()
                parts = []
                with client.stream("POST", url, json=payload) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.strip():
                            continue
                        delta, finished = self._delta(line)
                        if delta:
                            parts.append(delta)
                            on_delta(delta)
                        if finished:
                            break
                return "".join(parts).strip()
        except ProviderError:
            raise
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise self._error(exc) from exc

    def generate(self, prompt: str, **options) -> str:
        return self.chat([{"role": "user", "content": prompt}], **options)

    # ------------------------------------------------------------------ async API (live coach)

    async def achat_json(self, messages: list[dict], *, max_tokens: int = 800) -> dict:
        self._check()
        url, payload = self._payload(messages, stream=False, json_mode=True, max_tokens=max_tokens, temperature=0.0)
        try:
            async with httpx.AsyncClient(timeout=self.timeout, trust_env=False, transport=self.transport) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                content, finish = self._content(response.json())
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise self._error(exc) from exc
        if finish == "length":
            raise ProviderError("Das Textmodell hat sein Ausgabelimit erreicht, bevor die JSON-Antwort fertig war.")
        try:
            return parse_json_object(content)
        except ValueError as exc:
            raise ProviderError("Das Textmodell hat kein gültiges JSON geliefert. Kein Ergebnis wurde übernommen.") from exc
