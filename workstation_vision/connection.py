"""Explicit, temporary cloud connection. A restart always returns to local inference."""

import asyncio
from copy import deepcopy
import ipaddress
import json
from urllib.parse import urlsplit

import httpx


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
VISION_MODEL = "qwen/qwen3-vl-235b-a22b-instruct"
COACH_MODEL = "qwen/qwen3-32b"


class ProviderError(Exception):
    pass


def loopback_url(url: str) -> bool:
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or parsed.username or parsed.password:
        return False
    if parsed.hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        return False


def strict_schema(schema: dict) -> dict:
    schema = deepcopy(schema)

    def visit(node):
        if isinstance(node, dict):
            node.pop("default", None)
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(schema)
    return schema


class ModelConnection:
    def __init__(self, settings):
        self.settings = settings
        self.mode = "local"
        self.vision = VISION_MODEL
        self.coach = COACH_MODEL
        self._key = ""
        self.epoch = 0
        self.pending: set[asyncio.Task] = set()

    def public(self) -> dict:
        return {"mode": self.mode, "offline_locked": self.settings.offline,
                "openrouter": {"connected": self.mode == "openrouter", "vision_model": self.vision,
                               "decision_model": self.coach}}

    def disconnect(self):
        # Synchronous: no new request can start between clearing the key and cancelling active requests.
        self.mode = "local"
        self._key = ""
        self.epoch += 1
        for task in tuple(self.pending):
            task.cancel()

    def connect(self, key: str, vision: str, coach: str):
        if self.settings.offline:
            raise ProviderError("OpenRouter ist im Offline-Modus gesperrt. Starte mit ./run.sh --online, um es zu erlauben.")
        if not key.strip() or any(char.isspace() for char in key.strip()) or len(key) > 512:
            raise ProviderError("Gib einen gültigen OpenRouter-API-Schlüssel ein.")
        if not all(value.strip() and len(value) <= 200 and not any(c.isspace() for c in value) for value in (vision, coach)):
            raise ProviderError("Gib eine Bild- und eine Coach-Modell-ID von OpenRouter ein.")
        self.disconnect()
        self._key, self.vision, self.coach = key.strip(), vision.strip(), coach.strip()
        self.mode = "openrouter"

    async def chat(self, model: str, messages: list[dict], schema: dict, max_tokens: int) -> dict:
        if self.mode != "openrouter" or self.settings.offline or not self._key:
            raise ProviderError("OpenRouter ist getrennt. Die lokale Verarbeitung ist aktiv.")
        converted = []
        for message in messages:
            content = message.get("content", "")
            if message.get("images"):
                content = [{"type": "text", "text": content}, *[
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}}
                    for image in message["images"]]]
            converted.append({"role": message["role"], "content": content})
        epoch = self.epoch
        payload = {"model": model, "messages": converted, "stream": False, "temperature": 0,
                   "max_tokens": max(256, max_tokens),
                   "response_format": {"type": "json_schema", "json_schema": {
                       "name": "monti", "strict": True, "schema": strict_schema(schema)}},
                   "provider": {"require_parameters": True, "data_collection": "deny"}}
        if model == COACH_MODEL:
            payload["reasoning"] = {"enabled": False}
        # Keep the HTTP task separate so disconnect aborts it without cancelling the API handler itself.
        task = asyncio.create_task(self._request(payload, self._key))
        self.pending.add(task)
        try:
            result = await task
            if epoch != self.epoch:
                raise ProviderError("Die Modellverbindung hat sich geändert. Starte die Kamera neu.")
            return result
        except asyncio.CancelledError:
            if epoch != self.epoch:
                raise ProviderError("OpenRouter wurde getrennt; die offene Antwort wurde verworfen.") from None
            raise
        finally:
            self.pending.discard(task)

    async def _request(self, payload: dict, key: str) -> dict:
        try:
            async with httpx.AsyncClient(timeout=self.settings.model_timeout, trust_env=False, follow_redirects=False) as client:
                response = await client.post(OPENROUTER_URL, headers={"Authorization": "Bearer " + key}, json=payload)
                response.raise_for_status()
                choice = response.json()["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise ProviderError("OpenRouter hat das Ausgabelimit erreicht. Nimm ein Modell ohne Denkmodus.")
                return json.loads(choice["message"]["content"])
        except httpx.TimeoutException:
            raise ProviderError("OpenRouter hat zu lange gebraucht. Versuche es erneut oder klicke „Offline gehen“ für lokale Modelle.") from None
        except httpx.HTTPStatusError as exc:
            hints = {401: "Prüfe deinen API-Schlüssel.", 402: "Prüfe dein OpenRouter-Guthaben.",
                     404: "Prüfe die Modell-IDs und ob strukturierte Ausgabe unterstützt wird.", 429: "Ratenlimit erreicht; warte vor dem nächsten Versuch."}
            raise ProviderError(f"OpenRouter meldet HTTP {exc.response.status_code}. " +
                                hints.get(exc.response.status_code, "Prüfe, ob das Modell Bilder und strukturiertes JSON unterstützt.")) from None
        except httpx.RequestError:
            raise ProviderError("OpenRouter ist nicht erreichbar. Versuche es erneut oder klicke „Offline gehen“.") from None
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderError("OpenRouter hat ungültig geantwortet; kein Ergebnis wurde übernommen.") from None
