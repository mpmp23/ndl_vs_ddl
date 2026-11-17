"""Explicit, non-streaming OpenRouter transport. No automatic paid calls or retries.

Credentials are injected or loaded by the caller-selected environment variable;
this module never reads a .env file. Transport failures are not model tool attempts.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
SETTINGS = {"max_tokens", "temperature", "top_p", "seed", "reasoning", "response_format"}


class ClientError(RuntimeError):
    def __init__(self, kind: str, *, http_status: int | None = None, diagnostic: dict | None = None):
        self.kind, self.http_status = kind, http_status
        self.diagnostic = diagnostic or {}
        super().__init__(kind + (f" (HTTP {http_status})" if http_status is not None else ""))


@dataclass(frozen=True)
class Completion:
    content: str
    assistant_message: dict
    metadata: dict


class OpenRouterClient:
    def __init__(self, *, api_key: str, model: str, provider: str, settings: dict,
                 timeout_seconds: float, enabled: bool = False, opener=None):
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("missing API credential")
        if not isinstance(model, str) or "/" not in model or "latest" in model.lower():
            raise ValueError("explicit non-latest model identifier required")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("explicit provider required")
        if not isinstance(settings, dict) or set(settings) - SETTINGS:
            raise ValueError("unapproved generation setting")
        if type(settings.get("max_tokens")) is not int or settings["max_tokens"] <= 0:
            raise ValueError("positive max_tokens required")
        if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("positive finite transport timeout required")
        if type(enabled) is not bool:
            raise ValueError("enabled must be Boolean")
        self._api_key, self.model, self.provider = api_key, model, provider
        self._settings_json = json.dumps(settings, allow_nan=False)
        self.timeout_seconds, self.enabled = timeout_seconds, enabled
        self._opener = opener or urlopen

    @classmethod
    def from_environment(cls, *, credential_variable="OPENROUTER_API_KEY", **kwargs):
        return cls(api_key=os.environ.get(credential_variable, ""), **kwargs)

    def complete(self, messages: list[dict]) -> Completion:
        if not self.enabled:
            raise ClientError("api_execution_disabled")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        for message in messages:
            if (not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}
                    or not isinstance(message.get("content"), str)):
                raise ValueError("invalid text-message protocol")
        settings = json.loads(self._settings_json)
        payload = {**settings, "model": self.model, "messages": messages, "stream": False,
                   "provider": {"only": [self.provider], "allow_fallbacks": False,
                                "require_parameters": True}}
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = Request(ENDPOINT, data=body, method="POST",
                          headers={"Authorization": "Bearer " + self._api_key,
                                   "Content-Type": "application/json"})
        started_at = datetime.now(timezone.utc).isoformat()
        before = time.perf_counter()
        try:
            with self._opener(request, timeout=self.timeout_seconds) as response:
                raw = response.read()
        except HTTPError as error:
            # Persist bounded provider diagnostics without headers or credentials.
            diagnostic={"retry_after":error.headers.get("Retry-After") if error.headers else None}
            try:
                payload=json.loads(error.read())
                details=payload.get("error",{})
                if isinstance(details,dict):
                    diagnostic["provider_code"]=details.get("code")
                    diagnostic["provider_message"]=str(details.get("message",""))[:1000].replace(self._api_key,"[REDACTED]")
            except (ValueError,UnicodeError,AttributeError):
                pass
            raise ClientError("http_error", http_status=error.code, diagnostic=diagnostic) from None
        except (URLError, TimeoutError, OSError):
            raise ClientError("transport_error") from None
        elapsed = time.perf_counter() - before
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeError):
            raise ClientError("invalid_json_response") from None
        if not isinstance(data, dict):
            raise ClientError("invalid_response")
        if "error" in data:
            raise ClientError("provider_error")
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ClientError("invalid_choices")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ClientError("missing_text_content")
        if not message["content"].strip():
            raise ClientError("empty_text_content")
        # Preserve reasoning_details for providers requiring them on subsequent turns.
        assistant = {k: message[k] for k in ("role", "content", "reasoning", "reasoning_details") if k in message}
        assistant["role"] = "assistant"
        metadata = {k: data.get(k) for k in ("id", "model", "provider", "created", "usage", "system_fingerprint")}
        metadata.update({"requested_model": self.model, "requested_provider": self.provider,
                         "settings": settings, "finish_reason": choice.get("finish_reason"),
                         "started_at": started_at, "elapsed_seconds": elapsed})
        return Completion(message["content"], assistant, metadata)
