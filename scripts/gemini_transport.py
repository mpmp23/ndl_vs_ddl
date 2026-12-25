"""Capture response diagnostics before the frozen client rejects a response.

No prompts, reasoning text, credentials, or answer text are written to sidecars.
Request parameters are unchanged. No automatic requests or retries are added.
"""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
from uuid import uuid4

from symbolic_tools.client import ClientError, OpenRouterClient


def safe_usage(value):
    if not isinstance(value, dict):
        return None
    result = {k: value[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cost')
              if type(value.get(k)) in (int, float)}
    for key in ('completion_tokens_details', 'prompt_tokens_details'):
        detail = value.get(key)
        if isinstance(detail, dict):
            result[key] = {k: v for k, v in detail.items() if type(v) in (int, float)}
    return result


class CapturedResponse:
    def __init__(self, response, capture):
        self.response = response
        self.capture = capture

    def __enter__(self):
        self.response.__enter__()
        return self

    def __exit__(self, *args):
        return self.response.__exit__(*args)

    def read(self):
        raw = self.response.read()
        return self.capture(raw)


class DiagnosticClient(OpenRouterClient):
    def __init__(self, *, diagnostics_directory, **kwargs):
        super().__init__(**kwargs)
        self.diagnostics_directory = Path(diagnostics_directory)
        self.original_opener = self._opener
        self._opener = self.capture_open
        self.last_diagnostic = None

    def capture_open(self, request, **kwargs):
        return CapturedResponse(self.original_opener(request, **kwargs), self.capture)

    def capture(self, raw):
        metadata = {'started_at': self.started_at, 'elapsed_seconds': time.perf_counter() - self.started,
                    'requested_model': self.model, 'requested_provider': self.provider,
                    'settings': json.loads(self._settings_json)}
        diagnostic = {'metadata': metadata, 'response_sha256': sha256(raw).hexdigest()}
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeError):
            data = None
        if isinstance(data, dict):
            for key in ('id', 'model', 'provider', 'created'):
                if isinstance(data.get(key), (str, int, float)):
                    metadata[key] = data[key]
            metadata['usage'] = safe_usage(data.get('usage'))
            choices = data.get('choices')
            choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
            for key in ('finish_reason', 'native_finish_reason'):
                if isinstance(choice.get(key), str):
                    metadata[key] = choice[key]
            message = choice.get('message')
            message = message if isinstance(message, dict) else {}
            content = message.get('content')
            diagnostic.update(response_keys=sorted(data), choice_keys=sorted(choice),
                              message_keys=sorted(message), content_type=type(content).__name__,
                              content_characters=len(content) if isinstance(content, str) else None,
                              reasoning_present=bool(message.get('reasoning') or message.get('reasoning_details')))
            # Accept explicitly typed text blocks, preserving only their existing
            # text. Never use a reasoning block as the answer.
            if isinstance(content, list):
                diagnostic['content_block_types'] = [x.get('type') if isinstance(x, dict) else type(x).__name__ for x in content]
                if content and all(isinstance(x, dict) and x.get('type') in {'text', 'output_text'} and isinstance(x.get('text'), str) for x in content):
                    message['content'] = ''.join(x['text'] for x in content)
                    raw = json.dumps(data, ensure_ascii=False).encode()
                    diagnostic['normalized_text_blocks'] = True
        self.diagnostics_directory.mkdir(parents=True, exist_ok=True)
        path = self.diagnostics_directory / (uuid4().hex + '.json')
        text = json.dumps(diagnostic, indent=2, allow_nan=False) + '\n'
        path.write_text(text)
        diagnostic['response_diagnostic_sha256'] = sha256(text.encode()).hexdigest()
        self.last_diagnostic = diagnostic
        return raw

    def complete(self, messages):
        self.last_diagnostic = None
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.started = time.perf_counter()
        try:
            result = super().complete(messages)
        except ClientError as error:
            if self.last_diagnostic is None:
                raise
            diagnostic = {**error.diagnostic, **self.last_diagnostic}
            kind = error.kind
            if kind in {'missing_text_content', 'empty_text_content'} and diagnostic['metadata'].get('finish_reason') == 'length':
                kind = 'output_token_limit_no_text'
            raise ClientError(kind, http_status=error.http_status, diagnostic=diagnostic) from None
        if self.last_diagnostic:
            result.metadata['response_diagnostic_sha256'] = self.last_diagnostic['response_diagnostic_sha256']
        return result
