import io
import json
from urllib.error import HTTPError, URLError

import pytest

from symbolic_tools.client import ClientError, OpenRouterClient


def response(content="{}", **extras):
    return {"id": "generation-1", "model": "vendor/model-v1", "provider": "Vendor",
            "created": 123, "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "choices": [{"message": {"role": "assistant", "content": content,
                                      "reasoning_details": [{"type": "reasoning.text", "text": "reasoning"}]},
                         "finish_reason": "stop"}], **extras}


def client(opener, **overrides):
    kwargs = {"api_key": "SECRET_TEST_CREDENTIAL", "model": "vendor/model-v1", "provider": "Vendor",
              "settings": {"max_tokens": 100, "temperature": 0}, "timeout_seconds": 5,
              "enabled": True, "opener": opener}
    return OpenRouterClient(**(kwargs | overrides))


MESSAGES = [{"role": "user", "content": "example"}]


def test_explicit_payload_and_metadata_no_secret():
    requests = []
    def opener(request, timeout):
        requests.append((request, timeout))
        return io.BytesIO(json.dumps(response()).encode())
    result = client(opener).complete(MESSAGES)
    request, timeout = requests[0]
    body = json.loads(request.data)
    assert body["model"] == "vendor/model-v1"
    assert body["provider"] == {"only": ["Vendor"], "allow_fallbacks": False, "require_parameters": True}
    assert body["stream"] is False
    assert timeout == 5
    assert request.get_header("Authorization") == "Bearer SECRET_TEST_CREDENTIAL"
    assert result.metadata["usage"]["prompt_tokens"] == 10
    assert result.metadata["requested_provider"] == "Vendor"
    assert result.assistant_message["reasoning_details"]
    assert "SECRET_TEST_CREDENTIAL" not in repr(result)


def test_disabled_means_no_network():
    with pytest.raises(ClientError, match="api_execution_disabled"):
        client(lambda *_: pytest.fail("network attempted"), enabled=False).complete(MESSAGES)


def test_environment_credential_injection(monkeypatch):
    monkeypatch.setenv("STUDY_TEST_KEY", "injected")
    obj = OpenRouterClient.from_environment(credential_variable="STUDY_TEST_KEY", model="vendor/model-v1",
                                            provider="Vendor", settings={"max_tokens": 1}, timeout_seconds=1)
    assert obj.enabled is False
    monkeypatch.delenv("STUDY_TEST_KEY")
    with pytest.raises(ValueError, match="missing API credential"):
        OpenRouterClient.from_environment(credential_variable="STUDY_TEST_KEY", model="vendor/model-v1",
                                           provider="Vendor", settings={"max_tokens": 1}, timeout_seconds=1)


def test_http_error_is_sanitized_and_not_retried():
    calls = []
    def opener(*args, **kwargs):
        calls.append(1)
        raise HTTPError("url", 429, "SECRET_TEST_CREDENTIAL", {}, io.BytesIO(b"secret body"))
    with pytest.raises(ClientError) as exc:
        client(opener).complete(MESSAGES)
    assert exc.value.http_status == 429
    assert "SECRET" not in str(exc.value)
    assert len(calls) == 1


@pytest.mark.parametrize("error", [URLError("secret"), TimeoutError("secret"), OSError("secret")])
def test_transport_errors_sanitized(error):
    def opener(*args, **kwargs):
        raise error
    with pytest.raises(ClientError, match="transport_error"):
        client(opener).complete(MESSAGES)


@pytest.mark.parametrize("data,kind", [(b"bad-json", "invalid_json_response"),
                                      (b"[]", "invalid_response"),
                                      (b'{"error":{"message":"secret"}}', "provider_error"),
                                      (b'{"choices":[]}', "invalid_choices"),
                                      (json.dumps(response(content=None)).encode(), "missing_text_content"),
                                      (json.dumps(response(content=" ")).encode(), "empty_text_content")])
def test_invalid_responses_are_operational_errors(data, kind):
    with pytest.raises(ClientError, match=kind):
        client(lambda *args, **kwargs: io.BytesIO(data)).complete(MESSAGES)


@pytest.mark.parametrize("overrides", [{"model": "vendor/latest"}, {"provider": ""},
                                      {"settings": {"max_tokens": 10, "model": "other"}},
                                      {"settings": {"max_tokens": True}},
                                      {"timeout_seconds": 0}])
def test_configuration_cannot_override_routing(overrides):
    with pytest.raises(ValueError):
        client(None, **overrides)


def test_generation_settings_snapshot_and_reasoning_continuation():
    settings = {"max_tokens": 100, "reasoning": {"effort": "high"}}
    payloads = []
    def opener(request, **kwargs):
        payloads.append(json.loads(request.data))
        return io.BytesIO(json.dumps(response()).encode())
    obj = client(opener, settings=settings)
    settings["reasoning"]["effort"] = "low"
    first = obj.complete(MESSAGES)
    obj.complete(MESSAGES + [first.assistant_message, {"role": "user", "content": "continue"}])
    assert payloads[0]["reasoning"] == {"effort": "high"}
    assert payloads[1]["messages"][1]["reasoning_details"]


def test_http_diagnostic_captures_status_and_redacts_credential():
    def opener(*args,**kwargs):
        body=json.dumps({'error':{'code':429,'message':'limit SECRET_TEST_CREDENTIAL'}}).encode()
        raise HTTPError('url',429,'rate limited',{'Retry-After':'60'},io.BytesIO(body))
    with pytest.raises(ClientError) as error:
        client(opener).complete(MESSAGES)
    assert error.value.diagnostic['retry_after']=='60'
    assert error.value.diagnostic['provider_code']==429
    assert 'SECRET_TEST_CREDENTIAL' not in repr(error.value.diagnostic)
