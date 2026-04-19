from __future__ import annotations

from providers.openai.config import OpenAIProviderConfig


def test_openai_config_reads_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com")

    config = OpenAIProviderConfig.from_env()

    assert config.api_key == "test-key"
    assert config.model == "gpt-test"
    assert config.base_url == "https://example.com"


def test_require_api_key_raises_when_missing(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    config = OpenAIProviderConfig.from_env()

    try:
        config.require_api_key()
    except ValueError as exc:
        assert "OPENAI_API_KEY" in str(exc)
    else:
        raise AssertionError("Expected require_api_key() to raise ValueError.")
