"""Keep server policy tests independent of the operator's shell settings."""
import pytest


@pytest.fixture(autouse=True)
def ambiente_ferramentas(monkeypatch):
    for chave in ('LLM_HTTP_TOOL_POLICY', 'LLM_HTTP_TOOL_RETRIES',
                  'LLM_HTTP_TOOL_VALIDATION', 'LLM_HTTP_TOOL_ERROR_POLICY'):
        monkeypatch.delenv(chave, raising=False)
