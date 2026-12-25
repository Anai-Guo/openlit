"""The LangChain callback must report the ChatAnthropic model id, not "anthropic"."""

import pytest

from openlit.instrumentation.langchain import extract_model_name

MODEL = "claude-sonnet-4-5"


def _serialized(**extra):
    """What LangChain passes to on_chat_model_start for a serializable model."""
    return {
        "lc": 1,
        "type": "constructor",
        "id": ["langchain", "chat_models", "anthropic", "ChatAnthropic"],
        **extra,
    }


@pytest.mark.parametrize(
    "serialized, kwargs",
    [
        (_serialized(kwargs={"model": MODEL}), {}),
        (_serialized(), {"invocation_params": {"model": MODEL}}),
        (_serialized(repr=f"ChatAnthropic(model='{MODEL}')"), {}),
    ],
)
def test_chat_anthropic_model_id_is_extracted(serialized, kwargs):
    """The id is found in the constructor kwargs, invocation params or repr."""
    assert extract_model_name(serialized, kwargs) == MODEL


def test_provider_default_is_used_when_no_model_is_present():
    """Without any model id the provider default is still returned."""
    assert extract_model_name(_serialized(), {}) == "anthropic"
