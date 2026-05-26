"""End-to-end: sampler kwargs appear iff local custom provider is active."""
from types import SimpleNamespace

from agent.sampler_state import SamplerConfig


def _make_agent(sampler_cfg, provider_name, base_url):
    # In real Hermes, the agent has `agent.provider` (str) plus a base URL
    # tracked via `_base_url_hostname` or accessible from the OpenAI client.
    # For test isolation we expose what the helper actually reads.
    agent = SimpleNamespace()
    agent.sampler_config = sampler_cfg
    agent.provider = provider_name
    agent._base_url = base_url
    return agent


def test_sampler_merged_for_local_custom_provider():
    from agent.chat_completion_helpers import _maybe_merge_sampler
    agent = _make_agent(SamplerConfig(temperature=0.6, top_k=20),
                        provider_name="custom",
                        base_url="http://127.0.0.1:8091/v1")
    kwargs: dict = {}
    _maybe_merge_sampler(agent, kwargs)
    assert kwargs["temperature"] == 0.6
    assert kwargs["extra_body"]["top_k"] == 20


def test_sampler_NOT_merged_for_anthropic_provider():
    from agent.chat_completion_helpers import _maybe_merge_sampler
    agent = _make_agent(SamplerConfig(temperature=0.6, top_k=20),
                        provider_name="anthropic",
                        base_url="https://api.anthropic.com")
    kwargs: dict = {}
    _maybe_merge_sampler(agent, kwargs)
    assert kwargs == {}


def test_explicit_temperature_wins_over_sampler():
    from agent.chat_completion_helpers import _maybe_merge_sampler
    agent = _make_agent(SamplerConfig(temperature=0.6, top_k=20),
                        provider_name="custom",
                        base_url="http://127.0.0.1:8091/v1")
    kwargs = {"temperature": 0.3}   # caller (e.g. summarizer) set this explicitly
    _maybe_merge_sampler(agent, kwargs)
    assert kwargs["temperature"] == 0.3  # explicit wins
    assert kwargs["extra_body"]["top_k"] == 20  # other params still merged


def test_sampler_NOT_merged_for_remote_custom_provider():
    """A 'custom' provider whose base_url is NOT localhost is treated as remote."""
    from agent.chat_completion_helpers import _maybe_merge_sampler
    agent = _make_agent(SamplerConfig(temperature=0.6, top_k=20),
                        provider_name="custom",
                        base_url="https://api.example.com/v1")
    kwargs: dict = {}
    _maybe_merge_sampler(agent, kwargs)
    assert kwargs == {}


def test_no_sampler_config_is_safe():
    from agent.chat_completion_helpers import _maybe_merge_sampler
    agent = _make_agent(None,
                        provider_name="custom",
                        base_url="http://127.0.0.1:8091/v1")
    kwargs: dict = {}
    _maybe_merge_sampler(agent, kwargs)
    assert kwargs == {}
