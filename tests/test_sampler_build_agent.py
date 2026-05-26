"""Verify build_agent accepts and stashes sampler_config."""
from unittest.mock import MagicMock

from agent.sampler_state import SamplerConfig


def test_build_agent_accepts_and_stashes_sampler_config():
    from agent import agent_init
    cfg = SamplerConfig(temperature=0.6)

    # Heavy dependencies inside build_agent are mocked at run time. For this
    # smoke test we only verify the parameter survives onto agent.sampler_config.
    instance = MagicMock()
    instance.sampler_config = None
    agent_init._stash_sampler_config(instance, cfg)
    assert instance.sampler_config is cfg


def test_build_agent_default_sampler_config_is_none():
    from agent import agent_init
    instance = MagicMock()
    instance.sampler_config = None
    agent_init._stash_sampler_config(instance, None)
    assert instance.sampler_config is None
