"""TUI integration for /sampler."""
from unittest.mock import MagicMock

from agent.sampler_state import SamplerConfig


def _make_cli():
    from cli import HermesCLI
    cli = MagicMock(spec=HermesCLI)
    cli.sampler_config = SamplerConfig()
    cli.agent = MagicMock()
    cli.active_model_alias = "qwen3.6-27b"
    cli.local_provider_active = True
    return cli


def test_handle_sampler_command_set_temp_rebuilds_agent(monkeypatch):
    from cli import HermesCLI

    cli = _make_cli()

    saved = {}
    monkeypatch.setattr("agent.sampler_state.save_current",
                        lambda cfg: saved.update({"cfg": cfg}) or True)
    monkeypatch.setattr("agent.sampler_state.load_current", lambda: SamplerConfig(temperature=0.6))
    monkeypatch.setattr("agent.sampler_state.load_presets", dict)
    monkeypatch.setattr("agent.sampler_state.load_bindings", dict)

    HermesCLI._handle_sampler_command(cli, "/sampler temp 0.6")
    assert saved["cfg"].temperature == 0.6
    assert cli.agent is None  # forced rebuild


def test_handle_sampler_command_show_no_rebuild(monkeypatch):
    from cli import HermesCLI

    cli = _make_cli()
    cli.agent = MagicMock()

    monkeypatch.setattr("agent.sampler_state.load_current",
                        lambda: SamplerConfig(temperature=0.6))
    monkeypatch.setattr("agent.sampler_state.load_presets", dict)
    monkeypatch.setattr("agent.sampler_state.load_bindings", dict)

    HermesCLI._handle_sampler_command(cli, "/sampler")
    assert cli.agent is not None  # not rebuilt


def test_model_switch_applies_bound_preset(monkeypatch):
    """When /model switches to a model with a binding, auto-apply that preset."""
    from cli import HermesCLI
    chat = _make_cli()

    monkeypatch.setattr(
        "agent.sampler_state.apply_binding_for",
        lambda alias: SamplerConfig(temperature=0.6) if alias == "qwen3.6-27b" else None,
    )
    saved: dict = {}
    monkeypatch.setattr("agent.sampler_state.save_current",
                        lambda cfg: saved.update({"cfg": cfg}) or True)
    monkeypatch.setattr("agent.sampler_state.load_current",
                        lambda: SamplerConfig(temperature=0.6))

    HermesCLI._apply_model_binding(chat, "qwen3.6-27b")
    assert saved["cfg"].temperature == 0.6
    assert chat.sampler_config.temperature == 0.6
    assert chat.agent is None
