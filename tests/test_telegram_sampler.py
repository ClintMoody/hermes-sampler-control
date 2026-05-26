"""Telegram /sampler command — shared dispatch with TUI."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.sampler_state import SamplerConfig


@pytest.fixture
def fake_update():
    """Minimal Update stub with a text message."""
    msg = MagicMock()
    msg.reply_text = AsyncMock()
    msg.text = "/sampler temp 0.6"
    update = SimpleNamespace(message=msg, effective_user=SimpleNamespace(id=1))
    return update


@pytest.mark.asyncio
async def test_telegram_sampler_command_set_temp(fake_update, monkeypatch):
    from gateway.platforms.telegram import _handle_sampler_telegram

    saved = {}
    monkeypatch.setattr("agent.sampler_state.save_current",
                        lambda cfg: saved.update({"cfg": cfg}) or True)
    monkeypatch.setattr("agent.sampler_state.load_current", lambda: SamplerConfig())
    monkeypatch.setattr("agent.sampler_state.load_presets", dict)
    monkeypatch.setattr("agent.sampler_state.load_bindings", dict)

    ctx = SimpleNamespace(args=["temp", "0.6"],
                          bot_data={"active_model_alias": "qwen3.6-27b",
                                    "local_provider_active": True})

    await _handle_sampler_telegram(fake_update, ctx)

    fake_update.message.reply_text.assert_awaited_once()
    reply = fake_update.message.reply_text.await_args.args[0]
    assert "temperature" in reply or "Set" in reply
    assert saved["cfg"].temperature == 0.6


@pytest.mark.asyncio
async def test_telegram_sampler_bad_input_replies_without_crashing(fake_update, monkeypatch):
    from gateway.platforms.telegram import _handle_sampler_telegram

    monkeypatch.setattr("agent.sampler_state.load_current", lambda: SamplerConfig())
    monkeypatch.setattr("agent.sampler_state.load_presets", dict)
    monkeypatch.setattr("agent.sampler_state.load_bindings", dict)

    ctx = SimpleNamespace(args=["temp", "999"],
                          bot_data={"active_model_alias": "x",
                                    "local_provider_active": True})

    await _handle_sampler_telegram(fake_update, ctx)

    fake_update.message.reply_text.assert_awaited_once()
    reply = fake_update.message.reply_text.await_args.args[0]
    assert "0.0" in reply  # range hint
