"""Unit tests for agent/sampler_state.py."""
import pytest

from agent import sampler_state
from agent.sampler_state import (
    SamplerConfig,
    SamplerValidationError,
    validate_field,
    validate_all,
    to_api_kwargs,
    dispatch,
    DispatchResult,
)


RESERVED = {"reset", "help", "set", "load", "save", "delete", "presets",
            "bind", "unbind", "bindings", "export", "import"}


def test_sampler_config_is_frozen():
    cfg = SamplerConfig(temperature=0.6)
    try:
        cfg.temperature = 0.7  # type: ignore[misc]
    except (AttributeError, Exception):
        return
    raise AssertionError("SamplerConfig must be frozen")


def test_sampler_config_defaults_are_none():
    cfg = SamplerConfig()
    assert cfg.temperature is None
    assert cfg.top_p is None
    assert cfg.top_k is None
    assert cfg.min_p is None
    assert cfg.repeat_penalty is None
    assert cfg.presence_penalty is None
    assert cfg.frequency_penalty is None
    assert cfg.mirostat is None
    assert cfg.mirostat_tau is None
    assert cfg.mirostat_eta is None
    assert cfg.xtc_probability is None
    assert cfg.xtc_threshold is None
    assert cfg.dry_multiplier is None
    assert cfg.dry_base is None
    assert cfg.dry_allowed_length is None
    assert cfg.seed is None


def test_sampler_config_accepts_all_params():
    cfg = SamplerConfig(
        temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
        repeat_penalty=1.1, presence_penalty=0.5, frequency_penalty=0.0,
        mirostat=2, mirostat_tau=5.0, mirostat_eta=0.1,
        xtc_probability=0.5, xtc_threshold=0.1,
        dry_multiplier=0.8, dry_base=1.75, dry_allowed_length=2,
        seed=42,
    )
    assert cfg.temperature == 0.6
    assert cfg.seed == 42


def test_validate_field_temperature_in_range():
    assert validate_field("temperature", "0.6") == ("temperature", 0.6)
    assert validate_field("temperature", "0.0") == ("temperature", 0.0)
    assert validate_field("temperature", "5.0") == ("temperature", 5.0)


def test_validate_field_temperature_out_of_range():
    with pytest.raises(SamplerValidationError) as exc:
        validate_field("temperature", "12.0")
    assert "0.0" in str(exc.value) and "5.0" in str(exc.value)


def test_validate_field_temperature_alias_temp():
    assert validate_field("temp", "0.6") == ("temperature", 0.6)


def test_validate_field_unknown_param():
    with pytest.raises(SamplerValidationError) as exc:
        validate_field("nope", "1.0")
    assert "unknown" in str(exc.value).lower()


def test_validate_field_non_numeric_value():
    with pytest.raises(SamplerValidationError):
        validate_field("temperature", "hot")


def test_validate_all_round_trip():
    cfg = validate_all([("temp", "0.6"), ("top_p", "0.95"), ("top_k", "20")])
    assert cfg.temperature == 0.6
    assert cfg.top_p == 0.95
    assert cfg.top_k == 20
    assert cfg.min_p is None


def test_validate_all_atomic_on_failure():
    with pytest.raises(SamplerValidationError):
        validate_all([("temp", "0.6"), ("top_p", "999"), ("top_k", "20")])


def test_validate_all_atomic_empty_returns_empty_config():
    cfg = validate_all([])
    assert cfg == SamplerConfig()


def test_validate_all_layered_over_base():
    base = SamplerConfig(temperature=0.6, top_p=0.95)
    cfg = validate_all([("min_p", "0.05")], base=base)
    assert cfg.temperature == 0.6  # preserved
    assert cfg.top_p == 0.95       # preserved
    assert cfg.min_p == 0.05       # added


def test_to_api_kwargs_empty_config():
    openai_kw, extra_body_kw = to_api_kwargs(SamplerConfig())
    assert openai_kw == {}
    assert extra_body_kw == {}


def test_to_api_kwargs_openai_native_keys():
    cfg = SamplerConfig(temperature=0.6, top_p=0.95, seed=42,
                        presence_penalty=0.5, frequency_penalty=0.0)
    openai_kw, extra_body_kw = to_api_kwargs(cfg)
    assert openai_kw == {"temperature": 0.6, "top_p": 0.95, "seed": 42,
                         "presence_penalty": 0.5, "frequency_penalty": 0.0}
    assert extra_body_kw == {}


def test_to_api_kwargs_llamacpp_specific_keys_go_in_extra_body():
    cfg = SamplerConfig(top_k=20, min_p=0.05, repeat_penalty=1.1,
                        mirostat=2, mirostat_tau=5.0)
    openai_kw, extra_body_kw = to_api_kwargs(cfg)
    assert openai_kw == {}
    assert extra_body_kw == {"top_k": 20, "min_p": 0.05, "repeat_penalty": 1.1,
                             "mirostat": 2, "mirostat_tau": 5.0}


def test_to_api_kwargs_none_values_omitted():
    cfg = SamplerConfig(temperature=0.6, top_k=None)
    openai_kw, extra_body_kw = to_api_kwargs(cfg)
    assert "top_k" not in extra_body_kw
    assert openai_kw == {"temperature": 0.6}


def test_load_current_returns_empty_when_no_config(monkeypatch, tmp_path):
    monkeypatch.setattr(sampler_state, "_read_config_block",
                        lambda key: {} if key == "agent.sampler" else None)
    cfg = sampler_state.load_current()
    assert cfg == SamplerConfig()


def test_load_current_reads_persisted_values(monkeypatch):
    persisted = {"current": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}}
    monkeypatch.setattr(sampler_state, "_read_config_block",
                        lambda key: persisted if key == "agent.sampler" else None)
    cfg = sampler_state.load_current()
    assert cfg.temperature == 0.6
    assert cfg.top_p == 0.95
    assert cfg.top_k == 20


def test_load_current_skips_corrupt_values(monkeypatch, caplog):
    persisted = {"current": {"temperature": 99.0, "top_p": 0.95}}  # temp out of range
    monkeypatch.setattr(sampler_state, "_read_config_block",
                        lambda key: persisted if key == "agent.sampler" else None)
    cfg = sampler_state.load_current()
    assert cfg == SamplerConfig()


def test_save_current_writes_to_config(monkeypatch):
    written: dict = {}
    monkeypatch.setattr(sampler_state, "_write_config_value",
                        lambda key, val: (written.update({key: val}) or True))
    cfg = SamplerConfig(temperature=0.6, top_p=0.95)
    assert sampler_state.save_current(cfg) is True
    assert written["agent.sampler.current"] == {"temperature": 0.6, "top_p": 0.95}


def test_clear_current_writes_empty(monkeypatch):
    written: dict = {}
    monkeypatch.setattr(sampler_state, "_write_config_value",
                        lambda key, val: written.setdefault(key, val) or True)
    assert sampler_state.clear_current() is True
    assert written["agent.sampler.current"] is None


def test_load_presets_seeds_starters_on_first_run(monkeypatch):
    block: dict = {}
    written: dict = {}

    def read(key):
        return block.get("agent.sampler")

    def write(key, val):
        # save_preset writes to "agent.sampler.presets.<name>" — track them
        written[key] = val
        block.setdefault("agent.sampler", {}).setdefault("presets", {})
        if key.startswith("agent.sampler.presets."):
            name = key.removeprefix("agent.sampler.presets.")
            if val is None:
                block["agent.sampler"]["presets"].pop(name, None)
            else:
                block["agent.sampler"]["presets"][name] = val
        return True

    monkeypatch.setattr(sampler_state, "_read_config_block", read)
    monkeypatch.setattr(sampler_state, "_write_config_value", write)

    presets = sampler_state.load_presets()
    assert "thinking-coding" in presets
    assert presets["thinking-coding"].temperature == 0.6
    assert "balanced" in presets
    assert "deterministic" in presets


def test_load_presets_does_not_reseed_when_user_has_presets(monkeypatch):
    block = {"agent.sampler": {"presets": {"mine": {"temperature": 0.4}}}}

    def read(key):
        return block.get("agent.sampler")

    monkeypatch.setattr(sampler_state, "_read_config_block", read)
    monkeypatch.setattr(sampler_state, "_write_config_value",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not write")))

    presets = sampler_state.load_presets()
    assert set(presets.keys()) == {"mine"}
    assert presets["mine"].temperature == 0.4


def test_save_preset_rejects_reserved_name():
    for name in RESERVED:
        with pytest.raises(SamplerValidationError):
            sampler_state.save_preset(name, SamplerConfig(temperature=0.6))


def test_save_preset_rejects_empty_name():
    with pytest.raises(SamplerValidationError):
        sampler_state.save_preset("", SamplerConfig(temperature=0.6))
    with pytest.raises(SamplerValidationError):
        sampler_state.save_preset("   ", SamplerConfig(temperature=0.6))


def test_save_and_delete_preset(monkeypatch):
    written: dict = {}
    monkeypatch.setattr(sampler_state, "_write_config_value",
                        lambda key, val: written.update({key: val}) or True)
    cfg = SamplerConfig(temperature=0.7, top_p=0.9)
    assert sampler_state.save_preset("my-creative", cfg) is True
    assert written["agent.sampler.presets.my-creative"] == {"temperature": 0.7, "top_p": 0.9}

    assert sampler_state.delete_preset("my-creative") is True
    assert written["agent.sampler.presets.my-creative"] is None


def test_set_and_load_binding(monkeypatch):
    written: dict = {}
    monkeypatch.setattr(sampler_state, "_write_config_value",
                        lambda key, val: written.update({key: val}) or True)
    assert sampler_state.set_binding("qwen3.6-27b", "thinking-coding") is True
    assert written["agent.sampler.model_defaults.qwen3.6-27b"] == "thinking-coding"


def test_load_bindings_empty(monkeypatch):
    monkeypatch.setattr(sampler_state, "_read_config_block", lambda key: None)
    assert sampler_state.load_bindings() == {}


def test_load_bindings_reads_map(monkeypatch):
    block = {"model_defaults": {"qwen3.6-27b": "thinking-coding",
                                "gemma-4-26B-A4B-it": "instruct"}}
    monkeypatch.setattr(sampler_state, "_read_config_block",
                        lambda key: block if key == "agent.sampler" else None)
    bindings = sampler_state.load_bindings()
    assert bindings == {"qwen3.6-27b": "thinking-coding",
                        "gemma-4-26B-A4B-it": "instruct"}


def test_clear_binding(monkeypatch):
    written: dict = {}
    monkeypatch.setattr(sampler_state, "_write_config_value",
                        lambda key, val: written.update({key: val}) or True)
    assert sampler_state.clear_binding("qwen3.6-27b") is True
    assert written["agent.sampler.model_defaults.qwen3.6-27b"] is None


def test_apply_binding_for_unknown_model_returns_none(monkeypatch):
    monkeypatch.setattr(sampler_state, "load_bindings", lambda: {})
    monkeypatch.setattr(sampler_state, "load_presets", dict)
    assert sampler_state.apply_binding_for("qwen3.6-27b") is None


def test_apply_binding_for_known_model_returns_preset(monkeypatch):
    monkeypatch.setattr(sampler_state, "load_bindings",
                        lambda: {"qwen3.6-27b": "thinking-coding"})
    monkeypatch.setattr(sampler_state, "load_presets",
                        lambda: {"thinking-coding": SamplerConfig(temperature=0.6)})
    cfg = sampler_state.apply_binding_for("qwen3.6-27b")
    assert cfg is not None
    assert cfg.temperature == 0.6


def test_apply_binding_for_dangling_preset_returns_none_and_warns(monkeypatch, caplog):
    monkeypatch.setattr(sampler_state, "load_bindings",
                        lambda: {"qwen3.6-27b": "deleted-preset"})
    monkeypatch.setattr(sampler_state, "load_presets", dict)
    with caplog.at_level("WARNING"):
        assert sampler_state.apply_binding_for("qwen3.6-27b") is None
    assert any("deleted-preset" in r.message for r in caplog.records)


def test_export_preset_writes_self_contained_yaml(tmp_path, monkeypatch):
    monkeypatch.setattr(sampler_state, "load_presets",
                        lambda: {"my-pre": SamplerConfig(temperature=0.42, top_k=7)})
    out = tmp_path / "x.yaml"
    sampler_state.export_preset("my-pre", str(out))
    text = out.read_text()
    assert "preset:" in text
    assert "name: my-pre" in text
    assert "temperature: 0.42" in text
    assert "top_k: 7" in text


def test_export_preset_unknown_raises(monkeypatch):
    monkeypatch.setattr(sampler_state, "load_presets", dict)
    with pytest.raises(SamplerValidationError):
        sampler_state.export_preset("nope", "/tmp/x.yaml")


def test_import_preset_round_trip(tmp_path, monkeypatch):
    src = tmp_path / "round.yaml"
    src.write_text(
        "preset:\n  name: rt\n  values:\n    temperature: 0.42\n    top_k: 7\n"
    )
    captured: dict = {}
    monkeypatch.setattr(sampler_state, "save_preset",
                        lambda name, cfg: captured.update({"name": name, "cfg": cfg}) or True)
    name = sampler_state.import_preset(str(src))
    assert name == "rt"
    assert captured["name"] == "rt"
    assert captured["cfg"].temperature == 0.42
    assert captured["cfg"].top_k == 7


def test_import_preset_rejects_invalid_yaml(tmp_path):
    src = tmp_path / "bad.yaml"
    src.write_text("not: a preset file\n")
    with pytest.raises(SamplerValidationError):
        sampler_state.import_preset(str(src))


def test_import_preset_rejects_bad_values(tmp_path):
    src = tmp_path / "bad.yaml"
    src.write_text(
        "preset:\n  name: x\n  values:\n    temperature: 99.9\n"
    )
    with pytest.raises(SamplerValidationError):
        sampler_state.import_preset(str(src))


# ──────────────────────────────────────────────────────────────────────────
# Dispatcher tests
# ──────────────────────────────────────────────────────────────────────────


def test_dispatch_show_current(monkeypatch):
    monkeypatch.setattr(sampler_state, "load_current",
                        lambda: SamplerConfig(temperature=0.6, top_p=0.95))
    monkeypatch.setattr(sampler_state, "load_presets",
                        lambda: {"a": SamplerConfig(), "b": SamplerConfig()})
    monkeypatch.setattr(sampler_state, "load_bindings", dict)
    result = dispatch([], active_model="qwen3.6-27b", local_provider_active=True)
    assert result.agent_rebuild_required is False
    assert "0.6" in result.reply_text
    assert "qwen3.6-27b" in result.reply_text
    assert "a" in result.reply_text and "b" in result.reply_text


def test_dispatch_set_one_field(monkeypatch):
    saved: dict = {}
    monkeypatch.setattr(sampler_state, "load_current", lambda: SamplerConfig())
    monkeypatch.setattr(sampler_state, "save_current",
                        lambda cfg: saved.update({"cfg": cfg}) or True)
    monkeypatch.setattr(sampler_state, "load_presets", dict)
    monkeypatch.setattr(sampler_state, "load_bindings", dict)
    result = dispatch(["temp", "0.6"], active_model="x", local_provider_active=True)
    assert result.agent_rebuild_required is True
    assert saved["cfg"].temperature == 0.6


def test_dispatch_set_multiple_atomic(monkeypatch):
    saved: dict = {}
    monkeypatch.setattr(sampler_state, "load_current", lambda: SamplerConfig())
    monkeypatch.setattr(sampler_state, "save_current",
                        lambda cfg: saved.update({"cfg": cfg}) or True)
    monkeypatch.setattr(sampler_state, "load_presets", dict)
    monkeypatch.setattr(sampler_state, "load_bindings", dict)
    result = dispatch(["set", "temp", "0.6", "top_p", "0.9"],
                      active_model="x", local_provider_active=True)
    assert result.agent_rebuild_required is True
    assert saved["cfg"].temperature == 0.6
    assert saved["cfg"].top_p == 0.9


def test_dispatch_reset(monkeypatch):
    cleared: dict = {}
    monkeypatch.setattr(sampler_state, "load_current",
                        lambda: SamplerConfig(temperature=0.6))
    monkeypatch.setattr(sampler_state, "clear_current",
                        lambda: cleared.setdefault("did", True) or True)
    monkeypatch.setattr(sampler_state, "load_presets", dict)
    monkeypatch.setattr(sampler_state, "load_bindings", dict)
    result = dispatch(["reset"], active_model="x", local_provider_active=True)
    assert result.agent_rebuild_required is True
    assert cleared.get("did") is True


def test_dispatch_load_preset(monkeypatch):
    saved: dict = {}
    monkeypatch.setattr(sampler_state, "load_current", lambda: SamplerConfig())
    monkeypatch.setattr(sampler_state, "load_presets",
                        lambda: {"coding": SamplerConfig(temperature=0.6, top_k=20)})
    monkeypatch.setattr(sampler_state, "save_current",
                        lambda cfg: saved.update({"cfg": cfg}) or True)
    monkeypatch.setattr(sampler_state, "load_bindings", dict)
    result = dispatch(["load", "coding"], active_model="x", local_provider_active=True)
    assert result.agent_rebuild_required is True
    assert saved["cfg"].temperature == 0.6
    assert saved["cfg"].top_k == 20


def test_dispatch_dormant_provider_warning(monkeypatch):
    monkeypatch.setattr(sampler_state, "load_current",
                        lambda: SamplerConfig(temperature=0.6))
    monkeypatch.setattr(sampler_state, "load_presets", dict)
    monkeypatch.setattr(sampler_state, "load_bindings", dict)
    result = dispatch([], active_model="claude-opus", local_provider_active=False)
    assert "DORMANT" in result.reply_text or "dormant" in result.reply_text


def test_dispatch_bad_input_reply_no_rebuild(monkeypatch):
    monkeypatch.setattr(sampler_state, "load_current", lambda: SamplerConfig())
    monkeypatch.setattr(sampler_state, "load_presets", dict)
    monkeypatch.setattr(sampler_state, "load_bindings", dict)
    result = dispatch(["temp", "999"], active_model="x", local_provider_active=True)
    assert result.agent_rebuild_required is False
    assert "0.0" in result.reply_text  # range hint
