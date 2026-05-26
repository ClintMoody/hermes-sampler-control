"""Portability tests — fresh install behavior + export/import round-trip."""
from pathlib import Path

import pytest

from agent.sampler_state import (
    DEFAULT_PRESETS,
    SamplerConfig,
    export_preset,
    import_preset,
    load_presets,
)


def test_fresh_install_seeds_starter_presets(monkeypatch):
    """Brand-new Hermes install: agent.sampler missing entirely → starters seeded."""
    import agent.sampler_state as ss

    monkeypatch.setattr(ss, "_read_config_block", lambda key: None)
    written: dict = {}
    monkeypatch.setattr(ss, "_write_config_value",
                        lambda key, val: written.update({key: val}) or True)

    presets = load_presets()
    assert set(presets) == set(DEFAULT_PRESETS)
    # Every default got persisted
    for name in DEFAULT_PRESETS:
        assert f"agent.sampler.presets.{name}" in written


def test_export_import_round_trip_preserves_values(tmp_path, monkeypatch):
    """Export from install-A; import on install-B; preset matches byte-for-byte."""
    import agent.sampler_state as ss

    source_presets = {"my-custom": SamplerConfig(
        temperature=0.42, top_p=0.93, top_k=17, min_p=0.05,
        repeat_penalty=1.1, mirostat=2, seed=1234,
    )}
    monkeypatch.setattr(ss, "load_presets", lambda: source_presets)

    out = tmp_path / "my-custom.sampler.yaml"
    export_preset("my-custom", str(out))
    assert out.exists()

    # Simulate install-B: empty presets, capture save_preset calls
    captured: dict = {}
    monkeypatch.setattr(ss, "save_preset",
                        lambda name, cfg: captured.update({name: cfg}) or True)

    imported_name = import_preset(str(out))
    assert imported_name == "my-custom"
    assert captured["my-custom"] == source_presets["my-custom"]
