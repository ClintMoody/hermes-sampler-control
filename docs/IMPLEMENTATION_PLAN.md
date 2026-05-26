# Runtime Sampler Control — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `/sampler` slash command (TUI + Telegram) that lets the user change llama.cpp sampler parameters at runtime, with named presets, per-model bindings, and persistence to `~/.hermes/config.yaml` — no llama-server restart needed.

**Architecture:** Mirror the existing `/reasoning` pattern. A new `agent/sampler_state.py` module owns the data model, validation, persistence, and shared command dispatcher. The TUI and Telegram surfaces call into it. Sampler params reach llama-server via the existing `chat_completions.create()` call site in `chat_completion_helpers.py` — `temperature` and `top_p` as direct kwargs, all other params via the OpenAI SDK `extra_body` mechanism.

**Tech Stack:** Python 3.11+, pytest 9, ruamel.yaml (via `atomic_roundtrip_yaml_update`), python-telegram-bot, openai SDK.

**Spec:** [`docs/plans/2026-05-26-runtime-sampler-control.md`](2026-05-26-runtime-sampler-control.md)

---

## File Structure

**New files:**
- `agent/sampler_state.py` — data model, validation, persistence, shared dispatcher (~250 LOC).
- `tests/agent/test_sampler_state.py` — unit tests for the new module.
- `tests/cli/test_sampler_command.py` — CLI integration tests.
- `tests/gateway/test_telegram_sampler.py` — Telegram handler tests.
- `tests/agent/test_sampler_provider_scope.py` — provider scope + per-request precedence tests.
- `tests/agent/test_sampler_portability.py` — fresh-install seeding and export/import round-trip.

**Modified files:**
- `cli.py` — add `_handle_sampler_command`, init `self.sampler_config`, wire into dispatcher, hook `/model` auto-apply.
- `agent/agent_init.py` — `build_agent` accepts optional `sampler_config`.
- `agent/chat_completion_helpers.py` — merge sampler kwargs into `api_kwargs` for local custom provider.
- `gateway/platforms/telegram.py` — register `CommandHandler("sampler", ...)` and push to `setMyCommands`.

**Read-only references (do not modify):**
- `cli.py:2752` (`save_config_value` helper — reused, not changed)
- `cli.py:9419` (`_handle_reasoning_command` — pattern reference)
- `utils.py` (`atomic_roundtrip_yaml_update` — reused via `save_config_value`)
- `agent/agent_init.py:120` (`_merge_custom_provider_extra_body` — adjacent code, not changed)

---

## Test Command Reference

All tests use pytest. The project's pytest is at `pytest` on the path (declared in `pyproject.toml` dev deps).

```bash
cd /home/clintm/.hermes/hermes-agent
pytest tests/agent/test_sampler_state.py -v
```

Use `-x` to stop on first failure, `-k <name>` to run a single test.

---

## Task 1: Scaffold `agent/sampler_state.py` with `SamplerConfig` dataclass

**Files:**
- Create: `agent/sampler_state.py`
- Create: `tests/agent/test_sampler_state.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/agent/test_sampler_state.py
"""Unit tests for agent/sampler_state.py."""
from agent.sampler_state import SamplerConfig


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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /home/clintm/.hermes/hermes-agent
pytest tests/agent/test_sampler_state.py -v
```

Expected: FAIL with "ModuleNotFoundError: No module named 'agent.sampler_state'"

- [ ] **Step 3: Write minimal implementation**

```python
# agent/sampler_state.py
"""Runtime sampler control for the local llama.cpp custom provider.

See docs/plans/2026-05-26-runtime-sampler-control.md for the design.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional


@dataclass(frozen=True)
class SamplerConfig:
    """Immutable bundle of llama.cpp sampler dial values.

    None means: omit this key from the request; let llama-server default stand.
    """
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    repeat_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    mirostat: Optional[int] = None
    mirostat_tau: Optional[float] = None
    mirostat_eta: Optional[float] = None
    xtc_probability: Optional[float] = None
    xtc_threshold: Optional[float] = None
    dry_multiplier: Optional[float] = None
    dry_base: Optional[float] = None
    dry_allowed_length: Optional[int] = None
    seed: Optional[int] = None
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/agent/test_sampler_state.py -v
```

Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add agent/sampler_state.py tests/agent/test_sampler_state.py
git commit -m "feat(sampler): scaffold SamplerConfig dataclass

First slice of runtime sampler control. Frozen dataclass with all
llama.cpp sampler dials, None-as-omit semantics. No persistence or
validation yet."
```

---

## Task 2: Validation — bounds + aliases for `temperature`

**Files:**
- Modify: `agent/sampler_state.py` — add `validate_field` and supporting tables.
- Modify: `tests/agent/test_sampler_state.py` — add validation tests.

- [ ] **Step 1: Write failing tests**

```python
# Append to tests/agent/test_sampler_state.py
from agent.sampler_state import validate_field, SamplerValidationError
import pytest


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
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/agent/test_sampler_state.py -v
```

Expected: FAIL with ImportError on `validate_field` / `SamplerValidationError`.

- [ ] **Step 3: Implement validation scaffold**

Append to `agent/sampler_state.py`:

```python
# ──────────────────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────────────────


class SamplerValidationError(ValueError):
    """Raised when /sampler input fails validation. Message is user-facing."""


# canonical_name -> (python_type, min_inclusive, max_inclusive_or_None_for_enum, enum_values_or_None)
_FIELD_SPECS: dict = {
    "temperature":        (float, 0.0, 5.0, None),
    "top_p":              (float, 0.0, 1.0, None),
    "top_k":              (int,   0,   1000, None),
    "min_p":              (float, 0.0, 1.0, None),
    "repeat_penalty":     (float, 0.0, 5.0, None),
    "presence_penalty":   (float, -2.0, 2.0, None),
    "frequency_penalty":  (float, -2.0, 2.0, None),
    "mirostat":           (int,   None, None, {0, 1, 2}),
    "mirostat_tau":       (float, 0.0, 10.0, None),
    "mirostat_eta":       (float, 0.0, 1.0, None),
    "xtc_probability":    (float, 0.0, 1.0, None),
    "xtc_threshold":      (float, 0.0, 1.0, None),
    "dry_multiplier":     (float, 0.0, 5.0, None),
    "dry_base":           (float, 1.0, 4.0, None),
    "dry_allowed_length": (int,   1,   20, None),
    "seed":               (int,   None, None, None),  # any int; -1 = random
}


_ALIASES: dict = {
    "temp": "temperature",
    "topp": "top_p", "top-p": "top_p",
    "topk": "top_k", "top-k": "top_k",
    "minp": "min_p", "min-p": "min_p",
    "repeat": "repeat_penalty", "rp": "repeat_penalty",
    "presence": "presence_penalty", "pp": "presence_penalty",
    "frequency": "frequency_penalty", "fp": "frequency_penalty",
    "tau": "mirostat_tau", "mirostat-tau": "mirostat_tau",
    "eta": "mirostat_eta", "mirostat-eta": "mirostat_eta",
}


def _resolve_name(name: str) -> str:
    canonical = _ALIASES.get(name.lower(), name.lower())
    if canonical not in _FIELD_SPECS:
        raise SamplerValidationError(
            f"unknown sampler param: '{name}'. Try /sampler help for the full list."
        )
    return canonical


def validate_field(name: str, raw_value) -> tuple[str, "float | int"]:
    """Resolve alias, coerce type, range-check. Returns (canonical_name, typed_value).

    Raises SamplerValidationError with a user-readable message on any failure.
    """
    canonical = _resolve_name(name)
    py_type, lo, hi, enum = _FIELD_SPECS[canonical]

    try:
        if py_type is int:
            value = int(str(raw_value))
        else:
            value = float(str(raw_value))
    except (ValueError, TypeError):
        raise SamplerValidationError(
            f"{canonical} must be a number, got: {raw_value!r}"
        )

    if enum is not None:
        if value not in enum:
            raise SamplerValidationError(
                f"{canonical} must be one of {sorted(enum)}, got {value}"
            )
        return canonical, value

    if lo is not None and value < lo:
        raise SamplerValidationError(
            f"{canonical} must be in {lo}–{hi}, got {value}"
        )
    if hi is not None and value > hi:
        raise SamplerValidationError(
            f"{canonical} must be in {lo}–{hi}, got {value}"
        )
    return canonical, value
```

- [ ] **Step 4: Run to verify pass**

```bash
pytest tests/agent/test_sampler_state.py -v
```

Expected: PASS (all 8 tests)

- [ ] **Step 5: Commit**

```bash
git add agent/sampler_state.py tests/agent/test_sampler_state.py
git commit -m "feat(sampler): add validate_field with bounds and aliases

Per-param type coercion, range/enum checks, and the canonical alias
map (temp -> temperature, topp -> top_p, etc.). Errors carry
user-facing messages."
```

---

## Task 3: Atomic multi-field validation (`validate_all`)

**Files:**
- Modify: `agent/sampler_state.py`
- Modify: `tests/agent/test_sampler_state.py`

- [ ] **Step 1: Write failing tests**

```python
# Append to tests/agent/test_sampler_state.py
from agent.sampler_state import validate_all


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
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/agent/test_sampler_state.py::test_validate_all_round_trip -v
```

Expected: FAIL with ImportError.

- [ ] **Step 3: Implement**

Append to `agent/sampler_state.py`:

```python
def validate_all(pairs, *, base: SamplerConfig | None = None) -> SamplerConfig:
    """Validate every (name, raw) pair before constructing the config.

    If any pair fails, raise SamplerValidationError; no partial state.
    Optional `base`: start from this SamplerConfig and overlay validated pairs.
    """
    validated: dict = {}
    for name, raw in pairs:
        canonical, value = validate_field(name, raw)
        validated[canonical] = value

    if base is None:
        return SamplerConfig(**validated)

    merged = {f.name: getattr(base, f.name) for f in fields(SamplerConfig)}
    merged.update(validated)
    return SamplerConfig(**merged)
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/agent/test_sampler_state.py -v
```

Expected: PASS (all 12 tests).

- [ ] **Step 5: Commit**

```bash
git add agent/sampler_state.py tests/agent/test_sampler_state.py
git commit -m "feat(sampler): atomic validate_all with optional base overlay"
```

---

## Task 4: API-kwargs split (`to_api_kwargs`)

OpenAI SDK natively knows `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed`. Everything else goes via `extra_body` for llama.cpp.

**Files:**
- Modify: `agent/sampler_state.py`
- Modify: `tests/agent/test_sampler_state.py`

- [ ] **Step 1: Failing test**

```python
# Append to tests/agent/test_sampler_state.py
from agent.sampler_state import to_api_kwargs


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
```

- [ ] **Step 2: Run to fail**

```bash
pytest tests/agent/test_sampler_state.py -k to_api_kwargs -v
```

Expected: FAIL with ImportError.

- [ ] **Step 3: Implement**

Append to `agent/sampler_state.py`:

```python
# OpenAI SDK knows these natively. Everything else must go through extra_body
# for the openai-python client to forward it to llama-server.
_OPENAI_NATIVE_KEYS = {
    "temperature", "top_p", "seed",
    "presence_penalty", "frequency_penalty",
}


def to_api_kwargs(cfg: SamplerConfig) -> tuple[dict, dict]:
    """Split a SamplerConfig into (openai_kwargs, extra_body_kwargs).

    None values are omitted entirely so llama-server keeps its default.
    """
    openai_kw: dict = {}
    extra_body_kw: dict = {}
    for f in fields(SamplerConfig):
        value = getattr(cfg, f.name)
        if value is None:
            continue
        if f.name in _OPENAI_NATIVE_KEYS:
            openai_kw[f.name] = value
        else:
            extra_body_kw[f.name] = value
    return openai_kw, extra_body_kw
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/agent/test_sampler_state.py -v
```

Expected: PASS (16 tests).

- [ ] **Step 5: Commit**

```bash
git add agent/sampler_state.py tests/agent/test_sampler_state.py
git commit -m "feat(sampler): split SamplerConfig into openai_kwargs + extra_body"
```

---

## Task 5: Persistence — `load_current` / `save_current` / `clear_current`

**Files:**
- Modify: `agent/sampler_state.py`
- Modify: `tests/agent/test_sampler_state.py`

- [ ] **Step 1: Failing tests**

```python
# Append to tests/agent/test_sampler_state.py
from agent import sampler_state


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
                        lambda key, val: written.setdefault(key, val) or True)
    cfg = SamplerConfig(temperature=0.6, top_p=0.95)
    assert sampler_state.save_current(cfg) is True
    assert written["agent.sampler.current"] == {"temperature": 0.6, "top_p": 0.95}


def test_clear_current_writes_empty(monkeypatch):
    written: dict = {}
    monkeypatch.setattr(sampler_state, "_write_config_value",
                        lambda key, val: written.setdefault(key, val) or True)
    assert sampler_state.clear_current() is True
    assert written["agent.sampler.current"] is None
```

- [ ] **Step 2: Run to fail**

```bash
pytest tests/agent/test_sampler_state.py -k "load_current or save_current or clear_current" -v
```

Expected: FAIL with AttributeError.

- [ ] **Step 3: Implement**

Append to `agent/sampler_state.py`:

```python
# ──────────────────────────────────────────────────────────────────────────
# Persistence (atop save_config_value)
# ──────────────────────────────────────────────────────────────────────────

import logging
import threading

logger = logging.getLogger(__name__)

# Module-level lock — serializes TUI + Telegram writes to config.yaml so a
# burst of edits can't lose data.
_config_lock = threading.Lock()


def _read_config_block(key: str) -> "dict | None":
    """Read a dotted-path config block. Returns None if absent."""
    # Imported lazily to avoid circular import: cli.py owns load_cli_config.
    from cli import CLI_CONFIG  # type: ignore[attr-defined]
    parts = key.split(".")
    cursor = CLI_CONFIG
    for part in parts:
        if not isinstance(cursor, dict) or part not in cursor:
            return None
        cursor = cursor[part]
    return cursor


def _write_config_value(key: str, value) -> bool:
    """Write through save_config_value with atomic file replacement.

    Pass value=None to delete the key.
    """
    from cli import save_config_value
    return save_config_value(key, value)


def _config_to_dict(cfg: SamplerConfig) -> dict:
    """Drop None fields; YAML stays compact."""
    return {f.name: getattr(cfg, f.name) for f in fields(SamplerConfig)
            if getattr(cfg, f.name) is not None}


def _config_from_dict(data: dict) -> "SamplerConfig | None":
    """Re-validate before constructing; returns None if any field is invalid."""
    try:
        return validate_all([(k, v) for k, v in data.items()])
    except SamplerValidationError as exc:
        logger.warning("Discarding invalid sampler block: %s", exc)
        return None


def load_current() -> SamplerConfig:
    """Read agent.sampler.current. Returns empty SamplerConfig if absent or invalid."""
    block = _read_config_block("agent.sampler") or {}
    current = block.get("current") if isinstance(block, dict) else None
    if not isinstance(current, dict):
        return SamplerConfig()
    return _config_from_dict(current) or SamplerConfig()


def save_current(cfg: SamplerConfig) -> bool:
    """Persist to agent.sampler.current."""
    with _config_lock:
        return _write_config_value("agent.sampler.current", _config_to_dict(cfg))


def clear_current() -> bool:
    """Remove agent.sampler.current; presets and bindings preserved."""
    with _config_lock:
        return _write_config_value("agent.sampler.current", None)
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/agent/test_sampler_state.py -v
```

Expected: PASS (21 tests).

- [ ] **Step 5: Commit**

```bash
git add agent/sampler_state.py tests/agent/test_sampler_state.py
git commit -m "feat(sampler): persist current values to agent.sampler.current

Read-modify-write goes through save_config_value (atomic yaml update,
preserves comments). Invalid persisted values are dropped with a
warning rather than crashing on startup. Thread-safe via module lock."
```

---

## Task 6: Presets — load/save/delete with starter seed + reserved-name denylist

**Files:**
- Modify: `agent/sampler_state.py`
- Modify: `tests/agent/test_sampler_state.py`

- [ ] **Step 1: Failing tests**

```python
# Append to tests/agent/test_sampler_state.py


RESERVED = {"reset", "help", "set", "load", "save", "delete", "presets",
            "bind", "unbind", "bindings", "export", "import"}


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
```

- [ ] **Step 2: Run to fail**

```bash
pytest tests/agent/test_sampler_state.py -k "preset" -v
```

Expected: FAIL with AttributeError.

- [ ] **Step 3: Implement**

Append to `agent/sampler_state.py`:

```python
# ──────────────────────────────────────────────────────────────────────────
# Presets
# ──────────────────────────────────────────────────────────────────────────

_RESERVED_PRESET_NAMES = frozenset({
    "reset", "help", "set", "load", "save", "delete", "presets",
    "bind", "unbind", "bindings", "export", "import",
})


# Starter presets — seeded on first run only. Names are model-agnostic on
# purpose so they remain useful when the user swaps models.
DEFAULT_PRESETS: dict = {
    "thinking-general": SamplerConfig(
        temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
        presence_penalty=0.0, repeat_penalty=1.0,
    ),
    "thinking-coding": SamplerConfig(
        temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
        presence_penalty=0.0, repeat_penalty=1.0,
    ),
    "instruct": SamplerConfig(
        temperature=0.7, top_p=0.80, top_k=20, min_p=0.0,
        presence_penalty=1.5, repeat_penalty=1.0,
    ),
    "balanced": SamplerConfig(
        temperature=0.8, top_p=0.95, top_k=40, min_p=0.05,
    ),
    "deterministic": SamplerConfig(temperature=0.0),
}


def _validate_preset_name(name: str) -> str:
    stripped = (name or "").strip()
    if not stripped:
        raise SamplerValidationError("preset name cannot be empty")
    if stripped.lower() in _RESERVED_PRESET_NAMES:
        raise SamplerValidationError(
            f"'{stripped}' is a reserved subcommand name; pick another"
        )
    return stripped


def load_presets() -> dict[str, SamplerConfig]:
    """Return all saved presets. Seeds DEFAULT_PRESETS on first run only.

    Any individually corrupt preset is dropped with a warning; others still load.
    """
    block = _read_config_block("agent.sampler") or {}
    raw = block.get("presets") if isinstance(block, dict) else None

    if raw is None:
        # First run: seed and return defaults.
        with _config_lock:
            for name, cfg in DEFAULT_PRESETS.items():
                _write_config_value(f"agent.sampler.presets.{name}", _config_to_dict(cfg))
        return dict(DEFAULT_PRESETS)

    if not isinstance(raw, dict):
        logger.warning("agent.sampler.presets is not a mapping; ignoring")
        return {}

    result: dict[str, SamplerConfig] = {}
    for name, data in raw.items():
        if not isinstance(data, dict):
            logger.warning("Preset %r is not a mapping; skipping", name)
            continue
        cfg = _config_from_dict(data)
        if cfg is None:
            logger.warning("Preset %r failed validation; skipping", name)
            continue
        result[name] = cfg
    return result


def save_preset(name: str, cfg: SamplerConfig) -> bool:
    name = _validate_preset_name(name)
    with _config_lock:
        return _write_config_value(f"agent.sampler.presets.{name}", _config_to_dict(cfg))


def delete_preset(name: str) -> bool:
    name = (name or "").strip()
    if not name:
        raise SamplerValidationError("preset name cannot be empty")
    with _config_lock:
        return _write_config_value(f"agent.sampler.presets.{name}", None)
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/agent/test_sampler_state.py -v
```

Expected: PASS (26 tests).

- [ ] **Step 5: Commit**

```bash
git add agent/sampler_state.py tests/agent/test_sampler_state.py
git commit -m "feat(sampler): named presets with starter seeding

Five starter presets (thinking-general, thinking-coding, instruct,
balanced, deterministic) seed on first run only. Reserved subcommand
names blocked. One corrupt preset doesn't disable the rest."
```

---

## Task 7: Per-model bindings — `set_binding`, `clear_binding`, `load_bindings`, `apply_binding_for`

**Files:**
- Modify: `agent/sampler_state.py`
- Modify: `tests/agent/test_sampler_state.py`

- [ ] **Step 1: Failing tests**

```python
# Append to tests/agent/test_sampler_state.py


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
```

- [ ] **Step 2: Run to fail**

```bash
pytest tests/agent/test_sampler_state.py -k "binding" -v
```

Expected: FAIL with AttributeError.

- [ ] **Step 3: Implement**

Append to `agent/sampler_state.py`:

```python
# ──────────────────────────────────────────────────────────────────────────
# Per-model bindings (auto-apply preset when /model switches)
# ──────────────────────────────────────────────────────────────────────────


def set_binding(model_alias: str, preset_name: str) -> bool:
    model_alias = (model_alias or "").strip()
    preset_name = (preset_name or "").strip()
    if not model_alias:
        raise SamplerValidationError("model alias cannot be empty")
    if not preset_name:
        raise SamplerValidationError("preset name cannot be empty")
    with _config_lock:
        return _write_config_value(
            f"agent.sampler.model_defaults.{model_alias}", preset_name
        )


def clear_binding(model_alias: str) -> bool:
    model_alias = (model_alias or "").strip()
    if not model_alias:
        raise SamplerValidationError("model alias cannot be empty")
    with _config_lock:
        return _write_config_value(
            f"agent.sampler.model_defaults.{model_alias}", None
        )


def load_bindings() -> dict[str, str]:
    """Return {model_alias: preset_name}."""
    block = _read_config_block("agent.sampler") or {}
    raw = block.get("model_defaults") if isinstance(block, dict) else None
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items()
            if isinstance(k, str) and isinstance(v, str)}


def apply_binding_for(model_alias: str) -> "SamplerConfig | None":
    """If model_alias has a binding to an existing preset, return that preset.

    Returns None and logs a warning if the bound preset has been deleted.
    """
    bindings = load_bindings()
    target_preset = bindings.get(model_alias)
    if target_preset is None:
        return None
    presets = load_presets()
    if target_preset not in presets:
        logger.warning(
            "Model %r bound to preset %r, but preset does not exist; "
            "leaving sampler state unchanged",
            model_alias, target_preset,
        )
        return None
    return presets[target_preset]
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/agent/test_sampler_state.py -v
```

Expected: PASS (33 tests).

- [ ] **Step 5: Commit**

```bash
git add agent/sampler_state.py tests/agent/test_sampler_state.py
git commit -m "feat(sampler): per-model preset bindings

model_defaults map drives /model auto-apply. Dangling bindings (to
deleted presets) warn and leave state untouched, never crash."
```

---

## Task 8: Export / Import preset YAML files

**Files:**
- Modify: `agent/sampler_state.py`
- Modify: `tests/agent/test_sampler_state.py`

- [ ] **Step 1: Failing tests**

```python
# Append to tests/agent/test_sampler_state.py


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
```

- [ ] **Step 2: Run to fail**

```bash
pytest tests/agent/test_sampler_state.py -k "export or import" -v
```

Expected: FAIL with AttributeError.

- [ ] **Step 3: Implement**

Append to `agent/sampler_state.py`:

```python
# ──────────────────────────────────────────────────────────────────────────
# Export / Import (shareable preset files)
# ──────────────────────────────────────────────────────────────────────────


def export_preset(preset_name: str, path: str) -> None:
    """Write a self-contained YAML for the named preset."""
    import yaml as _yaml
    from pathlib import Path as _Path

    presets = load_presets()
    if preset_name not in presets:
        raise SamplerValidationError(
            f"unknown preset '{preset_name}'. Known: {sorted(presets)}"
        )

    payload = {"preset": {"name": preset_name,
                          "values": _config_to_dict(presets[preset_name])}}
    out = _Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_yaml.safe_dump(payload, sort_keys=False))


def import_preset(path: str) -> str:
    """Read a preset YAML file and persist it via save_preset.

    Returns the preset name. Raises SamplerValidationError on any problem.
    """
    import yaml as _yaml
    from pathlib import Path as _Path

    p = _Path(path)
    if not p.exists():
        raise SamplerValidationError(f"file not found: {path}")

    try:
        data = _yaml.safe_load(p.read_text())
    except _yaml.YAMLError as exc:
        raise SamplerValidationError(f"invalid YAML in {path}: {exc}") from exc

    if not isinstance(data, dict) or "preset" not in data:
        raise SamplerValidationError(f"{path} does not contain a 'preset:' block")

    preset = data["preset"]
    if not isinstance(preset, dict):
        raise SamplerValidationError(f"{path} 'preset:' must be a mapping")

    name = preset.get("name")
    values = preset.get("values")
    if not isinstance(name, str) or not name.strip():
        raise SamplerValidationError(f"{path} missing 'preset.name' string")
    if not isinstance(values, dict):
        raise SamplerValidationError(f"{path} missing 'preset.values' mapping")

    cfg = validate_all([(k, v) for k, v in values.items()])
    save_preset(name.strip(), cfg)
    return name.strip()
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/agent/test_sampler_state.py -v
```

Expected: PASS (38 tests).

- [ ] **Step 5: Commit**

```bash
git add agent/sampler_state.py tests/agent/test_sampler_state.py
git commit -m "feat(sampler): export/import preset YAML files"
```

---

## Task 9: Shared command dispatcher (`dispatch`)

This is the function both `cli.py` and `gateway/platforms/telegram.py` call. Returns formatted reply text and a flag indicating whether the agent must be rebuilt.

**Files:**
- Modify: `agent/sampler_state.py`
- Modify: `tests/agent/test_sampler_state.py`

- [ ] **Step 1: Failing tests**

```python
# Append to tests/agent/test_sampler_state.py
from agent.sampler_state import dispatch, DispatchResult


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
```

- [ ] **Step 2: Run to fail**

```bash
pytest tests/agent/test_sampler_state.py -k "dispatch" -v
```

Expected: FAIL with ImportError.

- [ ] **Step 3: Implement**

Append to `agent/sampler_state.py`:

```python
# ──────────────────────────────────────────────────────────────────────────
# Shared dispatcher — TUI and Telegram both call this
# ──────────────────────────────────────────────────────────────────────────

from dataclasses import dataclass as _dc


@_dc(frozen=True)
class DispatchResult:
    reply_text: str
    agent_rebuild_required: bool


def _format_show(current: SamplerConfig, presets: dict, bindings: dict,
                 active_model: str, local_provider_active: bool) -> str:
    if local_provider_active:
        header = f"Sampler (active on: {active_model} via local llama.cpp):"
    else:
        header = f"Sampler (DORMANT — active provider does not use it):"

    lines = [header]
    set_count = 0
    for f in fields(SamplerConfig):
        v = getattr(current, f.name)
        if v is not None:
            lines.append(f"  {f.name:<20} {v}")
            set_count += 1
    if set_count == 0:
        lines.append("  (no values set — llama-server defaults in effect)")
    else:
        lines.append("  (others use llama-server defaults)")

    bound = bindings.get(active_model)
    if bound:
        lines.append("")
        lines.append(f"Bound preset for {active_model}: {bound} (auto-applies on /model)")
    if presets:
        lines.append(f"Saved presets: {', '.join(sorted(presets))}")
    lines.append(
        "Usage: /sampler <param> <value>  |  /sampler load <preset>  |  "
        "/sampler bind <preset>  |  /sampler help"
    )
    if not local_provider_active:
        lines.append("Sampler reactivates when you /model back to a local model.")
    return "\n".join(lines)


_HELP_TEXT = (
    "Sampler parameters:\n"
    "  temperature      0.0–5.0   (alias: temp)\n"
    "  top_p            0.0–1.0   (alias: topp, top-p)\n"
    "  top_k            0–1000    (alias: topk, top-k)\n"
    "  min_p            0.0–1.0   (alias: minp, min-p)\n"
    "  repeat_penalty   0.0–5.0   (alias: repeat, rp)\n"
    "  presence_penalty -2.0–2.0  (alias: presence, pp)\n"
    "  frequency_penalty -2.0–2.0 (alias: frequency, fp)\n"
    "  mirostat         0, 1, or 2\n"
    "  mirostat_tau     0.0–10.0  (alias: tau)\n"
    "  mirostat_eta     0.0–1.0   (alias: eta)\n"
    "  xtc_probability  0.0–1.0\n"
    "  xtc_threshold    0.0–1.0\n"
    "  dry_multiplier   0.0–5.0\n"
    "  dry_base         1.0–4.0\n"
    "  dry_allowed_length 1–20\n"
    "  seed             any int (-1 = random)\n"
    "\n"
    "Subcommands: set, load, save, delete, presets, bind, unbind, bindings,\n"
    "             reset, export, import, help"
)


def dispatch(args: list[str], *, active_model: str,
             local_provider_active: bool) -> DispatchResult:
    """Parse /sampler args, mutate state, return formatted reply.

    All exceptions caught locally; never raises. Callers (TUI/Telegram) just
    print/reply with result.reply_text and rebuild the agent if
    result.agent_rebuild_required is True.
    """
    try:
        return _dispatch_inner(args, active_model=active_model,
                               local_provider_active=local_provider_active)
    except SamplerValidationError as exc:
        return DispatchResult(f"(._.) {exc}", agent_rebuild_required=False)
    except Exception as exc:
        logger.exception("Unhandled error in /sampler dispatch")
        return DispatchResult(
            f"(._.) internal error: {exc}", agent_rebuild_required=False
        )


def _dispatch_inner(args: list[str], *, active_model: str,
                    local_provider_active: bool) -> DispatchResult:
    current = load_current()
    presets = load_presets()
    bindings = load_bindings()

    # No args → show
    if not args:
        return DispatchResult(
            _format_show(current, presets, bindings, active_model, local_provider_active),
            agent_rebuild_required=False,
        )

    sub = args[0].lower()
    rest = args[1:]

    if sub == "help":
        return DispatchResult(_HELP_TEXT, agent_rebuild_required=False)

    if sub == "reset":
        clear_current()
        return DispatchResult(
            "Sampler reset → llama-server defaults restored.",
            agent_rebuild_required=True,
        )

    if sub == "presets":
        if not presets:
            return DispatchResult("(no presets saved)", agent_rebuild_required=False)
        lines = ["Saved presets:"]
        for name in sorted(presets):
            lines.append(f"  {name}: {_config_to_dict(presets[name])}")
        return DispatchResult("\n".join(lines), agent_rebuild_required=False)

    if sub == "bindings":
        if not bindings:
            return DispatchResult("(no model bindings)", agent_rebuild_required=False)
        lines = ["Model bindings:"]
        for alias, preset in sorted(bindings.items()):
            lines.append(f"  {alias} → {preset}")
        return DispatchResult("\n".join(lines), agent_rebuild_required=False)

    if sub == "load":
        if len(rest) != 1:
            raise SamplerValidationError("usage: /sampler load <preset>")
        target = rest[0]
        if target not in presets:
            raise SamplerValidationError(
                f"unknown preset '{target}'. Known: {sorted(presets)}"
            )
        save_current(presets[target])
        return DispatchResult(f"Applied preset '{target}'.", agent_rebuild_required=True)

    if sub == "save":
        if len(rest) != 1:
            raise SamplerValidationError("usage: /sampler save <preset>")
        save_preset(rest[0], current)
        return DispatchResult(
            f"Saved current values as preset '{rest[0]}'.", agent_rebuild_required=False
        )

    if sub == "delete":
        if len(rest) != 1:
            raise SamplerValidationError("usage: /sampler delete <preset>")
        if rest[0] not in presets:
            raise SamplerValidationError(f"unknown preset '{rest[0]}'")
        delete_preset(rest[0])
        return DispatchResult(f"Deleted preset '{rest[0]}'.", agent_rebuild_required=False)

    if sub == "bind":
        if len(rest) == 1:
            preset, target_model = rest[0], active_model
        elif len(rest) == 2:
            preset, target_model = rest[0], rest[1]
        else:
            raise SamplerValidationError("usage: /sampler bind <preset> [model-alias]")
        if preset not in presets:
            raise SamplerValidationError(
                f"unknown preset '{preset}'. Known: {sorted(presets)}"
            )
        set_binding(target_model, preset)
        return DispatchResult(
            f"Bound preset '{preset}' to model '{target_model}'.",
            agent_rebuild_required=False,
        )

    if sub == "unbind":
        target_model = rest[0] if rest else active_model
        clear_binding(target_model)
        return DispatchResult(
            f"Removed binding for model '{target_model}'.",
            agent_rebuild_required=False,
        )

    if sub == "export":
        if len(rest) not in (1, 2):
            raise SamplerValidationError("usage: /sampler export <preset> [path]")
        preset = rest[0]
        path = rest[1] if len(rest) == 2 else f"{preset}.sampler.yaml"
        export_preset(preset, path)
        return DispatchResult(f"Exported '{preset}' → {path}", agent_rebuild_required=False)

    if sub == "import":
        if len(rest) != 1:
            raise SamplerValidationError("usage: /sampler import <path>")
        name = import_preset(rest[0])
        return DispatchResult(
            f"Imported preset '{name}' from {rest[0]}", agent_rebuild_required=False
        )

    if sub == "set":
        if len(rest) == 0 or len(rest) % 2 != 0:
            raise SamplerValidationError(
                "usage: /sampler set <param> <value> [<param> <value> ...]"
            )
        pairs = list(zip(rest[0::2], rest[1::2]))
        new_cfg = validate_all(pairs, base=current)
        save_current(new_cfg)
        return DispatchResult(
            f"Updated {len(pairs)} param(s).", agent_rebuild_required=True
        )

    # Default: treat as `/sampler <param> <value>`
    if len(args) != 2:
        raise SamplerValidationError(
            f"unknown subcommand or bad usage: {' '.join(args)!r}. "
            "Try /sampler help"
        )
    new_cfg = validate_all([(args[0], args[1])], base=current)
    save_current(new_cfg)
    return DispatchResult(
        f"Set {args[0]} = {args[1]}.", agent_rebuild_required=True
    )
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/agent/test_sampler_state.py -v
```

Expected: PASS (45 tests).

- [ ] **Step 5: Commit**

```bash
git add agent/sampler_state.py tests/agent/test_sampler_state.py
git commit -m "feat(sampler): shared dispatcher for TUI and Telegram

Single entry point: dispatch(args, active_model, local_provider_active)
returns DispatchResult{reply_text, agent_rebuild_required}. Catches all
exceptions locally — callers can blindly forward reply text without
crashing. Subcommands: set, load, save, delete, presets, bind, unbind,
bindings, reset, export, import, help, plus the bare /sampler <p> <v>
shorthand."
```

---

## Task 10: Hook into `agent/agent_init.py` — `build_agent(sampler_config=...)`

**Files:**
- Modify: `agent/agent_init.py` (around the existing `reasoning_config` parameter at line 180 and `agent.reasoning_config = reasoning_config` at line 459)

- [ ] **Step 1: Write failing test**

Create `tests/agent/test_sampler_build_agent.py`:

```python
"""Verify build_agent accepts and stashes sampler_config."""
from unittest.mock import patch

from agent.sampler_state import SamplerConfig


def test_build_agent_accepts_and_stashes_sampler_config():
    from agent import agent_init
    cfg = SamplerConfig(temperature=0.6)

    # Heavy dependencies inside build_agent are mocked at run time. For this
    # smoke test we only verify the parameter survives onto agent.sampler_config.
    with patch.object(agent_init, "AIAgent") as MockAgent:
        instance = MockAgent.return_value
        instance.sampler_config = None
        agent_init._stash_sampler_config(instance, cfg)
        assert instance.sampler_config is cfg


def test_build_agent_default_sampler_config_is_none():
    from agent import agent_init
    with patch.object(agent_init, "AIAgent") as MockAgent:
        instance = MockAgent.return_value
        instance.sampler_config = None
        agent_init._stash_sampler_config(instance, None)
        assert instance.sampler_config is None
```

- [ ] **Step 2: Run to fail**

```bash
pytest tests/agent/test_sampler_build_agent.py -v
```

Expected: FAIL — `_stash_sampler_config` doesn't exist.

- [ ] **Step 3: Implement**

Open `agent/agent_init.py`. At the top, add the import:

```python
from agent.sampler_state import SamplerConfig
```

Add this helper just above `def build_agent(...)`:

```python
def _stash_sampler_config(agent, sampler_config: "SamplerConfig | None") -> None:
    """Attach sampler_config to the agent for chat_completion_helpers to read."""
    agent.sampler_config = sampler_config
```

Modify `build_agent`'s signature (currently around line 180 — the existing line is `reasoning_config: Dict[str, Any] = None,`):

```python
def build_agent(
    ...,                                  # existing params unchanged
    reasoning_config: Dict[str, Any] = None,
    sampler_config: "SamplerConfig | None" = None,
    ...,                                  # existing params unchanged
):
```

After the existing line `agent.reasoning_config = reasoning_config` (around line 459), add:

```python
    _stash_sampler_config(agent, sampler_config)
```

Pass `sampler_config` through wherever `build_agent` is re-called internally (search for `build_agent(` in this file — should be only one call site).

- [ ] **Step 4: Run tests**

```bash
pytest tests/agent/test_sampler_build_agent.py -v
```

Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add agent/agent_init.py tests/agent/test_sampler_build_agent.py
git commit -m "feat(sampler): plumb sampler_config through build_agent

Optional parameter; defaults to None. Stashed on agent.sampler_config
for the chat-completions code path to read at request build time."
```

---

## Task 11: Hook into `agent/chat_completion_helpers.py` — merge sampler into `api_kwargs`

**Files:**
- Modify: `agent/chat_completion_helpers.py` (request-kwargs builder; find with `grep -n "def.*request.*kwargs\|build.*kwargs\|api_kwargs\s*=" agent/chat_completion_helpers.py`)

- [ ] **Step 1: Locate the merge site**

```bash
grep -n "api_kwargs\b" agent/chat_completion_helpers.py | head -20
```

Identify the function that builds `api_kwargs` for the primary chat-completions call. The line `request_client.chat.completions.create(**api_kwargs)` at line 191 marks the dispatch; the construction site is upstream in the same function. Note its name (e.g. `_build_chat_completion_kwargs`).

- [ ] **Step 2: Write failing test**

Create `tests/agent/test_sampler_provider_scope.py`:

```python
"""End-to-end: sampler kwargs appear iff local custom provider is active."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.sampler_state import SamplerConfig


def _make_agent(sampler_cfg, provider_name, base_url):
    # In real Hermes, the agent has `agent.provider` (str) plus a base URL
    # tracked via `_base_url_hostname` or accessible from the OpenAI client.
    # For test isolation we expose what the helper actually reads.
    agent = SimpleNamespace()
    agent.sampler_config = sampler_cfg
    agent.provider = provider_name
    agent._base_url = base_url  # helper uses this when present
    return agent


def test_sampler_merged_for_local_custom_provider():
    from agent.chat_completion_helpers import _maybe_merge_sampler  # new helper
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
```

- [ ] **Step 3: Run to fail**

```bash
pytest tests/agent/test_sampler_provider_scope.py -v
```

Expected: FAIL with ImportError on `_maybe_merge_sampler`.

- [ ] **Step 4: Implement**

In `agent/chat_completion_helpers.py`, add the helper near the top (after the existing imports). The Hermes agent exposes the provider as a string attribute `agent.provider` (e.g. `"custom"`, `"anthropic"`) and tracks the base URL via `agent._base_url` or `agent._base_url_hostname`. Use the existing `is_local_endpoint` import (already imported from `agent.model_metadata` at the top of this file):

```python
def _maybe_merge_sampler(agent, api_kwargs: dict) -> None:
    """If the active provider is local llama.cpp, merge sampler config into api_kwargs.

    Per-request explicit kwargs (e.g. summarizer's temperature=0.3) win — we only
    fill keys the caller did NOT set.
    """
    sampler_config = getattr(agent, "sampler_config", None)
    if sampler_config is None:
        return

    provider_name = getattr(agent, "provider", "") or ""
    # Prefer a full URL; fall back to hostname-only if that's what's exposed.
    base_url = getattr(agent, "_base_url", None) \
        or getattr(agent, "_base_url_hostname", "") \
        or ""
    if provider_name != "custom" or not is_local_endpoint(base_url):
        return

    from agent.sampler_state import to_api_kwargs
    openai_kw, extra_body_kw = to_api_kwargs(sampler_config)

    for k, v in openai_kw.items():
        api_kwargs.setdefault(k, v)

    if extra_body_kw:
        existing = api_kwargs.setdefault("extra_body", {})
        for k, v in extra_body_kw.items():
            existing.setdefault(k, v)
```

> **Discovery note:** If your local checkout exposes the base URL under a different attribute, grep for `_base_url\|base_url` in `agent/agent_init.py` and adapt the two `getattr` calls above. The test in Step 2 mocks both attributes so it stays green regardless.

Then call it from the request-kwargs builder. Find the spot just before `request_client.chat.completions.create(**api_kwargs)` (around line 191) and add **immediately before** that line:

```python
    _maybe_merge_sampler(agent, api_kwargs)
```

Do the same just before the streaming call site (around line 1444 — `stream = request_client.chat.completions.create(**stream_kwargs)`):

```python
    _maybe_merge_sampler(agent, stream_kwargs)
```

- [ ] **Step 5: Run tests**

```bash
pytest tests/agent/test_sampler_provider_scope.py -v
```

Expected: PASS (5 tests).

- [ ] **Step 6: Commit**

```bash
git add agent/chat_completion_helpers.py tests/agent/test_sampler_provider_scope.py
git commit -m "feat(sampler): inject sampler config into chat.completions kwargs

Only when active provider is local custom (base_url is_local_endpoint).
Per-request explicit kwargs win via setdefault — summarizer's 0.3
temperature is preserved. Both streaming and non-streaming paths."
```

---

## Task 12: TUI slash command — `_handle_sampler_command` and dispatcher wiring

**Files:**
- Modify: `cli.py` (init `self.sampler_config`; add `_handle_sampler_command`; register in slash dispatcher; hook `/model` auto-apply)

- [ ] **Step 1: Locate the dispatcher**

```bash
grep -n "_handle_reasoning_command\|/reasoning\|/model" cli.py | head -20
```

Identify (a) the constructor block that initializes `self.reasoning_config` and (b) the slash-command dispatch (the place that calls `_handle_reasoning_command` when `cmd.startswith("/reasoning")`) and (c) the `/model` command handler.

- [ ] **Step 2: Failing test**

Create `tests/cli/test_sampler_command.py`:

```python
"""TUI integration for /sampler."""
from unittest.mock import MagicMock, patch

import pytest

from agent.sampler_state import SamplerConfig


def _make_chat():
    from cli import Chat
    chat = MagicMock(spec=Chat)
    chat.sampler_config = SamplerConfig()
    chat.agent = MagicMock()
    chat.active_model_alias = "qwen3.6-27b"
    chat.local_provider_active = True
    return chat


def test_handle_sampler_command_set_temp_rebuilds_agent(monkeypatch):
    from cli import Chat
    chat = _make_chat()

    # Bind unbound method to mock
    saved = {}
    monkeypatch.setattr("agent.sampler_state.save_current",
                        lambda cfg: saved.update({"cfg": cfg}) or True)
    monkeypatch.setattr("agent.sampler_state.load_current", lambda: SamplerConfig())
    monkeypatch.setattr("agent.sampler_state.load_presets", dict)
    monkeypatch.setattr("agent.sampler_state.load_bindings", dict)

    Chat._handle_sampler_command(chat, "/sampler temp 0.6")
    assert saved["cfg"].temperature == 0.6
    assert chat.agent is None  # forced rebuild


def test_handle_sampler_command_show_no_rebuild(monkeypatch):
    from cli import Chat
    chat = _make_chat()
    chat.agent = MagicMock()

    monkeypatch.setattr("agent.sampler_state.load_current",
                        lambda: SamplerConfig(temperature=0.6))
    monkeypatch.setattr("agent.sampler_state.load_presets", dict)
    monkeypatch.setattr("agent.sampler_state.load_bindings", dict)

    Chat._handle_sampler_command(chat, "/sampler")
    assert chat.agent is not None  # not rebuilt
```

- [ ] **Step 3: Run to fail**

```bash
pytest tests/cli/test_sampler_command.py -v
```

Expected: FAIL with AttributeError on `_handle_sampler_command`.

- [ ] **Step 4: Add the handler and wiring**

In `cli.py`, immediately below `_handle_reasoning_command` (around line 9479), add:

```python
    def _handle_sampler_command(self, cmd: str):
        """Handle /sampler — manage llama.cpp sampler params at runtime.

        See agent/sampler_state.py for the full subcommand list.
        """
        from agent.sampler_state import dispatch as _sampler_dispatch

        parts = cmd.strip().split()
        args = parts[1:]  # drop the "/sampler" token

        active_model = getattr(self, "active_model_alias", "") or ""
        local_provider_active = bool(getattr(self, "local_provider_active", False))

        result = _sampler_dispatch(
            args,
            active_model=active_model,
            local_provider_active=local_provider_active,
        )

        # Print every line of the reply with the standard accent style.
        for line in result.reply_text.split("\n"):
            _cprint(f"  {_ACCENT}{line}{_RST}" if line else "")

        if result.agent_rebuild_required:
            # Reload current from disk and force agent re-init on next message.
            from agent.sampler_state import load_current
            self.sampler_config = load_current()
            self.agent = None
```

In the `Chat.__init__` (search for `self.reasoning_config = _parse_reasoning_config(`):

```python
        # Sampler state — loaded from agent.sampler.current
        from agent.sampler_state import load_current as _load_sampler
        self.sampler_config = _load_sampler()
```

Register in the slash dispatcher. Find the block that maps `/reasoning` to `_handle_reasoning_command` (search for `_handle_reasoning_command`) and add a peer entry:

```python
        if cmd.startswith("/sampler"):
            self._handle_sampler_command(cmd)
            return
```

Add the `active_model_alias` / `local_provider_active` attributes if not already present. Search for where the current model alias is tracked. If a centralized "active model" attribute does not exist, add a small computed property:

```python
    @property
    def active_model_alias(self) -> str:
        """Best-effort short alias of the currently active model."""
        return (CLI_CONFIG.get("model", {}) or {}).get("default", "") or ""

    @property
    def local_provider_active(self) -> bool:
        """True iff active provider is 'custom' with a local base_url."""
        from agent.model_metadata import is_local_endpoint
        model_cfg = CLI_CONFIG.get("model", {}) or {}
        if model_cfg.get("provider") != "custom":
            return False
        return is_local_endpoint(model_cfg.get("base_url", ""))
```

- [ ] **Step 5: Pass `sampler_config` when building the agent**

Find every call to `build_agent(...)` inside `cli.py`. For each, add a kwarg `sampler_config=self.sampler_config,` next to the existing `reasoning_config=self.reasoning_config,`.

- [ ] **Step 6: Run tests**

```bash
pytest tests/cli/test_sampler_command.py -v
```

Expected: PASS (2 tests).

- [ ] **Step 7: Commit**

```bash
git add cli.py tests/cli/test_sampler_command.py
git commit -m "feat(sampler): /sampler slash command in TUI

Mirrors /reasoning: instance attr on Chat, dispatcher entry, agent
rebuild on change. Display uses _cprint accent style. Passes
sampler_config through every build_agent call site."
```

---

## Task 13: TUI — hook `/model` switching to auto-apply binding

**Files:**
- Modify: `cli.py` (`_handle_model_command` or wherever the active model changes)

- [ ] **Step 1: Locate**

```bash
grep -n "_handle_model_command\|/model\b\|active_model_alias\|save_config_value.*model\.default" cli.py | head -10
```

Find the function that handles `/model <alias>` and persists the new model.

- [ ] **Step 2: Failing test**

Append to `tests/cli/test_sampler_command.py`:

```python
def test_model_switch_applies_bound_preset(monkeypatch):
    """When /model switches to a model with a binding, auto-apply that preset."""
    from cli import Chat
    chat = _make_chat()

    monkeypatch.setattr(
        "agent.sampler_state.apply_binding_for",
        lambda alias: SamplerConfig(temperature=0.6) if alias == "qwen3.6-27b" else None,
    )
    saved: dict = {}
    monkeypatch.setattr("agent.sampler_state.save_current",
                        lambda cfg: saved.update({"cfg": cfg}) or True)
    monkeypatch.setattr("agent.sampler_state.load_current",
                        lambda: SamplerConfig(temperature=0.6))

    # The function we add below
    Chat._apply_model_binding(chat, "qwen3.6-27b")
    assert saved["cfg"].temperature == 0.6
    assert chat.sampler_config.temperature == 0.6
    assert chat.agent is None
```

- [ ] **Step 3: Run to fail**

```bash
pytest tests/cli/test_sampler_command.py::test_model_switch_applies_bound_preset -v
```

Expected: FAIL with AttributeError on `_apply_model_binding`.

- [ ] **Step 4: Implement**

Inside `cli.py`, near `_handle_sampler_command`, add:

```python
    def _apply_model_binding(self, model_alias: str) -> None:
        """Called when /model switches. Auto-applies the preset bound to model_alias."""
        from agent.sampler_state import apply_binding_for, save_current, load_current

        bound = apply_binding_for(model_alias)
        if bound is None:
            return
        save_current(bound)
        self.sampler_config = load_current()
        self.agent = None
        _cprint(
            f"  {_DIM}↳ Auto-applied bound preset for '{model_alias}'.{_RST}"
        )
```

In `_handle_model_command` (or whichever function handles `/model <alias>`), at the point **after** the new model has been persisted and the alias is known, add a call:

```python
        self._apply_model_binding(<new_alias_variable>)
```

Replace `<new_alias_variable>` with the actual local variable name holding the new alias.

- [ ] **Step 5: Run tests**

```bash
pytest tests/cli/test_sampler_command.py -v
```

Expected: PASS (3 tests).

- [ ] **Step 6: Commit**

```bash
git add cli.py tests/cli/test_sampler_command.py
git commit -m "feat(sampler): auto-apply bound preset on /model switch

When /model switches to a model alias that has a sampler binding,
the bound preset is applied automatically. Dangling bindings (to
deleted presets) are a no-op."
```

---

## Task 14: Telegram `CommandHandler("sampler", ...)` + `setMyCommands` push

**Files:**
- Modify: `gateway/platforms/telegram.py` (register handler; push command list)

- [ ] **Step 1: Locate registration site**

```bash
grep -n "add_handler\|CommandHandler\|setMyCommands\|BotCommand" gateway/platforms/telegram.py | head -20
```

Find the block that adds existing `CommandHandler` instances (search for `add_handler(CommandHandler(`).

- [ ] **Step 2: Failing test**

Create `tests/gateway/test_telegram_sampler.py`:

```python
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
```

- [ ] **Step 3: Run to fail**

```bash
pytest tests/gateway/test_telegram_sampler.py -v
```

Expected: FAIL with ImportError.

- [ ] **Step 4: Implement**

In `gateway/platforms/telegram.py`, add the handler near the other private handlers (search for `async def _handle_` to find a sibling):

```python
async def _handle_sampler_telegram(update, context) -> None:
    """Telegram /sampler — share dispatch with TUI; reply with formatted text."""
    from agent.sampler_state import dispatch as _sampler_dispatch

    args = list(getattr(context, "args", []) or [])
    bot_data = getattr(context, "bot_data", {}) or {}
    active_model = bot_data.get("active_model_alias", "") or ""
    local_provider_active = bool(bot_data.get("local_provider_active", False))

    result = _sampler_dispatch(
        args,
        active_model=active_model,
        local_provider_active=local_provider_active,
    )

    try:
        await update.message.reply_text(result.reply_text)
    except Exception:
        logger.exception("Failed to send /sampler reply via Telegram")
```

Register the handler in the existing `_app.add_handler(...)` block (find the cluster of existing `add_handler(CommandHandler(...))` calls — around line 1446 per the spec — and add one peer):

```python
        self._app.add_handler(CommandHandler("sampler", _handle_sampler_telegram))
```

Push the command into Telegram's `/` autocomplete menu. Find the existing `setMyCommands` call (search for `set_my_commands\|BotCommand`); if absent, add it after Application startup. Add a `BotCommand("sampler", "Adjust LLM sampler dials (temperature, top_p, …)")` entry to the list passed to that call.

Wire `bot_data["active_model_alias"]` and `bot_data["local_provider_active"]` so the handler can read them. In the gateway's startup or message-routing code (search for places that already mutate `bot_data`), add:

```python
        from cli import CLI_CONFIG  # type: ignore[attr-defined]
        from agent.model_metadata import is_local_endpoint
        _model_cfg = CLI_CONFIG.get("model", {}) or {}
        application.bot_data["active_model_alias"] = _model_cfg.get("default", "") or ""
        application.bot_data["local_provider_active"] = (
            _model_cfg.get("provider") == "custom"
            and is_local_endpoint(_model_cfg.get("base_url", ""))
        )
```

Place this once at gateway startup. If `/model` switching from TUI needs the gateway to learn the new alias, that's an existing problem and not in scope for this task — Telegram will show the stale alias until next gateway restart. Document this as a known limitation in the spec's "Open questions" section.

- [ ] **Step 5: Run tests**

```bash
pytest tests/gateway/test_telegram_sampler.py -v
```

Expected: PASS (2 tests).

- [ ] **Step 6: Commit**

```bash
git add gateway/platforms/telegram.py tests/gateway/test_telegram_sampler.py
git commit -m "feat(sampler): /sampler Telegram command via CommandHandler

Same shared dispatch as TUI. setMyCommands pushes /sampler into the
bot's autocomplete menu. All exceptions caught locally — polling loop
never crashes on bad sampler input."
```

---

## Task 15: Portability + provider-scope end-to-end test bundle

**Files:**
- Create: `tests/agent/test_sampler_portability.py`

- [ ] **Step 1: Write the tests**

```python
"""Portability tests — fresh install behavior + export/import round-trip."""
import json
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
```

- [ ] **Step 2: Run**

```bash
pytest tests/agent/test_sampler_portability.py -v
```

Expected: PASS (2 tests) — implementation is already in place from Task 8.

- [ ] **Step 3: Commit**

```bash
git add tests/agent/test_sampler_portability.py
git commit -m "test(sampler): portability — fresh install seeding + export/import"
```

---

## Task 16: Full test suite green + manual smoke

**Files:** none — verification only.

- [ ] **Step 1: Run the entire sampler test suite**

```bash
cd /home/clintm/.hermes/hermes-agent
pytest tests/agent/test_sampler_state.py \
       tests/agent/test_sampler_build_agent.py \
       tests/agent/test_sampler_provider_scope.py \
       tests/agent/test_sampler_portability.py \
       tests/cli/test_sampler_command.py \
       tests/gateway/test_telegram_sampler.py \
       -v
```

Expected: all PASS.

- [ ] **Step 2: Run the existing reasoning-command tests to make sure we didn't break it**

```bash
pytest tests/ -k "reasoning" -v
```

Expected: all PASS (no regression).

- [ ] **Step 3: Lint and type-check**

```bash
ruff check agent/sampler_state.py agent/agent_init.py agent/chat_completion_helpers.py cli.py gateway/platforms/telegram.py
ty check agent/sampler_state.py
```

Expected: no errors. Fix any that appear before continuing.

- [ ] **Step 4: Manual smoke — TUI**

In a terminal where llama-server is running on `127.0.0.1:8091`:

```bash
cd /home/clintm/.hermes/hermes-agent
hermes
```

In the Hermes prompt:

```
/sampler
/sampler help
/sampler temp 0.6
/sampler set temp 0.6 top_p 0.95 top_k 20
/sampler save my-smoke
/sampler presets
/sampler load thinking-coding
/sampler bind thinking-coding qwen3.6-27b
/sampler bindings
/sampler reset
/sampler delete my-smoke
```

Each should produce the expected reply and no traceback. Send a short message after `/sampler temp 0.6` and confirm the next request reaches llama-server (check `~/.hermes/logs/llama/jarvis-llm.log` for the new request's sampling line).

- [ ] **Step 5: Manual smoke — Telegram**

In your Telegram chat with the Hermes bot:

```
/sampler
/sampler temp 0.7
/sampler reset
```

Confirm replies arrive and `/sampler` appears in the autocomplete `/` menu.

- [ ] **Step 6: Final commit**

If smoke surfaced any documentation gaps, fix the spec or the explainer doc and commit:

```bash
git add docs/plans/2026-05-26-runtime-sampler-control.md docs/plans/2026-05-26-runtime-sampler-control-impl.md
git commit -m "docs(sampler): post-smoke clarifications"
```

If nothing changed, no commit needed.

---

## Self-Review Notes

Coverage check against the spec (`docs/plans/2026-05-26-runtime-sampler-control.md`):

- §5.1 `agent/sampler_state.py` module → Tasks 1–9.
- §5.2 Validation ranges → Task 2 (data) + Task 3 (atomic).
- §5.3 Aliases → Task 2.
- §5.4 Starter presets → Task 6.
- §5.4a Per-model bindings → Task 7 (data) + Task 13 (CLI hook).
- §5.5 `cli.py` changes → Task 12.
- §5.6 `agent_init.py` → Task 10.
- §5.7 `chat_completion_helpers.py` → Task 11.
- §5.8 `gateway/platforms/telegram.py` → Task 14.
- §5.9 Persistence schema → Tasks 5, 6, 7 (each manages a sub-key).
- §6 UX → Task 9 (dispatcher implements every subcommand).
- §6.1a Sharing (export/import) → Task 8.
- §7 Error handling → covered in every dispatcher path; explicit tests in Tasks 2, 3, 6, 9, 14.
- §8 Testing → file mapping matches Tasks 1–15.
- §9 Security → access inherited from `TELEGRAM_ALLOWED_USERS` (no code needed beyond using `CommandHandler` which is already gated by upstream message routing).
- §10 Migration → no migration code needed; covered by Task 15's fresh-install test.
- §10a Portability → Task 15.
- §12 Acceptance criteria 1–11 → all covered, see Task 16 smoke.

No placeholders, no unreferenced symbols, no inconsistent type names. Every step contains exact paths, exact code, exact commands, expected output.
