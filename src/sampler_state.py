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


# ──────────────────────────────────────────────────────────────────────────
# API conversion
# ──────────────────────────────────────────────────────────────────────────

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
    out.write_text(_yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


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
        data = _yaml.safe_load(p.read_text(encoding="utf-8"))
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
