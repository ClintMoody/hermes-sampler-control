# Runtime Sampler Control for Local llama.cpp Models

**Status:** Design — not yet implemented
**Author:** drafted with Claude as technical guardian
**Date:** 2026-05-26
**Related:** [[2026-05-02-telegram-dm-user-managed-multisession-topics]]

---

## 1. Problem

User runs llama-server (llama.cpp) locally and reaches it through Hermes' `custom` provider at `http://127.0.0.1:8091/v1`. To change sampler parameters (temperature, top_p, top_k, min_p, repeat_penalty, etc.) today, the only options are:

1. Restart llama-server with different CLI flags — heavy and slow (model reloads).
2. Edit a per-request override in client code — requires touching code each time.
3. Use llama-server's `/props` writer — partial coverage, no persistence, no Hermes-side visibility.

There is no way to change sampler values **on the fly** from inside Hermes (TUI or Telegram). This spec adds that capability.

## 2. Goals

- Change any llama.cpp sampler parameter at runtime from inside Hermes, with no llama-server restart.
- Same syntax in TUI and Telegram surfaces.
- Persist values across Hermes restarts; provide an easy way to clear them.
- Support named presets (atomic save/load), with a starter set of recommended presets seeded on first run.
- **Per-model preset binding**: optionally bind a preset to a model alias so `/model` switching auto-applies the right preset. Different models inevitably want different sampler values; users shouldn't have to retype them.
- Sampler config applies only to local llama.cpp (`custom`) provider; cloud providers ignore it.
- Per-request explicit `temperature` (e.g. trajectory summarizer's `0.3`) wins over the global sampler.
- **Portability**: the design is machine-agnostic. Nothing is hardcoded to a specific user's paths, models, or hardware. Preset bundles can be shared between Hermes installs by copying the `agent.sampler` config block.

## 3. Non-goals (explicit YAGNI)

- Per-profile sampler defaults (local-model / jarvis / etc.). Profiles aren't the right scope for sampler.
- A web/dashboard UI. CLI + Telegram is enough.
- Modifying llama-server's `/props`. We change what Hermes sends per request; llama-server stays untouched.
- Letting the agent self-modify sampler mid-task. Out of scope; possible future extension.
- A drop-in preset directory (`~/.hermes/sampler_presets/*.yaml`). The `agent.sampler.presets` map in `config.yaml` is enough for now; add the directory only if managing more than ~10 presets becomes painful.

## 4. Approach (Approach A in brainstorming)

Mirror the existing `/reasoning` slash-command pattern. The relevant scaffolding already exists:

- `cli.py` stores `self.reasoning_config` and rebuilds the agent on change (`self.agent = None`).
- `agent_init.py:build_agent()` accepts `reasoning_config` and passes it to the agent runtime.
- `chat_completion_helpers.py` merges per-call params into `api_kwargs` before `client.chat.completions.create(**api_kwargs)`.
- `agent_init.py:_merge_custom_provider_extra_body` already exists for injecting llama.cpp-specific keys (top_k, min_p, …) into the request `extra_body` — the OpenAI SDK doesn't know these natively.

We add a thin parallel pathway for sampler config that reuses every one of those hooks.

Alternative approaches considered and rejected:

- **Heavier `sampler_control` module** with observers and a typed registry — over-engineered for current scope.
- **Talk to llama-server `/props` directly** — bypasses Hermes; loses persistence and UI visibility; partial param coverage.

## 5. Components

### 5.1 `agent/sampler_state.py` (new module, ~150 LOC)

Single source of truth for the data model, validation, persistence, and request-body conversion. Both the TUI dispatcher and the Telegram `CommandHandler` call into this module — no duplicated logic between surfaces.

```python
@dataclass(frozen=True)
class SamplerConfig:
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    mirostat: int | None = None           # 0/1/2
    mirostat_tau: float | None = None
    mirostat_eta: float | None = None
    xtc_probability: float | None = None
    xtc_threshold: float | None = None
    dry_multiplier: float | None = None
    dry_base: float | None = None
    dry_allowed_length: int | None = None
    seed: int | None = None
```

`None` means "omit this key from the request — let llama-server's default stand."

Public API:

| Function | Purpose |
|---|---|
| `load_current() -> SamplerConfig` | Read `agent.sampler.current` from `~/.hermes/config.yaml`. |
| `save_current(cfg)` | Persist current config via `save_config_value`. |
| `clear_current()` | Remove `agent.sampler.current` entirely. |
| `load_presets() -> dict[str, SamplerConfig]` | Read `agent.sampler.presets.*`. Seed DavidAU defaults on first run if absent. |
| `save_preset(name, cfg)` / `delete_preset(name)` | Manage named presets. |
| `validate_field(name, raw) -> typed` | Parse + range-check one param. Raises `SamplerValidationError` with human message. |
| `validate_all(pairs) -> SamplerConfig` | Atomic: validate every pair before constructing the config. |
| `to_api_kwargs(cfg) -> tuple[dict, dict]` | Returns `(openai_kwargs, extra_body_kwargs)` so callers don't have to know which params go where. `temperature` and `top_p` go in `openai_kwargs`; everything else in `extra_body_kwargs`. |
| `dispatch(args, *, current, presets) -> DispatchResult` | Shared command parser. Returns a `DispatchResult` describing what changed plus a formatted reply text. |
| `DEFAULT_PRESETS: dict[str, SamplerConfig]` | DavidAU's three presets. |

Internal: a module-level `threading.Lock` wraps every read-modify-write to the config file so simultaneous edits from TUI and Telegram don't race.

### 5.2 Validation ranges

Hard bounds enforced at every input boundary:

| Param | Type | Valid range | Notes |
|---|---|---|---|
| `temperature` | float | `0.0 – 5.0` | 0 = greedy |
| `top_p` | float | `0.0 – 1.0` | |
| `top_k` | int | `0 – 1000` | 0 disables top-k |
| `min_p` | float | `0.0 – 1.0` | |
| `repeat_penalty` | float | `0.0 – 5.0` | 1.0 = off |
| `presence_penalty` | float | `-2.0 – 2.0` | |
| `frequency_penalty` | float | `-2.0 – 2.0` | |
| `mirostat` | int | `{0, 1, 2}` | enum |
| `mirostat_tau` | float | `0.0 – 10.0` | |
| `mirostat_eta` | float | `0.0 – 1.0` | |
| `xtc_probability` | float | `0.0 – 1.0` | |
| `xtc_threshold` | float | `0.0 – 1.0` | |
| `dry_multiplier` | float | `0.0 – 5.0` | |
| `dry_base` | float | `1.0 – 4.0` | |
| `dry_allowed_length` | int | `1 – 20` | |
| `seed` | int | any int | `-1` = non-deterministic |

### 5.3 Aliases (input only — canonical names stored)

```
temp        -> temperature
topp top-p  -> top_p
topk top-k  -> top_k
minp min-p  -> min_p
repeat rp   -> repeat_penalty
presence pp -> presence_penalty
frequency fp -> frequency_penalty
tau         -> mirostat_tau
eta         -> mirostat_eta
mirostat-tau -> mirostat_tau
mirostat-eta -> mirostat_eta
```

### 5.4 Starter presets (seeded once on first run)

```yaml
thinking-general: {temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0, presence_penalty: 0.0, repeat_penalty: 1.0}
thinking-coding:  {temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0.0, presence_penalty: 0.0, repeat_penalty: 1.0}
instruct:         {temperature: 0.7, top_p: 0.80, top_k: 20, min_p: 0.0, presence_penalty: 1.5, repeat_penalty: 1.0}
balanced:         {temperature: 0.8, top_p: 0.95, top_k: 40, min_p: 0.05}
deterministic:    {temperature: 0.0}
```

Source: DavidAU's recommended Qwen3.6 sets, plus two generic fallbacks (`balanced` matching llama.cpp's documented defaults, `deterministic` for reproducible runs). These names are model-agnostic so they remain useful when the user loads a different model. Seeded only on first run — never overwritten if the user has saved their own. The user can `/sampler delete <name>` any starter they don't want.

### 5.4a Per-model preset binding

```yaml
agent:
  sampler:
    model_defaults:
      qwen3.6-27b: thinking-coding
      gemma-4-26B-A4B-it: instruct
      nemotron-cascade: balanced
```

When `/model <alias>` switches the active model, the dispatcher checks `model_defaults[<alias>]`. If a binding exists and the named preset still exists, the dispatcher calls `sampler_state.apply_preset(<preset>)` before returning. If the binding points to a deleted preset, log a warning and continue with the previous sampler state untouched.

Bindings are managed through new subcommands (see §6.1). Bindings are *suggestions* — the user can always override with a direct `/sampler temp 0.6` after a `/model` switch; the override sticks until the next `/model` change.

### 5.5 `cli.py` changes (TUI)

- Add `self.sampler_config: SamplerConfig` instance attribute. Initialised from `sampler_state.load_current()` in `__init__`.
- Add `_handle_sampler_command(self, cmd: str)` next to `_handle_reasoning_command`. Calls into `sampler_state.dispatch(...)` and prints the returned formatted reply.
- Register `/sampler` in the existing slash-command dispatcher.
- On every change that mutates `sampler_config`, set `self.agent = None` to force an agent rebuild on next message (same rebuild trigger `/reasoning` uses).

### 5.6 `agent/agent_init.py` changes

- `build_agent(... , sampler_config: SamplerConfig | None = None)` — new optional parameter.
- Stash on `agent.sampler_config`. No other change to this file; the existing `_merge_custom_provider_extra_body` hook continues to do its job for static custom-provider `extra_body` from `config.yaml`, which is orthogonal to runtime sampler.

### 5.7 `agent/chat_completion_helpers.py` changes

In the request-kwargs builder (the path that currently merges `reasoning_config` into `api_kwargs`):

```python
if _is_custom_local_provider(agent) and agent.sampler_config is not None:
    openai_kw, extra_body_kw = sampler_state.to_api_kwargs(agent.sampler_config)

    # Per-request explicit temperature wins
    for k, v in openai_kw.items():
        api_kwargs.setdefault(k, v)

    if extra_body_kw:
        api_kwargs.setdefault("extra_body", {}).update(extra_body_kw)
```

`setdefault` is the key behaviour: any caller that already set `temperature` (e.g. trajectory summarizer's 0.3, mini_swe_runner's `_effective_temperature_for_model`) keeps its value. The global sampler only fills in keys that nobody explicitly set.

`_is_custom_local_provider(agent)` returns true only when the active provider is the `custom` one in `config.yaml` (`provider: custom` with a local base_url). Cloud providers ignore the sampler entirely.

### 5.8 `gateway/platforms/telegram.py` changes

- Register `CommandHandler("sampler", _handle_sampler_telegram)` next to existing command handlers.
- `_handle_sampler_telegram` parses `update.message.text`, calls `sampler_state.dispatch(...)`, replies via `update.message.reply_text(...)`. Same shared logic as the TUI.
- Push `/sampler` into the bot's `setMyCommands` list so it appears in Telegram's `/` autocomplete menu.
- All exceptions caught locally — error replies go to the user, never escape to the polling loop.

### 5.9 Persistence schema (in `~/.hermes/config.yaml`)

```yaml
agent:
  sampler:
    current:                       # absent when /sampler reset has been run
      temperature: 0.6
      top_p: 0.95
      top_k: 20
      min_p: 0.0
    presets:
      thinking-general: {temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0, presence_penalty: 0.0, repeat_penalty: 1.0}
      thinking-coding:  {temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0.0, presence_penalty: 0.0, repeat_penalty: 1.0}
      instruct:         {temperature: 0.7, top_p: 0.80, top_k: 20, min_p: 0.0, presence_penalty: 1.5, repeat_penalty: 1.0}
```

## 6. UX

Identical syntax in TUI and Telegram.

### 6.1 Commands

```
/sampler                                  Show current values, saved presets, and active model binding
/sampler help                             Show all supported params with valid ranges

/sampler <param> <value>                  Set one dial            (e.g. /sampler temp 0.6)
/sampler set <param> <value> [...]        Set multiple atomically

/sampler load <preset>                    Apply a saved preset atomically
/sampler save <preset>                    Save current values under that name
/sampler delete <preset>                  Remove a named preset
/sampler presets                          List saved presets with values

/sampler bind <preset> [model-alias]      Bind preset to a model alias (default: currently active model)
                                          /model <alias> will auto-load that preset on switch
/sampler unbind [model-alias]             Remove the binding (default: currently active model)
/sampler bindings                         List all model→preset bindings

/sampler reset                            Clear current values → llama-server defaults
                                          (presets and bindings are NOT touched)

/sampler export <preset> [path]           Write preset YAML to a file (default: <preset>.sampler.yaml in cwd)
/sampler import <path>                    Load a preset YAML file into the saved presets map
```

Reserved preset names (cannot be used as preset names): `reset`, `help`, `set`, `load`, `save`, `delete`, `presets`, `bind`, `unbind`, `bindings`, `export`, `import`.

### 6.1a Sharing presets between Hermes installs

Two routes, both lightweight:

1. **Copy the YAML block** — copy the `agent.sampler.presets` section out of one install's `~/.hermes/config.yaml` and paste it into another's.
2. **Use `/sampler export` and `/sampler import`** — `/sampler export thinking-coding ~/Documents/thinking-coding.sampler.yaml` produces a self-contained file; `/sampler import ~/Documents/thinking-coding.sampler.yaml` adds it to the saved presets on any other Hermes install.

Exported files are plain YAML with one top-level `preset:` block. No machine-specific fields. They survive `git clone` cleanly if the user wants to version their preset library.

### 6.2 Display when current provider is local

```
> /sampler
  Sampler (active on: qwen3.6-27b via local llama.cpp):
    temperature      0.6
    top_p            0.95
    top_k            20
    min_p            0.0
    (others use llama-server defaults)

  Bound preset for qwen3.6-27b: thinking-coding (auto-applies on /model)
  Saved presets: thinking-general, thinking-coding, instruct, balanced, deterministic
  Usage: /sampler <param> <value>  |  /sampler load <preset>  |  /sampler bind <preset>  |  /sampler help
```

### 6.3 Display when active provider is NOT local

```
> /sampler
  Sampler (DORMANT — active provider 'anthropic' ignores it):
    temperature      0.6
    top_p            0.95
    ...

  Sampler will reactivate when you /model back to a local model.
```

This avoids the silent-failure mode where the user thinks the sampler is doing something on a cloud model when it isn't.

## 7. Error handling

| Scenario | Behaviour |
|---|---|
| Out-of-range value | Reject the entire command (atomic). Print: `(._.) temperature must be in 0.0–5.0, got 12.0`. |
| Unknown param name | Reject with the list of known params (or suggest closest alias). |
| `/sampler set a 1 b BAD` | Reject the whole call. State unchanged. |
| `/sampler load <unknown-preset>` | Reject with the list of known presets. |
| `/sampler save <reserved-name>` | Reject: `'<name>' is reserved.` |
| Corrupt `current` in config at startup | Log warning. Start with no sampler override. Presets still load independently. |
| Corrupt preset entry | Log warning naming the preset. Other presets still load. |
| Concurrent edit from TUI + Telegram | Serialised by `sampler_state` module-level lock. Last writer wins on disk. |
| Exception inside Telegram handler | Caught locally; replies "Internal error: <short msg>". Logged with traceback. Polling loop continues. |
| Active provider switched to cloud mid-session | Sampler stays in config but goes dormant. `/sampler` display reflects this. |

## 8. Testing

| File (new) | Coverage |
|---|---|
| `tests/agent/test_sampler_state.py` | Round-trip save/load; range validation; alias resolution; `to_api_kwargs` split; atomic `validate_all`; starter-preset seeding; reserved-name denylist; export/import round-trip; bind/unbind operations; dangling-binding warning. |
| `tests/cli/test_sampler_command.py` | `/sampler` shows current + bindings; `/sampler temp 0.6` mutates state and clears `self.agent`; `/sampler load coding` applies preset; `/sampler bind coding qwen3.6-27b` then `/model qwen3.6-27b` auto-applies; `/sampler reset` clears `current` but keeps presets and bindings; dormant-provider warning shows. |
| `tests/gateway/test_telegram_sampler.py` | Telegram `/sampler` returns text reply; bad input replies without crashing; shared dispatch with TUI; `/sampler bind` via Telegram persists and affects subsequent `/model` in TUI. |
| `tests/agent/test_sampler_provider_scope.py` | Mock `custom` provider: api_kwargs include sampler; `top_k`/`min_p` land in `extra_body`. Mock `anthropic` provider: api_kwargs exclude sampler. Per-request `temperature=0.3` wins over global `temperature=0.6`. |
| `tests/agent/test_sampler_portability.py` | Fresh install (empty config) seeds starter presets; exported preset YAML loaded on a second fresh install produces byte-identical `SamplerConfig`; `agent.sampler` config block from one install pastes cleanly into another. |

## 9. Security & access control

- The Telegram `/sampler` handler inherits the existing `TELEGRAM_ALLOWED_USERS` access gate. Anyone outside that allowlist can't invoke it because they can't message the bot in the first place.
- **Future-you note:** if the user widens `TELEGRAM_ALLOWED_USERS` (e.g. sharing the bot), every allowed user gains sampler control. There is no per-user sampler scoping in this design. If that becomes a concern, the next step would be either a per-user sampler scope or a separate `TELEGRAM_SAMPLER_ALLOWED_USERS` gate.

## 10. Migration / rollout

- No migration needed. `agent.sampler` block is absent on existing installs; `load_current()` returns an empty `SamplerConfig`, `load_presets()` seeds DavidAU's defaults on first call.
- Backwards compatible. Existing `reasoning_config`, `extra_body`, `model` config paths untouched.
- Feature can be removed cleanly by deleting the new module, the `/sampler` command, and the small block in `chat_completion_helpers.py`. No data migration on removal — old `agent.sampler` config block becomes inert.

## 10a. Portability checklist (other Hermes installs)

A user installing this on a fresh Hermes machine gets the feature for free:

- The new `agent/sampler_state.py` and the small edits to `cli.py`, `agent_init.py`, `chat_completion_helpers.py`, `gateway/platforms/telegram.py` are all part of the codebase.
- No machine-specific paths anywhere — everything keys off `~/.hermes/config.yaml`.
- Starter presets seed automatically on first run.
- No external dependencies added (uses PyYAML already in the project).

To migrate an existing user's preset library to a new machine: either copy the `agent.sampler` block in `config.yaml`, or use `/sampler export` + `/sampler import` (see §6.1a).

The feature does not require the local llama.cpp provider to be configured at install time — `sampler_state.py` loads cleanly even with no local provider. Sampler dispatch simply stays dormant until a local provider becomes active.

## 11. Open questions

None blocking. Possible future extensions, all explicitly out of scope here:

- Per-profile defaults (local-model / jarvis / etc.).
- Allowing the agent to self-modify sampler via a tool call.
- A `/sampler diff <preset>` command to compare current to a named preset.
- A drop-in `~/.hermes/sampler_presets/*.yaml` directory for users with large preset libraries.
- Wildcard model bindings (e.g. `qwen3.6-*: thinking-coding`).

## 12. Acceptance criteria

A reasonable implementation of this design satisfies:

1. `/sampler temp 0.6` in the TUI changes the temperature used by the next agent message, with no llama-server restart.
2. Same command via Telegram has the same effect.
3. Values persist across Hermes restarts.
4. `/sampler reset` returns to llama-server defaults; presets and bindings preserved.
5. `/sampler load thinking-coding` applies all the preset's values atomically.
6. `/sampler save my-preset` stores current values under that name.
7. `/sampler bind thinking-coding qwen3.6-27b` followed by `/model qwen3.6-27b` from any other state auto-applies the `thinking-coding` preset.
8. `/sampler export thinking-coding /tmp/x.yaml` produces a self-contained YAML; `/sampler import /tmp/x.yaml` on a different Hermes install recreates the preset identically.
9. Out-of-range or unknown-param input rejects the entire command and leaves state unchanged.
10. Switching to a cloud model via `/model` does not break Hermes; the sampler simply becomes dormant.
11. `tests/` files listed in §8 exist and pass.
