# Runtime Sampler Control for Hermes Agent

A drop-in feature for the [Nous Research Hermes Agent](https://github.com/NousResearch/hermes-agent) that adds a `/sampler` slash command to the TUI and a `/sampler` bot command on Telegram. Lets you change llama.cpp sampler parameters (temperature, top_p, top_k, min_p, mirostat, …) at runtime — no llama-server restart.

## What you get

- `/sampler temp 0.6` — set one dial; takes effect on the next agent message.
- `/sampler set temp 0.6 top_p 0.95 top_k 20` — set several atomically.
- `/sampler save my-creative` / `/sampler load my-creative` — named presets.
- `/sampler bind thinking-coding qwen3.6-27b` — auto-apply a preset when `/model` switches to that alias.
- `/sampler export <preset> [path]` / `/sampler import <path>` — share presets between Hermes installs.
- `/sampler reset` — clear current values; presets and bindings preserved.
- Five starter presets seeded on first run: `thinking-general`, `thinking-coding`, `instruct`, `balanced`, `deterministic`.

Same syntax in the TUI and via Telegram. Sampler applies only when the active provider is the local `custom` (llama.cpp) one — cloud providers ignore it. Per-request explicit kwargs (e.g. the trajectory summarizer's `temperature=0.3`) always win over the global sampler.

## Why

Before this: changing sampler params on a running llama-server meant restarting it (heavy — model reload + KV cache wipe) or hacking client code per call. Now: one slash command, instant effect.

## Repo layout

```
src/
  sampler_state.py              The whole module (data model, validation,
                                persistence, dispatcher). Drop this into
                                your fork at agent/sampler_state.py.

tests/
  test_sampler_state.py         Unit tests for the module (45 tests).
  test_sampler_build_agent.py   build_agent() integration (2 tests).
  test_sampler_provider_scope.py  Per-request precedence + provider scope (5).
  test_sampler_portability.py   Fresh-install seeding + export/import (2).
  test_sampler_command.py       TUI /sampler dispatch + /model auto-apply (3).
  test_telegram_sampler.py      Telegram /sampler CommandHandler (2).
                                ── 59 tests total, all green.

patches/
  0001 … 0017                   git format-patch series of all 17 commits,
                                applied in order onto a recent hermes-agent
                                main. Use `git am patches/*.patch` to apply.

docs/
  SPEC.md                       Full design doc (~370 lines).
  IMPLEMENTATION_PLAN.md        Step-by-step TDD plan (16 tasks).
  EXPLAINER.md                  Plain-English walkthrough of what it does
                                and how to use it.
```

## Installation

Apply the patch series to your hermes-agent checkout:

```bash
cd /path/to/your/hermes-agent
git checkout -b feat/runtime-sampler-control
git am /path/to/hermes-sampler-control/patches/*.patch
```

The patches were generated against [hermes-agent commit `7e165e843`](https://github.com/NousResearch/hermes-agent/commit/7e165e843) (the head of `main` on 2026-05-26). If they don't apply cleanly to a newer `main`, expect mostly trivial conflicts in:

- `cli.py` around the slash-command dispatcher and `__init__`
- `agent/agent_init.py` around the `build_agent`/`init_agent` signature
- `agent/chat_completion_helpers.py` at the two `chat.completions.create()` call sites
- `gateway/platforms/telegram.py` at the handler-registration cluster
- `hermes_cli/commands.py` at the command registry

`SPEC.md` and `IMPLEMENTATION_PLAN.md` document exactly which symbols and call sites to look for.

After applying, run the test suite:

```bash
pytest tests/agent/test_sampler_state.py \
       tests/agent/test_sampler_build_agent.py \
       tests/agent/test_sampler_provider_scope.py \
       tests/agent/test_sampler_portability.py \
       tests/cli/test_sampler_command.py \
       tests/gateway/test_telegram_sampler.py
```

Expect 59 PASS.

## Supported parameters

| Param | Range | Notes |
|---|---|---|
| `temperature` | 0.0 – 5.0 | 0 = greedy; alias `temp` |
| `top_p` | 0.0 – 1.0 | alias `topp` |
| `top_k` | 0 – 1000 | 0 = disabled; alias `topk` |
| `min_p` | 0.0 – 1.0 | alias `minp` |
| `repeat_penalty` | 0.0 – 5.0 | 1.0 = off; alias `repeat`, `rp` |
| `presence_penalty` | -2.0 – 2.0 | alias `presence`, `pp` |
| `frequency_penalty` | -2.0 – 2.0 | alias `frequency`, `fp` |
| `mirostat` | 0, 1, or 2 | |
| `mirostat_tau` | 0.0 – 10.0 | alias `tau` |
| `mirostat_eta` | 0.0 – 1.0 | alias `eta` |
| `xtc_probability` | 0.0 – 1.0 | |
| `xtc_threshold` | 0.0 – 1.0 | |
| `dry_multiplier` | 0.0 – 5.0 | |
| `dry_base` | 1.0 – 4.0 | |
| `dry_allowed_length` | 1 – 20 | |
| `seed` | any int | -1 = random |

Out-of-range or unknown-param input rejects the entire command atomically — no half-applied state.

## Architecture

Single module (`agent/sampler_state.py`, ~675 LOC) owns the data model, validation, persistence (atop Hermes's existing `save_config_value`), and a shared command dispatcher. Both the TUI handler in `cli.py` and the Telegram `CommandHandler` in `gateway/platforms/telegram.py` call into `sampler_state.dispatch(args, active_model=…, local_provider_active=…)` — single code path, two surfaces.

The actual injection into requests happens in `agent/chat_completion_helpers.py`'s `_maybe_merge_sampler(agent, api_kwargs)`, called immediately before both `chat.completions.create()` call sites (streaming and non-streaming). Provider-scoped: only fires when `agent.provider == "custom"` and `is_local_endpoint(base_url)`. Merge uses `setdefault` so per-request explicit kwargs win.

See `docs/SPEC.md` §4 for the full architectural rationale.

## Status

Built 2026-05-26 against hermes-agent `main` at commit `7e165e843`. Implemented via TDD in 16 tasks (~17 commits). Final cross-cutting review: **APPROVED_FOR_MERGE**. No regressions in the wider Hermes test suite caused by this work.

## License

MIT — see `LICENSE`. You're free to fork, modify, ship, redistribute. No warranty.

## Credits

Designed and built by [Clint Moody](https://github.com/ClintMoody) with [Claude (Anthropic)](https://claude.com/claude-code) as technical guardian — a symbiotic working session: brainstorming → spec → implementation plan → 16-task TDD execution via subagent-driven development → final review → public release. All design decisions documented in `docs/SPEC.md`.

Built on top of the [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research. The patches in this repo modify Hermes source files; you'll need a hermes-agent checkout to apply them.
