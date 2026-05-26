---
tags: [hermes, llama-cpp, sampling, llm, jarvis]
created: 2026-05-26
type: feature-doc
related: [[Hermes]], [[llama.cpp]], [[Local LLMs]]
---

# Hermes - Runtime Sampler Control

A new built-in Hermes feature that lets me change how my local LLM "thinks" — its creativity, focus, randomness — from inside the TUI or via Telegram, instantly, without restarting anything.

> [!summary] One-liner
> Type `/sampler temp 0.6` (or send it to my bot) and the very next message uses the new value. No model reload, no llama-server restart, nothing else to babysit.

---

## What is a "sampler", in plain English

When an LLM generates text, after each word it picks the next one from a probability distribution over its whole vocabulary. The sampler is the set of dials that decides **how** to pick:

- **temperature** — flatness of that distribution. Low = always pick the highest-probability word (boring, deterministic). High = treat low-probability words as more likely (creative, sometimes nonsense).
- **top_p** — keep only the most-likely words whose probabilities add up to this fraction. 0.95 = keep the top 95% of probability mass, ignore the tail.
- **top_k** — keep only the K most-likely words. 20 = consider 20 candidates, ignore the rest.
- **min_p** — drop any word less likely than this fraction of the most likely word. Cheap quality floor.
- **repeat_penalty / presence_penalty / frequency_penalty** — punish the model for repeating itself.
- **mirostat, xtc, dry, seed** — niche dials for advanced sampling strategies and reproducibility.

Different models recommend different combinations for different tasks. Coding wants low temperature (precise). Creative writing wants high temperature (varied). DavidAU publishes specific recommended combos with his Qwen3.6 finetunes.

Before this feature: changing any of these meant editing the llama-server command line and restarting it (which reloads the whole model, takes ~30s, evicts the KV cache). Or hacking client code.

After this feature: one slash command, instant effect.

---

## How to use it

### Show what's set right now

```
/sampler
```

Output looks like:

```
Sampler (active on: qwen3.6-27b via local llama.cpp):
  temperature      0.6
  top_p            0.95
  top_k            20
  min_p            0.0
  (others use llama-server defaults)

Bound preset for qwen3.6-27b: thinking-coding (auto-applies on /model)
Saved presets: thinking-general, thinking-coding, instruct, balanced, deterministic
```

### Change one dial

```
/sampler temp 0.6
/sampler top_p 0.9
/sampler min_p 0.05
```

You can use aliases (`temp`, `topp`, `topk`, `minp`, `rp`, `pp`, `fp`, `tau`, `eta`). The full param name is also fine.

### Change several at once (atomic — all or nothing)

```
/sampler set temp 0.6 top_p 0.95 top_k 20 min_p 0.0
```

If any value is bad, the whole command is rejected and state stays unchanged.

### Reset to llama-server defaults

```
/sampler reset
```

Wipes the current values. Presets and bindings are **not** touched.

### Get help / see ranges

```
/sampler help
```

Prints every supported param with its valid range.

---

## Presets — named bundles of values

When you find a combination that works well for a task or model, save it:

```
/sampler save my-creative-writing
```

Loads it again later:

```
/sampler load my-creative-writing
```

Or use one of the **starter presets** that ship pre-loaded:

| Preset | What it's for | Temp | top_p | top_k | min_p |
|---|---|---|---|---|---|
| `thinking-general` | Default thinking-mode tasks | 1.0 | 0.95 | 20 | 0.0 |
| `thinking-coding` | Precise code tasks (DavidAU's recommendation) | 0.6 | 0.95 | 20 | 0.0 |
| `instruct` | Non-thinking / instruct-style replies | 0.7 | 0.80 | 20 | 0.0 |
| `balanced` | llama.cpp's documented defaults | 0.8 | 0.95 | 40 | 0.05 |
| `deterministic` | Reproducible output (seed-locked) | 0.0 | — | — | — |

Delete one you don't want with `/sampler delete <name>`. List all with `/sampler presets`.

---

## Per-model bindings — different models, different defaults

Each LLM has different recommended sampler values. DavidAU's Qwen3.6 wants temp 0.6 for coding. A future Gemma load might want 0.7. Manually flipping presets every time you swap models is annoying.

**Bindings solve this.** You teach Hermes "when I load this model, auto-apply this preset":

```
/sampler bind thinking-coding qwen3.6-27b
/sampler bind instruct        gemma-4-26B-A4B-it
/sampler bind balanced        nemotron-cascade
```

Now whenever you `/model qwen3.6-27b`, Hermes automatically applies `thinking-coding`. No manual step.

Inspect with `/sampler bindings`. Remove with `/sampler unbind [model-alias]`.

You can always override after a `/model` switch — set `temp 1.0` for a quick creative tangent. The override sticks until the next `/model` change.

> [!tip] Workflow I expect to use
> 1. Load a new model via `/model`.
> 2. Read the model's recommended sampler settings (from its HuggingFace card or whatever).
> 3. `/sampler set ...` with those values.
> 4. `/sampler save <model-alias>` (e.g. `/sampler save qwopus3.5`).
> 5. `/sampler bind <model-alias>` to make it stick on future loads.
> 6. Never think about it again.

---

## Telegram — same commands, same syntax

The exact same commands work as bot commands in my Hermes Telegram chat. `/sampler temp 0.6` typed there has the same effect as in the TUI. Inheriting the existing `TELEGRAM_ALLOWED_USERS` access list — only people already allowed to message the bot can change sampler.

The command is registered with Telegram's command menu, so it autocompletes in the `/` popup alongside `/new`, `/reset`, `/help`.

> [!warning] One thing to remember
> If I ever widen `TELEGRAM_ALLOWED_USERS` to share the bot, every allowed user gets sampler control. There's no per-user sampler scope. For now (just me) this is fine.

---

## Portability — what about other Hermes installs?

The whole feature is built into the Hermes codebase, so cloning a fresh Hermes install gets it automatically. Starter presets seed on first run.

**To carry over my personalized presets and bindings to another machine**, two routes:

1. **Copy the YAML block.** In `~/.hermes/config.yaml`, the relevant section is `agent.sampler`. Copy that whole block, paste it into the same file on the other machine, reload Hermes.

2. **Export individual presets.**
   ```
   /sampler export qwopus3.5 ~/Documents/qwopus3.5.sampler.yaml
   ```
   On the other machine:
   ```
   /sampler import ~/Documents/qwopus3.5.sampler.yaml
   ```
   The export file is plain YAML with no machine-specific fields. Safe to commit to a dotfiles git repo.

Bindings (`model_defaults`) are part of the same `agent.sampler` block — they transfer with the YAML block but **not** with individual preset exports (because a binding only makes sense in the context of the receiving install's model aliases).

---

## What lives where (technical breadcrumbs)

- **Persisted state:** `~/.hermes/config.yaml` → `agent.sampler.{current, presets, model_defaults}`
- **Source module:** `~/.hermes/hermes-agent/agent/sampler_state.py`
- **TUI handler:** `_handle_sampler_command` in `~/.hermes/hermes-agent/cli.py`
- **Telegram handler:** `CommandHandler("sampler", ...)` in `~/.hermes/hermes-agent/gateway/platforms/telegram.py`
- **Request injection:** `~/.hermes/hermes-agent/agent/chat_completion_helpers.py` merges sampler values into the chat-completions request when the active provider is the local `custom` one
- **Technical spec:** `~/.hermes/hermes-agent/docs/plans/2026-05-26-runtime-sampler-control.md`

---

## Why this design, in one paragraph

Hermes already had a `/reasoning <level>` command that does almost exactly the same thing for reasoning effort: store a mutable config on the CLI class, persist to `config.yaml`, force the agent to rebuild on the next message. Sampler control mirrors that pattern exactly — same shape, same code paths, same persistence helpers. The only new infrastructure is one ~150-line module (`sampler_state.py`) that holds the data model and the dispatcher both surfaces share. Light touch on purpose: easy to remove if it ever stops earning its keep, easy to extend if I want per-profile defaults or wildcard bindings later.

---

## Things explicitly NOT included (and why)

- **Per-Hermes-profile defaults** (local-model/jarvis/roger sampling profiles). Profiles aren't a meaningful sampler axis for me — the model alias is. Skipped as YAGNI; trivial to add later if I change my mind.
- **A web/dashboard UI for sampler tuning.** CLI + Telegram is enough. A dashboard would be polish work, not capability.
- **Letting the agent itself flip sampler mid-task** (via tool call). Interesting but risky — agent could downstream-affect its own behavior in opaque ways. Out of scope.
- **Wildcard model bindings** (e.g. `qwen3.6-*: thinking-coding`). Possible future addition; skipped for v1.

---

## See also

- [[Hermes - Reasoning Effort Control]] (if I make that doc) — the sibling command this feature mirrors.
- DavidAU's model card recommendations are the source for the starter coding/thinking presets.
- llama.cpp's sampler documentation: <https://github.com/ggml-org/llama.cpp/tree/master/tools/server> for the full param reference.
