# hermes-shunt

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin that cuts token spend by routing **large-file reads to a cheap model**. It's a Hermes port of the `shunt` plugin from [spotify/portal-ai-plugins](https://github.com/spotify/portal-ai-plugins) (built for Claude Code).

Your expensive main model shouldn't spend 30k tokens running `cat` on a 2,000-line file to find one function. With shunt, it asks a question instead, a cheap model reads the file and answers, and only that answer enters the main context.

## How it works

1. **Gate (`pre_tool_call` hook).** Raw reads of files over `min_lines` (default 350) are blocked, and the block message tells the model to use `bulk_read`. The gate covers:
   - `read_file` on the whole file
   - `terminal`: `cat`, `less`, `sed`, `awk`, `python -c "open(...)"`, `< file` redirects, `grep -C 50`, and more
   - `execute_code` scripts that `open()` a large file by literal path
   - `search_files` context, which is clamped
2. **`bulk_read` tool.** `bulk_read(question, paths)` sends the line-numbered files plus the question to a cheap model, which returns terse `file:line` bullets.
3. **Earned access.** Once `bulk_read` has covered a file, ranged reads (`offset`+`limit` ≤ `max_range`, or a small `sed -n A,Bp` / `head` / `tail`) are allowed, so the agent can still get exact text for edits. Oversized `limit`s are clamped, not refused.

Small files, targeted peeks (`head -20`), `wc -l`, and narrow searches are never touched.

> This is a reasonable barrier, not a sandbox. `terminal` and `execute_code` can run arbitrary code, so a determined model can get around it. It's meant to make the cheap path the easy path.

## Install

```bash
hermes plugins install CastIronPlatypus/hermes-shunt
hermes plugins enable shunt
```

Then choose the cheap model that reads the files. There are two ways:

**A. Plugin settings (Desktop: Capabilities → Plugins → Shunt → Reader provider / Reader model).** Hermes makes a plugin opt in before it can pick its own model, so allow that once:

```bash
hermes config set plugins.entries.shunt.llm.allow_model_override true
hermes config set plugins.entries.shunt.llm.allow_provider_override true
hermes config set plugins.entries.shunt.settings.provider anthropic
hermes config set plugins.entries.shunt.settings.model claude-haiku-4-5
```

**B. The auxiliary-model picker.** Shunt registers an auxiliary task called **Shunt bulk reader**, so it shows up wherever you pick auxiliary models:

```bash
hermes config set auxiliary.shunt.provider anthropic
hermes config set auxiliary.shunt.model claude-haiku-4-5
```

The plugin settings win when they're set and allowed. If they're set but not allowed, `bulk_read` says so in its output and falls back to B. If neither is set, `bulk_read` uses Hermes's auxiliary auto-routing.

Hooks go live in a running gateway right away. The `bulk_read` tool appears in **new** sessions.

## Settings

All settings live under `plugins.entries.shunt.settings` and can be edited in the Desktop Plugins hub (**Capabilities → Plugins → Shunt**) or with `hermes plugins config shunt`.

| Setting | Default | What it does |
|---|---|---|
| `mode` | `enforce` | `enforce` blocks large raw reads. `warn` lets them through but appends a nudge. `off` disables gating (`bulk_read` still works). |
| `min_lines` | `350` | Files with more lines than this count as large. |
| `max_range` | `200` | Largest ranged read allowed on a large file. Bigger `read_file` limits are clamped to this. |
| `require_bulk_read_first` | `true` | Blocks ranged reads of a large file until `bulk_read` has covered it. |
| `gate_read_file` / `gate_terminal` / `gate_execute_code` / `gate_search` | `true` | Turns each gate on or off. |
| `max_search_context` | `5` | Clamp for `search_files` context and the `grep -A/-B/-C` limit. |
| `exempt_paths` | `[]` | Globs that are never gated, e.g. `["*.md", "**/CHANGELOG*"]`. |
| `provider` / `model` | blank | Cheap reader model. Needs `plugins.entries.shunt.llm.allow_provider_override` / `allow_model_override: true`. Blank = the **Shunt bulk reader** auxiliary model. |
| `max_tokens` | `4000` | Answer length cap. |
| `temperature` | `0.2` | Sampling temperature for the cheap model. |
| `timeout` | `180` | Seconds before a `bulk_read` call gives up. |
| `max_bulk_chars` | `600000` | Input cap for one `bulk_read` call. Larger requests are refused with a hint to split. |
| `line_numbers` | `true` | Numbers each line so the cheap model can cite `file:line`. |
| `analyst_instructions` | blank | Overrides the built-in terse code-analyst instructions for the cheap model. |

Environment overrides: `SHUNT_MIN_LINES`, `SHUNT_MAX_RANGE`.

Kill switches: `SHUNT_DISABLE=1`, or create the file `$HERMES_HOME/shunt.off`.

## In-session command

```
/shunt            # status + stats (blocks, bulk_reads, ~tokens kept out of context)
/shunt on|warn|off
/shunt reset      # forget which files bulk_read has unlocked
```

## Tests

```bash
python -m pytest tests/ -q
```

## License

MIT. Inspired by Spotify's `shunt` (portal-ai-plugins). No code copied.