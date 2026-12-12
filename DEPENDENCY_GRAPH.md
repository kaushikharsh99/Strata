# Dependency Graph for Qwen4 Tool-Calling & Reasoning-Loop Integration

Base branch: `fix/qwen4-compact-vision` (`d1144c64`, stacked on `origin/main` `7db50583b`).
Because `kaushikharsh99` has `READ`-only access to `Niko1221/Strata`, upstream PRs cannot be merged directly; this graph establishes the integration sequence on our fork branch (`kaushikharsh99/Strata`).

## Dependency & Conflict Graph

```text
==========================================================================
LANE 1: THINKING-END & CLOSING-TAG PARSING (frontend.py)
==========================================================================
origin/main (already includes EMPTY-0229 a16119dac fence rule)
  └──► [#8249] _quoted_think_end (quote pairs, double-quote parity, inline backticks, fences)
         ├── + Keoian trailing-space inline-code refinement (not prev.isspace() or after[:1] != before)
         └── + [#9256] regression tests (test_closing_backtick_after_punctuation)
               [NOTE: #8371 is closed/superseded by #9256; #9256 subsumed by #8249+Keoian]
  └──► [#9051] _CLOSING_HOLD + _closing_tag_stub in content/finish() (independent hunk)

==========================================================================
LANE 2: REASONING -> TOOL CALL PARSING & RECOVERY (frontend.py)
==========================================================================
[#8249+Keoian] (clean _quoted_think_end in reasoning)
  └──► [#8073] inline tool calls in reasoning (saw_written_end, closer_due, _opener_ok, recover=True corpus)
         └──► Dec 10 residual fix (PPicku / persano): sentence-ending punctuation before <tool_call>
              + use not self._in_code() in _opener_ok() so open backticks stay text
               └──► [#7577] Claude <invoke> dialect inside reasoning (reconcile self.rbare -> self.rkind)
[#8268] duplicate <tool_call> openers in content state (independent of reasoning lane, modifies _feed/finish)
[#8787] Jinja < 3.1 `items` filter fallback (independent top-of-file hunk in frontend.py)

==========================================================================
LANE 3: TOOL MARKUP HOLD & PROTOCOL SERIALIZATION (server.py, core.py, anthropic_api.py)
==========================================================================
[#9089] Arm ToolMarkupHold for self.family in (None, "qwen4") (#8112)
  └──► [#8679] Drop empty <tool_call></tool_call> held beside real call in ToolMarkupHold.release()
         (Requires #9089 for Qwen4 requests to enter ToolMarkupHold at all)
[#8691] Non-empty THINKING_SIGNATURE = "strata" on /v1/messages (#8535, independent)
[#9091] Log & count missing required args (independent, touches end of _finish_call + server totals)

==========================================================================
LANE 4: QWEN4 REASONING-LOOP RECOVERY & KV CACHE REUSE (qwen4_dialect.py, base.py, server.py)
==========================================================================
[#8562] qwen4_dialect.REASONING_WRAP_UP + Service.wrap_up_text()
  │     (Ensures wrapped thinking matches Qwen4 chat_template.jinja so next turn keeps KV prefix cache)
  ├──► [#8215] QWEN4_EFFORT_SWAPS in focused_recovery_prompt() (#8669)
  │      └──► [#9103] Opt-in reasoning_loop_recovery = "wrap" mode (adds loop_wrap, parse_reasoning_loop_recovery,
  │             │      parser.clean check, status/trace accounting, calls self.wrap_up_text(parser) from #8562)
  │             └──► [#9411] "recover" mode fallback: when focused_recovery_prompt is None or emb,
  │                    route through #9103's wrap/loop_wrap path instead of looping to cap (#8669)
  └──► [#3229] SKIPPED (closed/stale Flash-Next branch; superseded for Qwen4)
```

## Critical Cross-PR Interactions Found

1. **`#8249` vs `#9256` (`#8084`)**:
   - Both modify `OutputParser._quoted_think_end`. Merging `#9256` directly onto `#8249` would conflict and duplicate logic.
   - Raw `#8249` breaks `Replace with \`x = 1 \`</think>answer` (from `#9256`), whereas `#9256` fails on `KEY = "x"</think>"x"`, `HEADER = "x:"</think>\`x:\``, and untracked multiline fence+tag chunks.
   - Composing `#8249` + `Keoian`'s `not prev.isspace() or after[:1] != before` + `_snap()`/`_track()`/`_restore()` + `#9256`'s 6 regression inputs resolves all cases with zero duplication.
2. **`#8073` + Dec 10 residual + `#7577`**:
   - `#8073` (commit `83b3b205`) expects `self.rbare` (`bool`), while `#7577` refactors `self.rbare` into `self.rkind` (`"" | "call" | "bare" | "invoke" | "fc"`).
   - Integrating `#8073` first, adding sentence-ending punctuation (`".", "!", "?", "。", "！", "？"`) + `not self._in_code()` in `_opener_ok()`, and then porting `#7577` using `self.rkind == "bare"` preserves `#8073`'s `closer_due`/`saw_written_end` chain logic cleanly alongside `<invoke>` support.
3. **`#9089` -> `#8679`**:
   - Stock `server.py` gates `ToolMarkupHold` on `self.family is None`, excluding Qwen4 (`self.family == "qwen4"`). `#8679` improves `ToolMarkupHold.release()` (`server_parts/core.py`), so for Qwen4 `#8679` only takes effect once `#9089` lands.
4. **`#8562` -> `#8215` -> `#9103` -> `#9411`**:
   - `#9103` adds `"wrap"` via `wrap = loop_wrap = True` and uses `REASONING_WRAP_UP`. Because `#8562` replaces the generic `wrap_up_text` call with `qwen4_dialect.REASONING_WRAP_UP` (which ends directly at `</think>` with no trailing newlines), applying `#8562` first makes both `#9103` (`"wrap"`) and `#9411` (`"recover"` wrap fallback) preserve Qwen4's KV prefix cache on the next agent turn!
   - Standalone `#9411` incremented `recovery_count += 1` *before* checking `max_new - n - len(extra) < 1`, omitted `st["reasoning_recoveries"]` / `trace`, and did not set `budget = None`. Routing `#9411`'s fallback through `#9103`'s `loop_wrap` path fixes all three automatically.
   - In `test_reasoning_loop_recovery.py`, `#8215`'s `test_a_loop_with_nothing_to_lower_is_said_once` expected silent continuation under `"recover"` (`reasoning_recoveries == 0`), which `#9411` intentionally changes to wrapping up (`reasoning_recoveries == 1`, log `"no effort sentence to swap: wrapping up"`). Both the Qwen4 effort swap (`#8215`), explicit `"wrap"` (`#9103`), and missing-sentence wrap fallback (`#9411`) are tested together cleanly.
