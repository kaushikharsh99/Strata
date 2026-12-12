# Integration & Merge Plan

Target branch: `fix/qwen4-reliable-agents` branched from `fix/qwen4-compact-vision` (`d1144c64`, on `origin/main` `7db50583b`), pushed to `fork` (`kaushikharsh99/Strata`, both `fix/qwen4-reliable-agents` and updated `main` so the fork shows all Vision + Tool-Calling + Reasoning-Loop fixes at the top).

## Step-by-Step Integration Order

1. **Step 1 — Thinking-end parsing (`#8084`: `#8249` + Keoian + `#9256` tests)**
   - Files: `terminal/serve/frontend.py`, `terminal/serve/test_parser_think_end_quotes.py`.
   - Adapt `_quoted_think_end()` using `_snap()` / `_track(self.buf[:i])` / `_restore()`, keep EMPTY-0229 fence guard, apply `#8249` quote-pair/fence/code-closed rules + `Keoian` trailing-space exception, and include `#9256`'s `test_closing_backtick_after_punctuation` + `Keoian`'s tests.
2. **Step 2 — Trailing closing-tag stubs & duplicate `<tool_call>` openers & Jinja filter (`#9051`, `#8268`, `#8787`)**
   - Files: `terminal/serve/frontend.py`, `terminal/serve/test_closing_tag_stub.py`, `terminal/serve/test_tool_call_envelope.py`, `terminal/serve/test_frontend.py`.
   - Clean, non-overlapping hunks in `frontend.py` (`ChatTemplate`, `state == "content"`, `finish()`).
3. **Step 3 — Inline / in-reasoning tool calls + Dec 10 residual + `<invoke>` dialect + missing required logging (`#8073`, `#7577`, `#9091`)**
   - Files: `terminal/serve/frontend.py`, `terminal/serve/server.py`, `terminal/serve/test_parser_bare_reasoning_call.py`, `terminal/serve/test_reasoning_rescue.py`, `terminal/serve/test_reasoning_invoke_dialect.py`.
   - Apply `#8073`; refine `_opener_ok()` with `not self._in_code()` + sentence-ending punctuation `(".", "!", "?", "。", "！", "？")` (`PPicku`/`persano`/`Marci995` Dec 8–10 residual); port `#7577` using `rkind`; add `#9091` required-args logging.
   - Verify all parser unit suites immediately (`test_parser*.py`, `test_reasoning_rescue.py`, `test_tool_*.py`, `test_frontend.py`).
4. **Step 4 — Serve `ToolMarkupHold` + Anthropic thinking signature (`#9089`, `#8679`, `#8691`)**
   - Files: `terminal/serve/server.py`, `terminal/serve/server_parts/core.py`, `terminal/serve/server_parts/anthropic_api.py`, `terminal/serve/test_tool_markup_retry.py`, `terminal/serve/test_anthropic_thinking_signature.py`, `terminal/serve/test_inkling_reasoning_fields.py`.
5. **Step 5 — Qwen4 KV-preserving wrap-up & reasoning-loop recovery (`#8562` -> `#8215` -> `#9103` -> `#9411`)**
   - Files: `docs/DETAILS.md`, `terminal/serve/qwen4_dialect.py`, `terminal/serve/server_parts/base.py`, `terminal/serve/server.py`, `terminal/serve/test_qwen4_wrap_up.py`, `terminal/serve/test_reasoning_loop_recovery.py`.
   - Apply `#8562` first so `Service.wrap_up_text()` uses `qwen4_dialect.REASONING_WRAP_UP`.
   - Apply `#8215` (`QWEN4_EFFORT_SWAPS` at system-message opening).
   - Apply `#9103` (`"wrap"` mode + `parse_reasoning_loop_recovery` + `loop_wrap` reuse of `wrap_up_text()`).
   - Layer `#9411` fallback (`if recover_prompt is None or emb:` -> `if parser.clean: wrap = loop_wrap = True; break`) onto `#9103`'s `loop_wrap` block, and update/unify `test_reasoning_loop_recovery.py`.
6. **Step 6 — Expanded Regression Test Suite**
   - Add dedicated tests covering all 16 required parser scenarios (at chunk sizes `1, 2, 3, 7`, random 1–9, and whole), reasoning-loop cases across `low`/`medium`/`high`/`xhigh`/Qwen4/missing/multimodal/wrap, and HTTP SSE streaming tests for both `/v1/chat/completions` and `/v1/messages` (including tool-call continuation turns).
7. **Step 7 — Local Strata Terminal Installation & Live Server Configuration**
   - Sync updated `terminal/` files into `/home/harsh/.local/share/strata/terminal/0.1.78/` (Python/serve payload only; CUDA engine `0.1.77` stays untouched).
   - Back up `/home/harsh/.local/state/strata/launch/compact-128k-api.json`, configure `"reasoning_loop_recovery": "wrap"` on the user's running profile (so looping turns convert cleanly to answers/tool calls with 100% KV reuse instead of looping to cap), restart Strata cleanly, and verify running PIDs load updated code.
8. **Step 8 — End-to-End Verification (50–100 Tool-Call Trials on Live Qwen4-35B-A3B Compact)**
   - Run 8-step workspace tool workflow trials with thinking ON and thinking OFF over `/v1/chat/completions` (DeepSeek Harness protocol) and `/v1/messages` (Anthropic protocol), recording all reliability metrics (target >= 50–100 tool-call opportunities).
9. **Step 9 — Fork README Update & Push**
   - Add clear "Fork Highlights & Fixes" section directly below the official Strata banner SVG in `README.md`.
   - Push commits to `kaushikharsh99/Strata` and re-verify test results before final report.

## Upstream Maintainer Status Note

Because `kaushikharsh99` lacks write access to `Niko1221/Strata`, upstream merges remain with `Niko1221` / repository maintainers for:
- `#8249`, `#9256` (partially subsumed), `#8073` (+ Dec 10 follow-up), `#7577`, `#8268`, `#9051`, `#9089`, `#8679`, `#9091`, `#8691`, `#8787`, `#8562`, `#8215`, `#9103`, `#9411` (and earlier vision PRs `#8840`, `#9327`, `#8952`).
