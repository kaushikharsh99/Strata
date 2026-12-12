"""Comprehensive regression suite for Qwen4 tool-calling, thinking-end parsing,
reasoning-loop recovery, and OpenAI / Anthropic HTTP streaming API continuation.

    python -m unittest serve.test_qwen4_tool_regression -v
"""
from __future__ import annotations

import json
import random
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import frontend as FE  # noqa: E402
from serve import qwen4_dialect as Q4  # noqa: E402
from serve.frontend import ChatTemplate, OutputParser  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
from serve.test_server import CTX  # noqa: E402

DATA_QWEN4 = TERMINAL / "tests" / "data" / "qwen4"

TOOLS = [
    {"name": "read_file", "parameters": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}}},
    {"name": "write_file", "parameters": {"type": "object", "required": ["path", "content"],
                                          "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}},
]

CALL_READ = "<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>"
CALL_WRITE = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>"
BARE_READ = "<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n</function>"
THINK_END = "</" + "think>"

CHUNK_WIDTHS = (1, 2, 3, 7, 64, 100_000)


def _feed(text: str, width: int, seed: int = 11, thinking: bool = True, finish: str | None = "stop", recover: bool = True):
    p = OutputParser(thinking=thinking, tools=TOOLS, stream_tools=True, recover=recover, declared_only=True)
    evs = []
    if width < 0:
        rnd, i = random.Random(seed), 0
        while i < len(text):
            k = rnd.randint(1, 9)
            evs += p.feed(text[i:i + k])
            i += k
    else:
        for i in range(0, len(text), width):
            evs += p.feed(text[i:i + width])
    evs += p.finish(finish)
    return evs, p


class ParserRegressionMatrix(unittest.TestCase):
    """Covers all 16 streaming/boundary parser scenarios with fixed and randomized chunk sizes."""

    def assert_matrix(self, text: str, want_calls: list[tuple[str, dict]], want_content: str | None = None,
                      want_reasoning: str | None = None, thinking: bool = True, finish: str | None = "stop", recover: bool = True):
        for width in CHUNK_WIDTHS + (-1, -2):
            seed = 7 if width == -1 else 42
            with self.subTest(width=width, text=text[:48]):
                evs, _ = _feed(text, width, seed=seed, thinking=thinking, finish=finish, recover=recover)
                got_calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                got_content = "".join(e.text or "" for e in evs if e.kind == "content")
                got_reasoning = "".join(e.text or "" for e in evs if e.kind == "reasoning")
                self.assertEqual(got_calls, want_calls)
                if want_content is not None:
                    self.assertEqual(got_content, want_content)
                if want_reasoning is not None:
                    self.assertEqual(got_reasoning, want_reasoning)

    def test_01_to_06_calls_and_transitions(self):
        # 1. New line after thinking end
        self.assert_matrix("Plan.\n" + THINK_END + "\n\n" + CALL_READ, [("read_file", {"path": "a.txt"})], want_content="")
        # 2. Immediately after ordinary text on same line (content state + inline in reasoning with written </think>)
        self.assert_matrix("Let me check." + THINK_END + "Checking: " + CALL_READ, [("read_file", {"path": "a.txt"})], want_content="Checking: ")
        self.assert_matrix("Plan.\n" + THINK_END + "\nRunning now:" + CALL_READ, [("read_file", {"path": "a.txt"})], want_content="Running now:")
        # 3. Directly after sentence-ending punctuation inside reasoning (Dec 10 residual)
        for punct in (".", "!", "?", "。", "！", "？"):
            self.assert_matrix(f"Checking now{punct}" + CALL_READ, [("read_file", {"path": "a.txt"})], want_reasoning=f"Checking now{punct}")
        # 4. Immediately after </think>
        self.assert_matrix("Thinking" + THINK_END + CALL_READ, [("read_file", {"path": "a.txt"})], want_reasoning="Thinking", want_content="")
        # 5. Inside unfinished thinking block (wrapped, bare, and invoke dialect)
        self.assert_matrix("Thinking.\n" + CALL_READ, [("read_file", {"path": "a.txt"})], want_reasoning="Thinking.\n")
        self.assert_matrix("Thinking.\n" + BARE_READ, [("read_file", {"path": "a.txt"})], want_reasoning="Thinking.\n")
        # 6. Multiple sequential tool calls (content & reasoning)
        self.assert_matrix("Step 1." + THINK_END + CALL_READ + "\n" + CALL_WRITE,
                           [("read_file", {"path": "a.txt"}), ("write_file", {"path": "a.txt", "content": "hello"})])
        self.assert_matrix("Parallel." + CALL_READ + CALL_WRITE,
                           [("read_file", {"path": "a.txt"}), ("write_file", {"path": "a.txt", "content": "hello"})])

    def test_07_duplicate_openers_content_and_reasoning(self):
        dup = "<tool_call><tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>"
        self.assert_matrix(THINK_END + "\nIntro." + dup, [("read_file", {"path": "a.txt"})], want_content="Intro.")
        self.assert_matrix("Intro.\n" + dup, [("read_file", {"path": "a.txt"})], want_reasoning="Intro.\n")

    def test_08_to_10_quotes_backticks_and_fences_before_think_end(self):
        # 8. Closing inline-code backticks with punctuation or trailing space
        for code in ("return view;", "x = (", "x = 1 "):
            thought = f"Use `{code}`"
            self.assert_matrix(thought + THINK_END + CALL_READ, [("read_file", {"path": "a.txt"})],
                               want_reasoning=thought, want_content="")
        # 9. Closing double quote even when content opens with quote or call
        self.assert_matrix('KEY = "v"' + THINK_END + '"v"\n' + CALL_READ,
                           [("read_file", {"path": "a.txt"})], want_reasoning='KEY = "v"', want_content='"v"')
        # 10. Closed Markdown fence before </think>
        fence = "```python\nx = 1\n```"
        self.assert_matrix(fence + THINK_END + CALL_READ, [("read_file", {"path": "a.txt"})],
                           want_reasoning=fence, want_content="")

    def test_11_to_14_negatives_and_interrupted_generations(self):
        # 11. Quoted/prose mentions must never execute
        for txt in (
            "I could run " + CALL_READ,
            'Write `use `' + THINK_END + '` and wait` then think.\n' + THINK_END + '\nok',
            "Quote `" + CALL_READ + "` inline.\n" + THINK_END + "\nok",
            "Draft.\n" + CALL_READ + "\nWait, let me verify first.\n" + THINK_END + "\nok",
        ):
            self.assert_matrix(txt, [])
        # 12. Inside code blocks (fence, tilde, indented) must never execute
        for block in (
            "```xml\n" + CALL_READ + "\n```\n" + THINK_END + "\nok",
            "~~~\n" + CALL_READ + "\n~~~\n" + THINK_END + "\nok",
            "Notes:\n\n    <tool_call>\n    <function=read_file>\n    <parameter=path>\na.txt\n    </parameter>\n    </function>\n    </tool_call>\n" + THINK_END + "\nok",
        ):
            self.assert_matrix(block, [])
        # 13 & 14. Incomplete tool calls & generation interrupted across arbitrary cut boundaries
        partial = "Plan.\n" + CALL_READ
        self.assert_matrix(partial, [], finish="length")
        truncated = partial[:-20]  # cut inside </function> so #4427 cannot recover it even on finish="stop"
        self.assert_matrix(truncated, [], finish="stop")
        for cut in range(1, len(partial)):
            p = OutputParser(thinking=True, tools=TOOLS, stream_tools=True, recover=True)
            evs = p.feed(partial[:cut]) + p.feed(partial[cut:]) + p.finish("stop")
            self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["read_file"], f"cut={cut}")
        for cut in range(1, len(truncated)):
            p = OutputParser(thinking=True, tools=TOOLS, stream_tools=True, recover=True)
            evs = p.feed(truncated[:cut]) + p.feed(truncated[cut:]) + p.finish("stop")
            self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], [], f"trunc cut={cut}")


class ReasoningLoopEffortMatrix(unittest.TestCase):
    """Covers Qwen4 efforts (off/low/high/xhigh/default), medium, missing header, multimodal, tool calls & wrap."""

    def setUp(self):
        self.addCleanup(FE.use_family, None)
        self.ct = ChatTemplate(DATA_QWEN4 / "chat_template.jinja")
        self.tok = ByteTokenizer()
        self.loop = "Let me inspect the workspace and write package.json now. " * 600

    def _service(self, scripts, recovery="wrap"):
        eng = MockEngine(self.tok, scripts, max_context=100000)
        svc = Service(eng, self.tok, self.ct)
        svc.set_family("qwen4")
        svc.answer_room = False
        svc.reasoning_loop_recovery = recovery
        return eng, svc

    def test_qwen4_efforts_and_recover_vs_wrap(self):
        msgs = [{"role": "user", "content": "Inspect workspace and write a file."}]
        for mode in ("wrap", "recover", "stop"):
            for effort in ("low", "medium", "high", "xhigh", None):
                with self.subTest(mode=mode, effort=effort):
                    second = CALL_WRITE if mode in ("wrap", "recover") else "Done."
                    scripts = [self.loop, second if mode != "recover" or effort not in ("high", "xhigh", "medium", None)
                               else "Fixed.\n</think>\n" + CALL_WRITE]
                    eng, svc = self._service(scripts, recovery=mode)
                    kwargs = Q4.effort_kwargs(effort) if effort else {}
                    ids = svc.encode_prompt(msgs, TOOLS, kwargs)
                    evs = list(svc.run(ids, True, TOOLS, 32000, {"temperature": 1.0, "presence_penalty": 0.0}, threading.Event()))
                    done = evs[-1][1]
                    if mode == "stop":
                        self.assertEqual(done["finish"], "length")
                        self.assertEqual(done["reasoning_recoveries"], 0)
                    else:
                        self.assertEqual(done["finish"], "stop")
                        self.assertEqual(done["reasoning_recoveries"], 1)
                        got_calls = [e.call.name for k, e in evs if k == "event" and e.kind == "tool_call"]
                        self.assertEqual(got_calls, ["write_file"])

    def test_missing_header_and_multimodal_recover_and_wrap(self):
        for recovery in ("wrap", "recover"):
            for emb in (None, "/tmp/fake-vision.bin"):
                with self.subTest(recovery=recovery, emb=bool(emb)):
                    eng, svc = self._service([self.loop, "Saw red triangle.\n" + CALL_READ], recovery=recovery)
                    if emb:
                        svc.embeddings.path = emb
                    ids = self.tok.encode("<|im_start|>user\nIdentify shape<|im_end|>\n<|im_start|>assistant\n<think>", parse_special=True)
                    evs = list(svc.run(ids, True, TOOLS, 32000, {}, threading.Event()))
                    self.assertEqual(evs[-1][1]["finish"], "stop")
                    self.assertEqual(evs[-1][1]["reasoning_recoveries"], 1)
                    self.assertEqual([e.call.name for k, e in evs if k == "event" and e.kind == "tool_call"], ["read_file"])


class StreamingApiToolContinuation(unittest.TestCase):
    """Tests /v1/chat/completions and /v1/messages SSE streaming + multi-turn tool continuation with Qwen4."""

    def setUp(self):
        self.addCleanup(FE.use_family, None)
        self.ct = ChatTemplate(DATA_QWEN4 / "chat_template.jinja")
        self.tok = ByteTokenizer()

    def _run_http(self, scripts, fn):
        eng = MockEngine(self.tok, scripts, max_context=CTX)
        svc = Service(eng, self.tok, self.ct)
        svc.set_family("qwen4")
        svc.answer_room = False
        svc.reasoning_loop_recovery = "wrap"
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            return fn(base, svc, eng)
        finally:
            httpd.shutdown()
            httpd.server_close()

    @staticmethod
    def _post_sse(url: str, body: dict):
        req = urllib.request.Request(
            url, data=json.dumps(dict(body, stream=True)).encode(),
            headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
        out = []
        for line in raw.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                out.append(json.loads(line[6:]))
        return out

    def test_openai_streaming_tool_call_and_continuation(self):
        loop = "Checking workspace again. " * 600
        # Script 1: reasoning loop -> wraps up -> emits inline write_file tool call
        # Script 2: clean turn after tool result -> final text answer
        scripts = [
            loop,
            "Now writing." + THINK_END + CALL_WRITE,
            "Verified contents match TOOL_CALL_SUCCESS." + THINK_END + "All done.",
        ]
        oai_tools = [{"type": "function", "function": t} for t in TOOLS]

        def check(base, _svc, eng):
            chunks1 = self._post_sse(f"{base}/v1/chat/completions", {
                "model": "qwen4-35b-a3b-compact",
                "messages": [{"role": "user", "content": "Write a.txt"}],
                "tools": oai_tools,
                "max_tokens": 16000,
            })
            finish1 = [c["choices"][0]["finish_reason"] for c in chunks1 if c.get("choices") and c["choices"][0].get("finish_reason")]
            self.assertEqual(finish1, ["tool_calls"])
            tcs = {}
            for c in chunks1:
                for ch in c.get("choices", []):
                    for d in ch.get("delta", {}).get("tool_calls", []):
                        idx = d["index"]
                        slot = tcs.setdefault(idx, {"id": d.get("id", ""), "name": "", "args": ""})
                        if d.get("id"):
                            slot["id"] = d["id"]
                        fn = d.get("function") or {}
                        slot["name"] += fn.get("name", "")
                        slot["args"] += fn.get("arguments", "")
            self.assertEqual(len(tcs), 1)
            self.assertEqual(tcs[0]["name"], "write_file")
            self.assertEqual(json.loads(tcs[0]["args"]), {"path": "a.txt", "content": "hello"})

            # Continuation turn: send assistant tool call + tool result back to Qwen4 template
            chunks2 = self._post_sse(f"{base}/v1/chat/completions", {
                "model": "qwen4-35b-a3b-compact",
                "messages": [
                    {"role": "user", "content": "Write a.txt"},
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": tcs[0]["id"], "type": "function",
                        "function": {"name": "write_file", "arguments": tcs[0]["args"]},
                    }]},
                    {"role": "tool", "tool_call_id": tcs[0]["id"], "content": "OK"},
                ],
                "tools": oai_tools,
                "max_tokens": 4000,
            })
            finish2 = [c["choices"][0]["finish_reason"] for c in chunks2 if c.get("choices") and c["choices"][0].get("finish_reason")]
            self.assertEqual(finish2, ["stop"])
            text2 = "".join(ch.get("delta", {}).get("content", "") for c in chunks2 for ch in c.get("choices", []))
            self.assertEqual(text2, "All done.")

        self._run_http(scripts, check)

    def test_anthropic_streaming_signed_thinking_and_tool_continuation(self):
        scripts = [
            "Need to read a.txt first." + THINK_END + CALL_READ,
            "Read succeeded." + THINK_END + "Finished.",
        ]
        ant_tools = [{"name": t["name"], "input_schema": t["parameters"]} for t in TOOLS]

        def check(base, _svc, _eng):
            evs1 = self._post_sse(f"{base}/v1/messages", {
                "model": "qwen4-35b-a3b-compact",
                "messages": [{"role": "user", "content": "Read a.txt"}],
                "tools": ant_tools,
                "max_tokens": 4000,
            })
            starts = [e for e in evs1 if e["type"] == "content_block_start"]
            self.assertEqual([s["content_block"]["type"] for s in starts], ["thinking", "tool_use"])
            self.assertEqual(starts[0]["content_block"]["signature"], "strata")
            sig_deltas = [e for e in evs1 if e.get("delta", {}).get("type") == "signature_delta"]
            self.assertEqual(len(sig_deltas), 1)
            self.assertEqual(sig_deltas[0]["delta"]["signature"], "strata")
            md1 = next(e for e in evs1 if e["type"] == "message_delta")
            self.assertEqual(md1["delta"]["stop_reason"], "tool_use")
            tu = starts[1]["content_block"]
            partial_json = "".join(e["delta"].get("partial_json", "") for e in evs1
                                   if e.get("index") == starts[1]["index"] and e["type"] == "content_block_delta")
            self.assertEqual(tu["name"], "read_file")
            self.assertEqual(json.loads(partial_json), {"path": "a.txt"})

            # Continuation with signed thinking + tool_use + tool_result
            evs2 = self._post_sse(f"{base}/v1/messages", {
                "model": "qwen4-35b-a3b-compact",
                "messages": [
                    {"role": "user", "content": "Read a.txt"},
                    {"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "Need to read a.txt first.", "signature": "strata"},
                        {"type": "tool_use", "id": tu["id"], "name": "read_file", "input": {"path": "a.txt"}},
                    ]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu["id"], "content": "TOOL_CALL_SUCCESS"}]},
                ],
                "tools": ant_tools,
                "max_tokens": 4000,
            })
            text2 = "".join(e["delta"].get("text", "") for e in evs2 if e.get("delta", {}).get("type") == "text_delta")
            self.assertEqual(text2, "Finished.")
            md2 = next(e for e in evs2 if e["type"] == "message_delta")
            self.assertEqual(md2["delta"]["stop_reason"], "end_turn")

        self._run_http(scripts, check)


if __name__ == "__main__":
    unittest.main()
