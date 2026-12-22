"""Mistral 5 Nano's text spelling (serve/nemochonk_dialect.py), its parser (frontend.NemochonkOutputParser), its chat template, the tool-format detection, the
engine kind (serve/nemochonk_kind.py) and the Tekken tokenizer rule (tools/strata_tokenizer.py).  No engine, no model files."""
from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import strata_tokenizer as ST
from serve import nemochonk_dialect as D, nemochonk_kind as K, toolformat
from serve.frontend import ChatTemplate, NemochonkOutputParser, parser_for_template

TEMPLATE = TERMINAL / "serve" / "nemochonk_chat_template.jinja"
WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


def channels_by(text: str, size: int) -> list[tuple[str, str]]:
    d = D.NemochonkDialect()
    out = []
    for i in range(0, len(text), size):
        out += d.feed_channels(text[i:i + size])
    out += d.feed_channels("", final=True)
    merged: list[tuple[str, str]] = []
    for kind, chunk in out:                       # adjacent chunks of one kind are one text, however the deltas fell
        if merged and merged[-1][0] == kind:
            merged[-1] = (kind, merged[-1][1] + chunk)
        else:
            merged.append((kind, chunk))
    return merged


class DialectTest(unittest.TestCase):
    TEXT = '[THINK]Need the weather.[/THINK]Checking.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{"city": "Rome"}'
    WANT = [("reasoning", "Need the weather."),
            ("content", 'Checking.<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>\n'
                        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Rome"}}\n</tool_call>\n')]

    def test_every_split_gives_the_same_channels(self):
        for size in (1, 2, 3, 5, 11, 1000):
            self.assertEqual(channels_by(self.TEXT, size), self.WANT, size)

    def test_plain_brackets_stay_text(self):
        self.assertEqual(channels_by("a [link](x) and [THIN", 1), [("content", "a [link](x) and [THIN")])

    def test_effort_words(self):
        self.assertEqual(D.template_kwargs({"reasoning_effort": "xhigh"})["reasoning_effort"], "high")
        self.assertEqual(D.template_kwargs({"enable_thinking": False})["reasoning_effort"], "none")
        self.assertNotIn("reasoning_effort", D.template_kwargs({"reasoning_effort": "weird"}))


class ParserTest(unittest.TestCase):
    def test_reasoning_content_and_call_events(self):
        p = NemochonkOutputParser(tools=[t["function"] for t in WEATHER], stream_tools=False, recover=True)
        events = []
        for ch in DialectTest.TEXT:
            events += p.feed(ch)
        events += p.finish("stop")
        kinds = {e.kind for e in events}
        self.assertIn("reasoning", kinds)
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "Need the weather.")
        self.assertEqual("".join(e.text for e in events if e.kind == "content").strip(), "Checking.")
        calls = [e.call for e in events if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Rome"})])


class TemplateTest(unittest.TestCase):
    def test_detected_as_its_own_form(self):
        src = TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(toolformat.tool_format(src), "nemochonk")
        self.assertIs(parser_for_template(src), NemochonkOutputParser)

    def test_render_in_the_templates_order(self):
        """The desktop app's template: <s>, the system prompt, the tools once, the settings (default high), then the turns; </s> after each reply."""
        tpl = ChatTemplate(TEMPLATE)
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": "", "reasoning_content": "Use the tool.",
                 "tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
                {"role": "tool", "content": "sunny"}, {"role": "user", "content": "Thanks"}]
        got = tpl.render(msgs, tools=WEATHER)
        self.assertEqual(got, '<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]' + json.dumps(WEATHER) + '[/AVAILABLE_TOOLS]'
                              '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Weather?[/INST]'
                              '[THINK]Use the tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>'
                              '[TOOL_RESULTS]sunny[/TOOL_RESULTS][INST]Thanks[/INST]')
        self.assertEqual(tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="low"),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]hi[/INST]')


class KindTest(unittest.TestCase):
    def test_args_drop_one_shot_modes_and_add_serve(self):
        cfg = {"arch": "nemochonk", "exe": "/x/strata-nemochonk", "args": ["--model", "/w", "--chat", "hi", "--gen", "512", "--bench", "--gpus", "2"]}
        self.assertTrue(K.is_nemochonk(cfg))
        self.assertEqual(K.engine_args(cfg), ["--model", "/w", "--gpus", "2", "--serve"])
        self.assertFalse(K.is_nemochonk({"exe": "strata-hy4"}))


class TekkenTokenizerTest(unittest.TestCase):
    """A tiny tekken.json: the ids, the tiktoken merge order (by the rank of the token a pair makes) and the special tokens."""

    def test_extract_and_encode(self):
        words = [bytes([b]) for b in range(256)] + [b"ab", b"bc", b"abc", b" a", b"12", b"21", b"212"]
        vocab = [{"rank": i, "token_bytes": base64.b64encode(w).decode(), "token_str": None} for i, w in enumerate(words)]
        specials = [{"rank": i, "token_str": s, "is_control": True} for i, s in enumerate(["<unk>", "<s>", "</s>", "[INST]", "[/INST]"])]
        t = {"config": {"pattern": ST.TEKKEN_PATTERN, "default_vocab_size": 5 + len(words), "default_num_special_tokens": 5, "version": "v15"},
             "vocab": vocab, "special_tokens": specials}
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "tekken.json"
            src.write_text(json.dumps(t), encoding="utf-8")
            ST.extract_tekken(src, Path(d) / "tok")
            out = Path(d) / "tok"
            vocab_ids = json.loads((out / "vocab.json").read_text(encoding="utf-8"))
            toks = [None] * len(vocab_ids)
            for k, i in vocab_ids.items():
                toks[i] = k
            cfg = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
            tk = ST.Tokenizer(toks, (out / "merges.txt").read_text(encoding="utf-8").split("\n"),
                              json.loads((out / "token_type.json").read_text()), cfg["pre"], cfg["special_ids"])
        sid = {w: 5 + i for i, w in enumerate(words)}
        # "abc": ab (rank 256) merges before bc (257), then ab+c -> abc
        self.assertEqual(tk.encode("abc"), [sid[b"abc"]])
        # digits group in threes from the right: "1212" is 1 | 212, never 12 | 12 (which the vocabulary would also allow)
        self.assertEqual(tk.encode("1212"), [sid[b"1"], sid[b"212"]])
        self.assertEqual(tk.encode("<s>[INST]abc[/INST]", parse_special=True), [1, 3, sid[b"abc"], 4])
        self.assertNotIn(3, tk.encode("[INST]"))                         # in a message it is text
        self.assertEqual(tk.decode(tk.encode("x abc 1234")), "x abc 1234")
        self.assertEqual(cfg["special_ids"]["eos"], 2)


if __name__ == "__main__":
    unittest.main()
