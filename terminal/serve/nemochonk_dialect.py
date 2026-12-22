"""Mistral 5 Nano's (NemoChonk, Tekken v15) text spelling, translated to the forms serve's parser reads.

The model writes its reasoning as `[THINK] ... [/THINK]` and each tool call as `[TOOL_CALLS]NAME[ARGS]{json}` (an optional `[CALL_ID]id` between the name and
`[ARGS]`); a call ends at the next `[TOOL_CALLS]` or at the end of the reply.  `NemochonkDialect.feed_channels()` returns ("reasoning", text) for the thinking and
("content", text) for everything else, with each call rewritten as `<tool_call>\\n{"name": NAME, "arguments": {json}}\\n</tool_call>` (the JSON form
JsonOutputParser reads).  The arguments are passed on as they arrive, so a long call still streams; a tag split across deltas is held back until it is complete.
"""
from __future__ import annotations

import json

THINK, THINK_END = "[THINK]", "[/THINK]"
CALLS, ARGS, CALL_ID = "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"

#: the tags each state looks for; anything else is that state's text
_TAGS = {
    "content": (THINK, CALLS),
    "think": (THINK_END,),
    "name": (CALL_ID, ARGS),
    "callid": (ARGS,),
    "args": (CALLS,),
}


class NemochonkDialect:
    """Stateful: one per reply."""

    def __init__(self):
        self.state = "content"
        self.buf = ""
        self.name = ""

    def _close(self) -> str:
        return "}\n</tool_call>\n"

    def _emit(self, chunk: str, out: list) -> None:
        if not chunk:
            return
        if self.state == "think":
            out.append(("reasoning", chunk))
        elif self.state == "name":
            self.name += chunk
        elif self.state == "callid":
            pass                                  # the call's id: the server makes its own
        else:                                     # content and args
            out.append(("content", chunk))

    def _tag(self, tag: str, out: list) -> None:
        if tag == THINK:
            self.state = "think"
        elif tag == THINK_END:
            self.state = "content"
        elif tag == CALLS:
            if self.state == "args":
                out.append(("content", self._close()))
            self.state, self.name = "name", ""
        elif tag == CALL_ID:
            self.state = "callid"
        elif tag == ARGS:
            out.append(("content", '<tool_call>\n{"name": %s, "arguments": ' % json.dumps(self.name.strip())))
            self.state = "args"

    def feed_channels(self, text: str = "", final: bool = False) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self.buf += text
        while self.buf:
            tags = _TAGS[self.state]
            best, which = -1, None
            for t in tags:
                i = self.buf.find(t)
                if i >= 0 and (best < 0 or i < best):
                    best, which = i, t
            if which is not None:
                self._emit(self.buf[:best], out)
                self.buf = self.buf[best + len(which):]
                self._tag(which, out)
                continue
            # hold back a possible tag start at the end ("[", "[TOOL_CA", ...)
            keep = 0
            if not final:
                for t in tags:
                    for n in range(min(len(t) - 1, len(self.buf)), 0, -1):
                        if self.buf.endswith(t[:n]):
                            keep = max(keep, n)
                            break
            self._emit(self.buf[:len(self.buf) - keep], out)
            self.buf = self.buf[len(self.buf) - keep:]
            break
        if final:
            if self.state == "args":
                out.append(("content", self._close()))
            elif self.state in ("name", "callid") and self.name.strip():     # a call with no [ARGS]: no arguments
                out.append(("content", '<tool_call>\n{"name": %s, "arguments": {}}\n</tool_call>\n' % json.dumps(self.name.strip())))
            self.state = "content"
        return out


def normalize_effort(value) -> str | None:
    """A request's reasoning level in the template's words: none | low | medium | high (None: the template's default, high)."""
    if value is None or value is False:
        return "none" if value is False else None
    v = str(value).strip().lower()
    if v in ("none", "off", "no_think", "minimal"):
        return "none"
    if v in ("low", "medium", "high"):
        return v
    if v in ("max", "xhigh"):
        return "high"
    return None


def template_kwargs(kwargs: dict) -> dict:
    """The render arguments with the thinking switches the clients send (enable_thinking, reasoning_effort) as this template's reasoning_effort
    (missing: the template's default, high), and the template's bos_token / eos_token, which serve's ChatTemplate does not define."""
    out = {"bos_token": "<s>", "eos_token": "</s>", **kwargs}
    effort = normalize_effort(out.get("reasoning_effort"))
    if out.get("enable_thinking") is False:
        effort = "none"
    if effort is None:
        out.pop("reasoning_effort", None)
    else:
        out["reasoning_effort"] = effort
    return out
