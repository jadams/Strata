"""The Mistral 5 Nano engine as serve sees it: `strata-nemochonk` (engine/src/nemochonk) behind the `--serve` line protocol, with its own arguments.

The engine takes none of the Strata engine's flags that serve adds to a Qwen start (drafter, card-fit, expert profile, saved tuning), so `engine_args` returns the
config's own arguments plus `--serve`, and every step that would rewrite them is skipped by one test, `is_nemochonk(cfg)`.  The run config names the engine and its
arguments (see docs/NEMOCHONK_SERVE.md):

    {"arch": "nemochonk", "exe": "/path/strata-nemochonk", "tokenizer": "/path/tokenizer",
     "args": ["--model", "/weights", "--ctx", "8704", ...the preset of engine/src/nemochonk/SM86_FINAL.md...]}

One request at a time; no logprobs, no logit bias (a 400 that says so).
"""
from __future__ import annotations

ARCH = "nemochonk"
EXE_PREFIX = "strata-nemochonk"
EOS_ID = 2                                       # </s>
REFUSED = {"logprobs": "logprobs: not supported by the Mistral 5 Nano engine",
           "logit_bias": "logit_bias: not supported by the Mistral 5 Nano engine"}


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_nemochonk_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def is_nemochonk(cfg: dict | None) -> bool:
    """A run config for the Mistral 5 Nano engine: its arch, or its program."""
    if not isinstance(cfg, dict):
        return False
    return cfg.get("arch") == ARCH or is_nemochonk_exe(cfg.get("exe"))


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The config's arguments, the options the person set by hand over them, and `--serve`; nothing else."""
    from strata_control import user_args
    args = list(cfg["args"])
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    for flag in ("--chat", "--prompt", "--ids", "--bench", "--gen", "--info"):   # one-shot modes of the CLI: --serve is the only one serve can use
        while flag in args:
            at = args.index(flag)
            del args[at:at + (1 if flag in ("--bench", "--info") else 2)]
    if "--serve" not in args:
        args.append("--serve")
    return args


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer."""
    if getattr(engine, "nemochonk_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None or req.get("logprobs") is True:
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def ensure_tokenizer(cfg: dict, tpath) -> bool:
    """The tokenizer folder serve reads, made once from the checkpoint's tekken.json (`--model DIR`) with serve/nemochonk_chat_template.jinja.  Local only."""
    import sys
    from pathlib import Path
    args = cfg.get("args") or []
    model = next((args[i + 1] for i, a in enumerate(args) if a == "--model" and i + 1 < len(args)), None)
    tekken = Path(str(cfg.get("cwd") or ".")) / str(model) / "tekken.json" if model else None
    if tekken is None or not tekken.is_file():
        return False
    tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import strata_tokenizer
    strata_tokenizer.extract_tekken(tekken, tpath, Path(__file__).with_name("nemochonk_chat_template.jinja"))
    print(f"[strata] made the Mistral 5 Nano tokenizer from {tekken} -> {tpath}", flush=True)
    return (Path(tpath) / "vocab.json").exists()
