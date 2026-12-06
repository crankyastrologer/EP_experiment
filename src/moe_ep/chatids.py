"""One place where chat-template tokenisation is normalised.

transformers 5.x returns a BatchEncoding from `apply_chat_template(tokenize=True)`
instead of a flat list of ids, and older versions returned a list. Every caller
goes through here so the difference cannot leak into capture or generation.
"""

from __future__ import annotations


def chat_ids(
    tokenizer,
    messages,
    *,
    add_generation_prompt: bool,
    enable_thinking: bool | None = None,
) -> list[int]:
    kwargs: dict = {
        "add_generation_prompt": add_generation_prompt,
        "tokenize": True,
        "return_dict": False,
    }
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    try:
        out = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        if "enable_thinking" in kwargs:
            kwargs.pop("enable_thinking")
            out = tokenizer.apply_chat_template(messages, **kwargs)
        else:
            raise
    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict):
        out = out["input_ids"]
    out = list(out)
    if out and not isinstance(out[0], int):
        out = list(out[0])
    return [int(x) for x in out]
