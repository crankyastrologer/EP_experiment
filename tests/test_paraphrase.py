import json

import pytest

from moe_ep import paraphrase as pp


def test_build_messages_has_style_and_question():
    msgs = pp.build_messages("Why is the sky blue?", 1)
    assert msgs[0]["role"] == "system"
    assert "formal" in msgs[0]["content"].lower()
    assert msgs[1] == {"role": "user", "content": "Why is the sky blue?"}


def test_build_messages_rejects_unknown_style():
    with pytest.raises(ValueError):
        pp.build_messages("q", 9)


def test_plan_skips_done_and_covers_styles():
    bases = [
        {"domain": "chat", "sample_id": 1, "prompt": "a"},
        {"domain": "chat", "sample_id": 2, "prompt": "b"},
    ]
    items = pp.plan(bases, variants=3, done={(1, 1)})
    keys = [(i["sample_id"], i["paraphrase_id"]) for i in items]
    assert (1, 1) not in keys
    assert len(items) == 5
    assert {pid for _, pid in keys} == {1, 2, 3}


def test_done_keys_round_trip(tmp_path):
    p = tmp_path / "out.jsonl"
    p.write_text(
        json.dumps({"sample_id": 4, "paraphrase_id": 2}) + "\n"
        + "not json\n"
        + json.dumps({"sample_id": 5, "paraphrase_id": 1}) + "\n"
    )
    assert pp.done_keys(p) == {(4, 2), (5, 1)}


def test_record_is_capture_compatible():
    class Args:
        model = "m"
        revision = "r"
        max_tokens = 64
        seed = 0

    item = {
        "domain": "chat",
        "sample_id": 3,
        "paraphrase_id": 2,
        "base_prompt": "original",
        "messages": pp.build_messages("original", 2),
    }
    rec = pp.record(item, "  rewritten  \n", Args())
    assert rec["prompt"] == "rewritten"
    assert rec["response"] == ""
    assert rec["paraphrase_id"] == 2
    assert rec["style"] == "casual"


def test_clean_rewrite_strips_think_block():
    assert pp.clean_rewrite("<think>\nPlan...\n</think>\n\nHow is the sky blue?\n") == "How is the sky blue?"


def test_base_records_emit_paraphrase_id_zero_and_skip_done():
    bases = [
        {"domain": "chat", "sample_id": 1, "prompt": "a"},
        {"domain": "chat", "sample_id": 2, "prompt": "b"},
    ]
    rows = pp.base_records(bases, done={(1, 0), (2, 1)})
    assert len(rows) == 1
    assert rows[0]["sample_id"] == 2
    assert rows[0]["paraphrase_id"] == 0
    assert rows[0]["prompt"] == "b"
    assert rows[0]["response"] == ""
