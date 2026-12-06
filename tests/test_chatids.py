from types import SimpleNamespace

from moe_ep.chatids import chat_ids


class ListTok:
    def apply_chat_template(self, messages, **kw):
        return [1, 2, 3]


class NestedListTok:
    def apply_chat_template(self, messages, **kw):
        return [[1, 2, 3]]


class DictTok:
    def apply_chat_template(self, messages, **kw):
        return {"input_ids": [[1, 2, 3]]}


class EncodingTok:
    def apply_chat_template(self, messages, **kw):
        return SimpleNamespace(input_ids=[[7, 8]])


def test_flat_list():
    assert chat_ids(ListTok(), [], add_generation_prompt=True) == [1, 2, 3]


def test_nested_list():
    assert chat_ids(NestedListTok(), [], add_generation_prompt=True) == [1, 2, 3]


def test_dict_batch_encoding():
    assert chat_ids(DictTok(), [], add_generation_prompt=True) == [1, 2, 3]


def test_object_with_input_ids():
    assert chat_ids(EncodingTok(), [], add_generation_prompt=True) == [7, 8]


def test_enable_thinking_forwarded_and_fallback():
    seen = {}

    class ThinkTok:
        def apply_chat_template(self, messages, **kw):
            seen.update(kw)
            return [4, 5]

    assert chat_ids(ThinkTok(), [], add_generation_prompt=True, enable_thinking=False) == [4, 5]
    assert seen["enable_thinking"] is False

    class StrictTok:
        def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, return_dict=False):
            return [9, 10]

    assert chat_ids(StrictTok(), [], add_generation_prompt=True, enable_thinking=False) == [9, 10]
