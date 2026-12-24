import pytest

from tabgym.prompting.prompt_format import (
    DEFAULT_SYSTEM_PROMPT, PLAIN_FORMATTER, build_prompt_formatter,
)

PROMPT = "Task: y\n\n[Row] x=1\nAnswer: B\n\n[Row] x=2\nAnswer:"


class LlamaLikeTokenizer:
    """Mimics Llama 3.1: BOS in the template, content trimmed, no thinking switch."""

    chat_template = "{% for m in messages %}...{% endfor %}"
    bos_token = "<|begin_of_text|>"
    eos_token = "<|eot_id|>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        assert not tokenize and add_generation_prompt
        assert "enable_thinking" not in kwargs
        out = self.bos_token
        for m in messages:
            out += f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content'].strip()}<|eot_id|>"
        return out + "<|start_header_id|>assistant<|end_header_id|>\n\n"


class QwenLikeTokenizer:
    chat_template = "{% if enable_thinking %}<think>{% endif %}"
    bos_token = None
    eos_token = "<|im_end|>"
    seen_kwargs: dict = {}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        QwenLikeTokenizer.seen_kwargs = dict(kwargs)
        out = ""
        for m in messages:
            out += f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n"
        tail = "<think>\n\n</think>\n\n" if kwargs.get("enable_thinking") is False else "<think>\n"
        return out + "<|im_start|>assistant\n" + tail


class TemplateLessTokenizer:
    chat_template = None
    eos_token = "<|end_of_text|>"


def test_plain_formatter_is_identity():
    assert PLAIN_FORMATTER.wrap(PROMPT) == PROMPT
    assert PLAIN_FORMATTER.prompt_offset(PROMPT) == 0
    assert PLAIN_FORMATTER.continuation(" A") == " A"
    assert PLAIN_FORMATTER.continuation("A") == " A"
    assert PLAIN_FORMATTER.add_special_tokens is True


def test_chat_wrap_keeps_prompt_verbatim_once_and_reports_offset():
    formatter = build_prompt_formatter("chat", LlamaLikeTokenizer())
    wrapped = formatter.wrap(PROMPT)
    assert wrapped.count(PROMPT) == 1
    offset = formatter.prompt_offset(PROMPT)
    assert wrapped[offset : offset + len(PROMPT)] == PROMPT
    assert wrapped.startswith("<|begin_of_text|><|start_header_id|>system")
    assert DEFAULT_SYSTEM_PROMPT in wrapped
    assert wrapped.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    assert formatter.add_special_tokens is False


def test_chat_continuation_drops_the_leading_space():
    formatter = build_prompt_formatter("chat", LlamaLikeTokenizer())
    assert formatter.continuation(" A") == "A"
    assert formatter.continuation("A") == "A"


def test_chat_passes_enable_thinking_false_only_when_template_supports_it():
    formatter = build_prompt_formatter("chat", QwenLikeTokenizer())
    wrapped = formatter.wrap(PROMPT)
    assert QwenLikeTokenizer.seen_kwargs == {"enable_thinking": False}
    assert wrapped.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_chat_refuses_template_less_tokenizer():
    with pytest.raises(ValueError, match="no chat template"):
        build_prompt_formatter("chat", TemplateLessTokenizer())


def test_chat_refuses_prompt_the_template_would_alter():
    formatter = build_prompt_formatter("chat", LlamaLikeTokenizer())
    with pytest.raises(ValueError, match="verbatim"):
        formatter.wrap("  leading spaces get trimmed\nAnswer:")


def test_unknown_format_is_rejected():
    with pytest.raises(ValueError, match="prompt_format"):
        build_prompt_formatter("markdown", LlamaLikeTokenizer())


def test_plain_with_custom_system_prompt_is_rejected():
    with pytest.raises(ValueError, match="system_prompt"):
        build_prompt_formatter("plain", None, system_prompt="custom")


QWEN = "Qwen/Qwen3.5-9B"
QWEN_REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
LLAMA_INSTRUCT = "meta-llama/Llama-3.1-8B-Instruct"
LLAMA_INSTRUCT_REV = "0e9e39f249a16976918f6564b8830bc894c89659"


def _cached_tokenizer(name, revision):
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name, revision=revision)
    except Exception:  # not cached on this machine
        return None


def _cached_qwen_tokenizer():
    return _cached_tokenizer(QWEN, QWEN_REV)


def _assert_joint_and_split_tokenization_agree(tokenizer, formatter, prompt=PROMPT):
    wrapped = formatter.wrap(prompt)
    eos_id = tokenizer.eos_token_id
    bos_id = getattr(tokenizer, "bos_token_id", None)
    wrapped_ids = tokenizer(wrapped, add_special_tokens=False).input_ids
    if bos_id is not None:
        assert wrapped_ids.count(bos_id) == 1
    for letter in "ABCDEFGH":
        joint = tokenizer(
            wrapped + formatter.continuation(f" {letter}"), add_special_tokens=False,
        ).input_ids + [eos_id]
        split = (
            wrapped_ids
            + tokenizer.encode(formatter.continuation(f" {letter}"), add_special_tokens=False)
            + [eos_id]
        )
        assert joint == split
        answer_ids = tokenizer.encode(
            formatter.continuation(f" {letter}"), add_special_tokens=False,
        )
        assert len(answer_ids) == 1


def test_real_qwen_template_has_no_extra_specials_and_closed_think_block():
    tokenizer = _cached_qwen_tokenizer()
    if tokenizer is None:
        pytest.skip("Qwen3.5-9B tokenizer not cached")
    formatter = build_prompt_formatter("chat", tokenizer)
    wrapped = formatter.wrap(PROMPT)
    assert wrapped.count(PROMPT) == 1
    assert wrapped.endswith("<think>\n\n</think>\n\n")
    with_specials = tokenizer(wrapped, add_special_tokens=True).input_ids
    without = tokenizer(wrapped, add_special_tokens=False).input_ids
    assert with_specials == without  # Qwen adds nothing; chat mode uses False anyway
    assert len(tokenizer.encode(formatter.continuation(" A"), add_special_tokens=False)) == 1
    _assert_joint_and_split_tokenization_agree(tokenizer, formatter)


LLAMA_PROMPT = "Task: predict y.\n\n[Row] a=1, b=x\nAnswer: B\n\n[Row] a=2, b=y\nAnswer:"


def test_real_llama_instruct_joint_and_split_tokenization_agree():
    tokenizer = _cached_tokenizer(LLAMA_INSTRUCT, LLAMA_INSTRUCT_REV)
    if tokenizer is None:
        pytest.skip("Llama-3.1-8B-Instruct tokenizer not cached")
    formatter = build_prompt_formatter("chat", tokenizer)
    _assert_joint_and_split_tokenization_agree(tokenizer, formatter, prompt=LLAMA_PROMPT)
