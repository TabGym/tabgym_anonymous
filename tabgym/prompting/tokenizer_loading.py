"""Load a tokenizer the same way for training, evaluation and audits.

Two families need more than ``AutoTokenizer``:

- Ministral 3 resolves to ``MistralCommonBackend``, which has no offset
  mapping, and answer-only SFT finds the answer tokens through the offsets. Its
  checkpoints also ship a ``tokenizer.json``, which loads as a
  ``TokenizersBackend`` that gives the same ids.
- Gemma 4 does not add ``<bos>`` to plain text, but its chat template starts
  with it and the model expects it at the start of a sequence. A tokenizer whose
  chat template starts with the BOS token gets it on plain text too. The rule
  does not change Qwen3.5 (no BOS token), Llama (adds BOS already) or OLMo 3
  (its chat template has no BOS).
"""

from __future__ import annotations

from typing import Any


def load_tokenizer(name_or_path: str, revision: str | None = None) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name_or_path, revision=revision)
    if type(tokenizer).__name__ == "MistralCommonBackend":
        from transformers import TokenizersBackend

        tokenizer = TokenizersBackend.from_pretrained(
            name_or_path, revision=revision, fix_mistral_regex=True,
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if _chat_template_starts_with_bos(tokenizer) and not _adds_bos(tokenizer):
        tokenizer.add_bos_token = True
        if not _adds_bos(tokenizer):
            raise ValueError(f"{name_or_path}: the tokenizer does not add {tokenizer.bos_token!r}")
    return tokenizer


def _adds_bos(tokenizer: Any) -> bool:
    ids = tokenizer("x", add_special_tokens=True)["input_ids"]
    return bool(ids) and ids[0] == tokenizer.bos_token_id


def _chat_template_starts_with_bos(tokenizer: Any) -> bool:
    if not tokenizer.bos_token or not getattr(tokenizer, "chat_template", None):
        return False
    try:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True,
        )
    except Exception:
        return False
    return text.startswith(tokenizer.bos_token)
