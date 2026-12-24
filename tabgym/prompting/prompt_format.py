"""How a rendered prompt string becomes model text.

A rendered prompt is plain text ending at the answer marker. A base model
trains and scores on it as is. A chat-tuned model was trained to see its
conversation template around user text, so for it the whole prompt becomes one
user turn, the answer the assistant turn. The rendered corpus is the same in
both cases; only this step differs, so a plain and a chat run are episode-paired.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

PromptFormat = Literal["plain", "chat"]
SUPPORTED_PROMPT_FORMATS: tuple[str, ...] = ("plain", "chat")
DEFAULT_SYSTEM_PROMPT = (
    "You are a tabular prediction model. Given the labeled examples, "
    "answer the final query with the answer only."
)


@dataclass(frozen=True)
class PromptFormatter:
    format: PromptFormat
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    #: The tokenizer that owns the chat template; None in plain mode.
    tokenizer: Any = None
    #: Extra keyword arguments for apply_chat_template, such as
    #: enable_thinking=False for templates that open a reasoning block.
    template_kwargs: tuple[tuple[str, Any], ...] = ()

    @property
    def add_special_tokens(self) -> bool:
        # A chat template writes its own BOS; asking the tokenizer for one as
        # well gives Llama two.
        return self.format == "plain"

    def wrap(self, prompt: str) -> str:
        if self.format == "plain":
            return prompt
        wrapped = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
            **dict(self.template_kwargs),
        )
        # Templates trim message content. A rendered prompt starts with text
        # and ends at the answer marker, so trimming is a no-op; anything else
        # would shift every loss span, so it is refused rather than tolerated.
        if wrapped.count(prompt) != 1 or prompt != prompt.strip():
            raise ValueError(
                "chat template did not keep the rendered prompt verbatim exactly once; "
                f"prompt starts {prompt[:24]!r} and ends {prompt[-24:]!r}"
            )
        return wrapped

    def prompt_offset(self, prompt: str) -> int:
        """Character index of ``prompt`` inside ``wrap(prompt)``."""

        return 0 if self.format == "plain" else self.wrap(prompt).index(prompt)

    def continuation(self, answer: str) -> str:
        """The answer text scored and trained after ``wrap(prompt)``.

        Plain text puts one space between ``Answer:`` and the answer. The
        assistant header of a chat template already ends in a newline, so the
        answer starts flush there.
        """

        stripped = answer.lstrip()
        return stripped if self.format == "chat" else " " + stripped


PLAIN_FORMATTER = PromptFormatter(format="plain")


def build_prompt_formatter(
    prompt_format: str, tokenizer: Any, system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> PromptFormatter:
    if prompt_format not in SUPPORTED_PROMPT_FORMATS:
        raise ValueError(
            f"unknown prompt_format {prompt_format!r}; expected one of {SUPPORTED_PROMPT_FORMATS}"
        )
    if prompt_format == "plain":
        if system_prompt != DEFAULT_SYSTEM_PROMPT:
            raise ValueError("system_prompt only applies to prompt_format 'chat'")
        return PLAIN_FORMATTER
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        raise ValueError(
            "prompt_format 'chat' needs a tokenizer with a chat template; this one has no chat template"
        )
    kwargs: tuple[tuple[str, Any], ...] = ()
    if "enable_thinking" in str(template):
        kwargs = (("enable_thinking", False),)
    return PromptFormatter(
        format="chat", system_prompt=system_prompt, tokenizer=tokenizer, template_kwargs=kwargs,
    )
