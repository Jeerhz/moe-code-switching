"""The two prompt sets used to measure and manipulate code-switching."""

from __future__ import annotations

from transformers import PreTrainedTokenizerBase

from mcs.common import LANGS, chat_prompt


def translation_prompts(tok: PreTrainedTokenizerBase, sources: list[str], tgt: str) -> list[str]:
    """English -> L translation: the model must leave English entirely."""
    return [chat_prompt(tok, f"Translate into {LANGS[tgt].name}:\n{s}") for s in sources]


def confusion_prompts(tok: PreTrainedTokenizerBase, sources: list[str], tgt: str) -> list[str]:
    """English context, English instruction, answer requested in L: invites language confusion."""
    name = LANGS[tgt].name
    return [
        chat_prompt(tok, f'Here is a sentence from an English news article:\n"{s}"\nIn {name}, explain in one sentence what it is about.')
        for s in sources
    ]
