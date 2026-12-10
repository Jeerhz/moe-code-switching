"""Scoring the language of model outputs.

`langid` (restricted to the six study languages) labels the whole output and each sentence-like
segment. Two finer measures catch word-level code-switching that sentence-level language ID
misses: the share of Latin characters (for Japanese/Chinese targets) and the share of words that
occur in English NTREX text but never in the French, German or Spanish NTREX text (for Latin-script
targets).
"""

from __future__ import annotations

import re
from functools import cache

import langid
import numpy as np
from pydantic import BaseModel

from mcs.common import LANGS, ntrex

langid.set_languages([l.iso for l in LANGS.values()])
CJK = re.compile(r"[぀-ヿ㐀-鿿]")
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
WORD = re.compile(r"[^\W\d_]{3,}")
METRICS = ["in_target", "code_switched", "latin_share", "english_word_share"]


class OutputScore(BaseModel):
    in_target: bool  # whole output identified as the requested language
    code_switched: bool  # whole output or any segment identified as another language
    latin_share: float  # Latin letters / all letters
    english_word_share: float  # English-only words / all words


class Condition(BaseModel):
    name: str
    in_target_rate: float
    code_switch_rate: float
    mean_latin_share: float
    mean_english_word_share: float
    outputs: list[str]


@cache
def english_only_words() -> frozenset[str]:
    def words(lang: str) -> set[str]:
        return {w.lower() for line in ntrex(lang) for w in WORD.findall(line)}

    return frozenset(words("en") - words("fr") - words("de") - words("es"))


def segments(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?。！？])\s*|\n+", text)
    keep = []
    for p in parts:
        p = p.strip()
        if len(LATIN_WORD.findall(p)) >= 4 or len(CJK.findall(p)) >= 6:
            keep.append(p)
    return keep


def score(text: str, tgt: str) -> OutputScore:
    iso = LANGS[tgt].iso
    whole = langid.classify(text)[0] if text.strip() else "none"
    switched = whole != iso or any(langid.classify(s)[0] != iso for s in segments(text))
    letters = [c for c in text if c.isalpha()]
    latin = sum(1 for c in letters if c.isascii())
    words = [w.lower() for w in WORD.findall(text)]
    en_only = english_only_words()
    return OutputScore(
        in_target=whole == iso,
        code_switched=switched,
        latin_share=latin / max(len(letters), 1),
        english_word_share=sum(w in en_only for w in words) / max(len(words), 1),
    )


def summarise(name: str, outs: list[str], tgt: str) -> tuple[Condition, list[OutputScore]]:
    sc = [score(o, tgt) for o in outs]
    return (
        Condition(
            name=name,
            in_target_rate=float(np.mean([s.in_target for s in sc])),
            code_switch_rate=float(np.mean([s.code_switched for s in sc])),
            mean_latin_share=float(np.mean([s.latin_share for s in sc])),
            mean_english_word_share=float(np.mean([s.english_word_share for s in sc])),
            outputs=outs,
        ),
        sc,
    )
