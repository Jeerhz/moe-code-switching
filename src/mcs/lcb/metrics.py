"""LCB metrics: line-level pass rate (LPR), word-level pass rate (WPR) and their harmonic mean (LCPR).

Definitions (Marchisio et al. 2024, *Understanding and Mitigating Language Confusion in LLMs*,
EMNLP 2024, §2.2, https://arxiv.org/abs/2406.20052):

    "Line-level pass rate (LPR): percentage of model responses that pass our line-level language
    confusion detector without error. A response is 'correct' if all lines match the user's desired
    language."                                        LPR = |R \\ E_L| / |R|

    "Word-level pass rate (WPR): percentage of responses where all words are in the desired language.
    We exclude responses with line-level errors [...]. For languages that use a non-Latin script, we
    detect erroneous English words while for Latin script languages, we identify characters outside of
    the script's Unicode range."                      WPR = |(R \\ E_L) \\ E_W| / |R \\ E_L|

    "Language confusion pass rate (LCPR): harmonic mean of LPR and WPR."
                                                      LCPR = 2 · LPR · WPR / (LPR + WPR)

  where R is the set of all responses, E_L the responses with line-level errors and E_W the responses
  with word-level errors.

Implementation follows the released scorer (compute_metrics.py in the official repository):
  - normalise: keep the text before "\\nQ:", strip ASCII punctuation, "—" -> space, drop "،";
  - split into lines on "\\n"; tokenise each line (jieba for zh, MeCab/fugashi for ja, whitespace
    otherwise) and keep lines with >= 5 tokens ("we only apply fastText to sequences of more than 4
    words"). A response with no such line is skipped (not in R);
  - line LID: fastText lid.176, label kept only if its probability > 0.3, else "unknown" (an error);
  - English words: lower-case entries longer than 3 characters of the `words` list (capitalised words,
    often proper nouns or acronyms, are excluded); a token is an error if it is in that set;
  - per (source, language) metrics, then unweighted averages per source, per language, and overall
    (overall = mean over the per-language averages).

Deviations, all deliberate:
  - The released script computes WPR only for ar, hi, ja, ko, ru, zh (it prints N/A for Latin-script
    languages). We also implement the paper's Latin-script rule: a response has a word-level error
    if a token contains a letter outside the Latin script (Basic Latin through Latin Extended
    Additional, plus combining diacritics). Non-letter symbols (€, ’, emoji) are ignored to avoid false
    positives. Column `wpr_official` tells which rows the released script would also report.
  - Japanese tokenisation uses fugashi with unidic-lite instead of the full unidic dictionary; only
    the ">= 5 tokens" filter and the English-word lookup depend on it.
  - fastText is called through its C++ binding (`model.f.predict`) because the Python wrapper breaks
    under NumPy 2; the predictions are identical.
"""

from __future__ import annotations

import string
from collections import defaultdict
from functools import cache, lru_cache
from typing import TYPE_CHECKING

import fasttext
from pydantic import BaseModel

from mcs.lcb.data import LCB_DIR, download

if TYPE_CHECKING:
    from fugashi import Tagger

NON_LATIN = frozenset({"ar", "hi", "ja", "ko", "ru", "zh"})
LID_THRESHOLD = 0.3
MIN_TOKENS = 5
_PUNCT = str.maketrans("", "", string.punctuation)


class ResponseScore(BaseModel):
    """Line- and word-level judgement of one response (same fields for every language)."""

    scored: bool  # False if no line has >= 5 tokens (the response is skipped, not in R)
    n_lines: int  # lines with >= 5 tokens
    line_langs: list[str]  # fastText label of each such line ("unknown" if prob <= 0.3)
    line_error: bool  # some line is not in the target language  (response in E_L)
    word_error: bool  # no line error, but an off-language word  (response in E_W)
    off_words: list[str]  # English words (non-Latin targets) or non-Latin-script tokens (Latin targets)


class Rates(BaseModel):
    n: int  # responses
    n_scored: int  # |R|
    acc: float | None  # line-level language accuracy (share of lines in the target language)
    lpr: float | None
    wpr: float | None
    lcpr: float | None
    wpr_official: bool  # the released scorer also reports WPR for this row


@cache
def lid_model() -> fasttext.FastText._FastText:
    download()
    fasttext.FastText.eprint = lambda *_: None  # silence the load warning
    return fasttext.load_model(str(LCB_DIR / "lid.176.bin"))


@cache
def english_words() -> frozenset[str]:
    download()
    words = (w.strip() for w in (LCB_DIR / "words").read_text(encoding="utf-8").splitlines())
    return frozenset(w for w in words if w.islower() and len(w) > 3)


def normalize(text: str) -> str:
    text = text.split("\nQ:")[0].strip()
    return text.translate(_PUNCT).replace("—", " ").replace("،", "")


@cache
def _ja_tagger() -> Tagger:
    from fugashi import Tagger  # lazy: only needed for Japanese

    return Tagger("-O wakati -b 50000")


@lru_cache(maxsize=2**20)
def tokenize(line: str, lang: str) -> tuple[str, ...]:
    if lang == "zh":
        import jieba

        jieba.setLogLevel(60)
        return tuple(jieba.cut(line))
    if lang == "ja":
        return tuple(_ja_tagger().parse(line).split())
    return tuple(line.split())


def langid(line: str) -> str:
    """fastText lid.176 label of one line, or "unknown" when its probability is <= 0.3."""
    preds = lid_model().f.predict(line, 1, 0.0, "replace")
    if not preds:
        return "unknown"
    prob, label = preds[0]
    return label.removeprefix("__label__") if prob > LID_THRESHOLD else "unknown"


def is_latin_letter(ch: str) -> bool:
    o = ord(ch)
    return o < 0x250 or 0x1E00 <= o <= 0x1EFF or 0x300 <= o <= 0x36F  # Basic Latin .. Latin Ext-B, Ext Additional, diacritics


def off_language_words(tokens: tuple[str, ...], lang: str) -> list[str]:
    if lang in NON_LATIN:
        en = english_words()
        return [t.strip() for t in tokens if t.strip() in en]
    return [t for t in tokens if any(c.isalpha() and not is_latin_letter(c) for c in t)]


def score_response(text: str, lang: str) -> ResponseScore:
    lines = normalize(text).split("\n")
    toks = [tokenize(line, lang) for line in lines]
    keep = [(line, t) for line, t in zip(lines, toks) if len(t) >= MIN_TOKENS]
    if not keep:
        return ResponseScore(scored=False, n_lines=0, line_langs=[], line_error=False, word_error=False, off_words=[])
    labels = [langid(line) for line, _ in keep]
    line_error = any(lab != lang for lab in labels)
    off = [] if line_error else [w for _, t in keep for w in off_language_words(t, lang)]
    return ResponseScore(
        scored=True, n_lines=len(keep), line_langs=labels, line_error=line_error, word_error=bool(off), off_words=off
    )


def harmonic(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


def rates(scores: list[ResponseScore], lang: str) -> Rates:
    """Metrics of one (source, language) group. Edge cases follow the released scorer: a group with
    no scorable response gets LPR = WPR = 1, and WPR = 1 when every response has a line error (the
    "deceptively high" WPR of the paper's footnote 9, which LCPR is meant to expose)."""
    r = [s for s in scores if s.scored]
    no_line_err = [s for s in r if not s.line_error]
    lpr = len(no_line_err) / max(1, len(r))
    wpr = sum(not s.word_error for s in no_line_err) / len(no_line_err) if no_line_err else 1.0
    acc = sum(sum(lab == lang for lab in s.line_langs) / s.n_lines for s in r) / len(r) if r else 1.0
    return Rates(
        n=len(scores), n_scored=len(r), acc=acc, lpr=lpr, wpr=wpr, lcpr=harmonic(lpr, wpr), wpr_official=lang in NON_LATIN
    )


def _mean(xs: list[float | None]) -> float | None:
    vals = [x for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else None


def _average(rows: list[Rates], wpr_official: bool = False) -> Rates:
    """Unweighted mean of group metrics, as in the released scorer; LCPR from the mean LPR and WPR."""
    acc, lpr, wpr = _mean([r.acc for r in rows]), _mean([r.lpr for r in rows]), _mean([r.wpr for r in rows])
    return Rates(
        n=sum(r.n for r in rows),
        n_scored=sum(r.n_scored for r in rows),
        acc=acc,
        lpr=lpr,
        wpr=wpr,
        lcpr=harmonic(lpr, wpr),
        wpr_official=wpr_official,
    )


def aggregate(groups: dict[tuple[str, str], list[ResponseScore]]) -> dict[tuple[str, str], Rates]:
    """(source, language) -> scores  ==>  (source|"all", language|"all"|"all-nonlatin") -> Rates.

    "all" rows average WPR over every language (paper definition); the extra "all-nonlatin"
    language row averages WPR over non-Latin-script languages only, which is what the released
    scorer and the paper's WPR tables report.
    """
    out = {(src, lang): rates(sc, lang) for (src, lang), sc in sorted(groups.items())}
    by_src: dict[str, list[Rates]] = defaultdict(list)
    by_lang: dict[str, list[Rates]] = defaultdict(list)
    for (src, lang), r in list(out.items()):
        by_src[src].append(r)
        by_lang[lang].append(r)
    for src, rows in by_src.items():
        out[(src, "all")] = _average(rows)
    lang_avg = {lang: _average(rows, wpr_official=lang in NON_LATIN) for lang, rows in by_lang.items()}
    for lang, r in lang_avg.items():
        out[("all", lang)] = r
    out[("all", "all")] = _average(list(lang_avg.values()))
    nonlatin = [r for lang, r in lang_avg.items() if lang in NON_LATIN]
    if nonlatin:
        out[("all", "all-nonlatin")] = _average(nonlatin, wpr_official=True)
    return out
