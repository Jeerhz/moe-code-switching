"""Core of the MoE Language Explorer (UI in app/explorer.py): traced generation and token languages.

`generate_traced` generates one answer and records, for every generated token, the top-k experts and
routing weights of each layer *at the step that produced it* (the forward pass whose output logits
were sampled into that token). `token_languages` labels every generated token with a v0 heuristic
consistent with the LCB metrics (mcs.lcb.metrics):
  - a token in a line whose fastText label is not the target language takes that line's label
    (line-level confusion);
  - otherwise, by script: kana -> ja, hangul -> ko, Han -> zh (ja if the target is Japanese),
    Cyrillic -> ru, Arabic -> ar, Devanagari -> hi; Latin letters -> English when the target uses
    another script, or, for Latin-script targets, when the word is in the LCB English word list and
    fastText scores it as more English than target-language (word-level confusion);
  - tokens without letters are neutral.
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from functools import cache

import numpy as np
import torch
from pydantic import BaseModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from mcs.common import chat_prompt, record_routing, router_bias
from mcs.lcb.metrics import MIN_TOKENS, NON_LATIN, english_words, langid, lid_model, normalize, tokenize
from mcs.models import ModelSpec


class Trace(BaseModel):
    prompt: str
    text: str
    token_ids: list[int]
    pieces: list[str]  # decoded text of each generated token (concatenation == text)
    langs: list[str | None]  # language of each token (None: no letters)
    experts: list[list[list[int]]] | None  # [token][layer][k] expert indices (None for dense models)
    weights: list[list[list[float]]] | None  # [token][layer][k] routing weights


def parse_experts(spec_text: str) -> dict[int, list[int]]:
    """Parse "20-23: 4, 7; 12: 3" into {20: [4, 7], 21: [4, 7], 22: [4, 7], 23: [4, 7], 12: [3]}."""
    out: dict[int, list[int]] = {}
    for part in spec_text.replace("\n", ";").split(";"):
        if not part.strip():
            continue
        if ":" not in part:
            raise ValueError(f"expected 'layers: experts', got {part.strip()!r}")
        lhs, rhs = part.split(":", 1)
        experts = [int(e) for e in re.split(r"[,\s]+", rhs.strip()) if e]
        for rng in re.split(r"[,\s]+", lhs.strip()):
            a, _, b = rng.partition("-")
            for layer in range(int(a), int(b or a) + 1):
                out[layer] = sorted(set(out.get(layer, []) + experts))
    return out


def format_experts(experts: dict[int, list[int]]) -> str:
    return "; ".join(f"{layer}: {', '.join(map(str, es))}" for layer, es in sorted(experts.items()))


def bias_tensors(spec: ModelSpec, experts: dict[int, list[int]], value: float) -> dict[int, torch.Tensor]:
    n = spec.n_experts or 0
    out = {}
    for layer, es in experts.items():
        if any(not 0 <= e < n for e in es):
            raise ValueError(f"expert index out of range 0..{n - 1} in layer {layer}")
        b = torch.zeros(n)
        b[es] = value
        out[layer] = b
    return out


def _pieces(tok: PreTrainedTokenizerBase, ids: list[int]) -> list[str]:
    """Decoded text added by each token (multi-byte characters go to the token that completes them)."""
    out, prev = [], ""
    for j in range(len(ids)):
        cur = tok.decode(ids[: j + 1], skip_special_tokens=True)
        if cur.startswith(prev) and not cur.endswith("�"):
            out.append(cur[len(prev) :])
            prev = cur
        else:
            out.append("")
    if prev != tok.decode(ids, skip_special_tokens=True):  # flush any trailing partial character
        out[-1] += tok.decode(ids, skip_special_tokens=True)[len(prev) :]
    return out


@torch.no_grad()
def generate_traced(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    spec: ModelSpec,
    user_prompt: str,
    target: str,
    *,
    use_chat: bool = True,
    max_new_tokens: int = 80,
    temperature: float = 0.0,
    top_p: float = 0.75,
    seed: int = 0,
    bias: dict[int, torch.Tensor] | None = None,
) -> Trace:
    text_in = chat_prompt(tok, user_prompt) if use_chat else user_prompt
    enc = tok(text_in, return_tensors="pt", add_special_tokens=not use_chat).to(model.device)
    kwargs: dict = {"do_sample": False}
    if temperature > 0:
        torch.manual_seed(seed)
        kwargs = {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": 0}
    is_moe = spec.kind == "moe"
    with record_routing(model, spec) if is_moe else nullcontext() as store, router_bias(model, spec, bias) if bias else nullcontext():
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **kwargs)
    ids = gen[0, enc["input_ids"].shape[1] :].tolist()
    if tok.eos_token_id in ids:
        ids = ids[: ids.index(tok.eos_token_id)]
    pieces = _pieces(tok, ids)
    experts = weights = None
    if is_moe and store is not None:
        experts, weights = [], []
        for j in range(len(ids)):  # forward call j produced token j; call 0 is the prompt (take its last row)
            experts.append([layer[j][0][-1].tolist() for layer in store])
            weights.append([layer[j][1][-1].tolist() for layer in store])
    return Trace(
        prompt=text_in, text="".join(pieces), token_ids=ids, pieces=pieces,
        langs=token_languages(pieces, target), experts=experts, weights=weights,
    )  # fmt: skip


SCRIPTS: list[tuple[str, re.Pattern[str]]] = [
    ("ja", re.compile(r"[぀-ヿ]")),
    ("ko", re.compile(r"[가-힯ᄀ-ᇿ]")),
    ("han", re.compile(r"[㐀-鿿豈-﫿]")),
    ("ru", re.compile(r"[Ѐ-ӿ]")),
    ("ar", re.compile(r"[؀-ۿ]")),
    ("hi", re.compile(r"[ऀ-ॿ]")),
    ("latin", re.compile(r"[A-Za-zÀ-ɏḀ-ỿ]")),
]


def script_of(piece: str) -> str | None:
    for name, pat in SCRIPTS:
        if pat.search(piece):
            return name
    return None


@cache
def _en_vs(word: str, target: str) -> bool:
    """True if fastText gives the single word more English than target-language probability."""
    preds = {lab.removeprefix("__label__"): p for p, lab in lid_model().f.predict(word, 176, 0.0, "replace")}
    return preds.get("en", 0.0) > preds.get(target, 0.0)


def token_languages(pieces: list[str], target: str) -> list[str | None]:
    text = "".join(pieces)
    # line label for every character offset (LCB line-level detector; lines under 5 tokens get none)
    line_label: list[str | None] = []
    for line in text.split("\n"):
        norm = normalize(line)
        lab = langid(norm) if len(tokenize(norm, target)) >= MIN_TOKENS else None
        line_label += [lab] * (len(line) + 1)
    # word (whitespace-delimited) containing every character offset
    word_at: list[str] = []
    for m in re.finditer(r"\S+|\s+", text):
        word_at += [m.group()] * len(m.group())
    out: list[str | None] = []
    pos = 0
    for piece in pieces:
        script = script_of(piece)
        lab = line_label[pos] if pos < len(line_label) else None
        if script is None:
            out.append(None)
        elif lab is not None and lab != target and lab != "unknown":
            out.append(lab)
        elif script == "han":
            out.append("ja" if target == "ja" else "zh")
        elif script != "latin":
            out.append(script)
        elif target in NON_LATIN:
            out.append("en")
        else:
            word = re.sub(r"[^\w'-]", "", word_at[pos] if pos < len(word_at) else piece).lower()
            out.append("en" if target != "en" and word in english_words() and _en_vs(word, target) else target)
        pos += len(piece)
    return out


def routing_matrix(trace: Trace, n_experts: int, token: int | None) -> np.ndarray:
    """layers x experts routing weights for one generated token, or the mean over all of them."""
    assert trace.experts is not None and trace.weights is not None
    n_layers = len(trace.experts[0]) if trace.experts else 0
    idx = range(len(trace.experts)) if token is None else [token]
    m = np.zeros((n_layers, n_experts))
    for j in idx:
        for layer, (es, ws) in enumerate(zip(trace.experts[j], trace.weights[j])):
            m[layer, es] += ws
    return m / max(len(idx), 1)
