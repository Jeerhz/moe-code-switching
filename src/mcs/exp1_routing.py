"""Experiment 1: do experts specialise by language?

We run the same 200 NTREX news sentences in six languages through the model (parallel text, so
the content is held fixed and only the language changes) and record which 8 of the 32 experts
the router picks for every token at every layer.
"""

from __future__ import annotations

import itertools

import matplotlib.pyplot as plt
import numpy as np
import torch
from pydantic import BaseModel

from mcs.common import LANGS, layers, load_model, model_arg, ntrex, out_dir, record_topk, save_json
from mcs.models import ModelSpec

N_SENT = 200


class RoutingResult(BaseModel):
    model: str
    n_sentences: int
    n_tokens: dict[str, int]
    usage: dict[str, list[list[float]]]  # lang -> layer -> expert share of top-k slots
    mean_pairwise_jsd: list[float]  # per layer, over all language pairs
    split_half_jsd: list[float]  # per layer, same language (English) two halves: noise floor
    jsd_vs_english: dict[str, list[float]]
    n_selective_experts: list[int]  # per layer: experts with usage >= 2x their cross-language mean for some language
    top_selective: dict[str, list[list[int]]]  # lang -> layer -> experts sorted by selectivity vs English


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


@torch.no_grad()
def counts_for(model, tok, spec: ModelSpec, sentences: list[str]) -> tuple[np.ndarray, int]:
    n_layers = len(layers(model))
    n_exp = spec.n_experts or 0
    counts = np.zeros((n_layers, n_exp))
    n_tok = 0
    with record_topk(model, spec) as store:
        for s in sentences:
            enc = tok(s, return_tensors="pt").to(model.device)
            model(**enc)
            n_tok += enc["input_ids"].shape[1]
    for layer in range(n_layers):
        if store[layer]:
            idx = torch.cat(store[layer]).flatten().numpy()
            counts[layer] += np.bincount(idx, minlength=n_exp)
    return counts, n_tok


def main() -> None:
    spec = model_arg()
    model, tok = load_model(spec)
    res_dir = out_dir(spec)
    usage: dict[str, np.ndarray] = {}
    n_tokens: dict[str, int] = {}
    for lang in LANGS:
        c, n = counts_for(model, tok, spec, ntrex(lang, N_SENT))
        usage[lang] = c / np.maximum(c.sum(axis=1, keepdims=True), 1)
        n_tokens[lang] = n
        print(lang, n, "tokens")
    half_a, _ = counts_for(model, tok, spec, ntrex("en", N_SENT // 2))
    half_b, _ = counts_for(model, tok, spec, ntrex("en", N_SENT // 2, offset=N_SENT // 2))
    half_a /= np.maximum(half_a.sum(axis=1, keepdims=True), 1)
    half_b /= np.maximum(half_b.sum(axis=1, keepdims=True), 1)

    n_layers = len(layers(model))
    langs = list(LANGS)
    pair_jsd = [
        float(np.mean([jsd(usage[a][l], usage[b][l]) for a, b in itertools.combinations(langs, 2)])) for l in range(n_layers)
    ]
    split = [jsd(half_a[l], half_b[l]) for l in range(n_layers)]
    vs_en = {lang: [jsd(usage[lang][l], usage["en"][l]) for l in range(n_layers)] for lang in langs if lang != "en"}
    stack = np.stack([usage[lang] for lang in langs])  # lang, layer, expert
    mean_use = stack.mean(axis=0)
    selectivity = stack / np.maximum(mean_use, 1e-9)  # lang, layer, expert
    n_sel = [int(np.sum(selectivity[:, l, :].max(axis=0) >= 2.0)) for l in range(n_layers)]
    top_sel = {
        lang: [list(map(int, np.argsort(-(usage[lang][l] / np.maximum(usage["en"][l], 1e-4))))) for l in range(n_layers)]
        for lang in langs
        if lang != "en"
    }

    res = RoutingResult(
        model=spec.name,
        n_sentences=N_SENT,
        n_tokens=n_tokens,
        usage={k: v.tolist() for k, v in usage.items()},
        mean_pairwise_jsd=pair_jsd,
        split_half_jsd=split,
        jsd_vs_english=vs_en,
        n_selective_experts=n_sel,
        top_selective=top_sel,
    )
    save_json(spec, "exp1_routing.json", res.model_dump())

    # Figure 1: divergence per layer
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(range(n_layers), pair_jsd, "o-", label="mean over language pairs")
    for lang, v in vs_en.items():
        ax.plot(range(n_layers), v, lw=0.8, alpha=0.6, label=f"{lang} vs en")
    ax.plot(range(n_layers), split, "k--", label="en vs en (two halves): noise floor")
    ax.set_xlabel("layer")
    ax.set_ylabel("Jensen-Shannon divergence (bits)")
    ax.set_title(f"{spec.name}: how differently languages use the {spec.n_experts} experts")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(res_dir / "exp1_jsd_per_layer.png", dpi=150)

    # Figure 2: log2 selectivity heatmaps
    fig, axes = plt.subplots(1, len(langs), figsize=(3 * len(langs), 4.2), sharey=True)
    for ax, lang, sel in zip(axes, langs, selectivity):
        im = ax.imshow(np.log2(np.maximum(sel, 1 / 16)), aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
        ax.set_title(LANGS[lang].name)
        ax.set_xlabel("expert")
    axes[0].set_ylabel("layer")
    fig.colorbar(im, ax=axes, label="log2(usage / mean usage across languages)", shrink=0.8)
    fig.savefig(res_dir / "exp1_selectivity_heatmap.png", dpi=150, bbox_inches="tight")
    print("pairwise JSD per layer:", [round(x, 3) for x in pair_jsd])
    print("noise floor:", [round(x, 3) for x in split])
    print("selective experts per layer:", n_sel)


if __name__ == "__main__":
    main()
