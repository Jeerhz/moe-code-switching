"""Experiment 2: at which layer does the model "know" the output language?

For English -> L translation prompts we let the model write its translation (greedy), then
re-run prompt + translation and read every layer's residual stream through the final norm and
the unembedding ("logit lens"). At each position that predicts a translation token we measure
how much probability goes to tokens typical of the target language and to tokens typical of
English. Token-language association comes from token counts on the full NTREX corpus.
"""

from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from pydantic import BaseModel

from mcs.common import LANGS, chat_prompt, generate, layers, load_model, model_arg, ntrex, out_dir, save_json

TARGETS = ["fr", "de", "es", "ja", "zh"]
N_PROMPTS = 40
OFFSET = 500  # sentences not used in experiment 1
PURITY = 0.9
MIN_COUNT = 5


class LensResult(BaseModel):
    model: str
    n_prompts: int
    vocab_sizes: dict[str, int]
    target_mass: dict[str, list[float]]  # target lang -> per layer mean prob on target-language tokens
    english_mass: dict[str, list[float]]
    peak_english_layer: dict[str, int]
    decision_layer: dict[str, int | None]


def language_vocab(tok) -> dict[str, set[int]]:
    counts: dict[str, Counter[int]] = {}
    for lang in LANGS:
        c: Counter[int] = Counter()
        for line in ntrex(lang):
            c.update(tok(line, add_special_tokens=False)["input_ids"])
        counts[lang] = c
    totals = {k: sum(v.values()) for k, v in counts.items()}
    vocab: dict[str, set[int]] = {k: set() for k in LANGS}
    all_ids = set().union(*[set(c) for c in counts.values()])
    for t in all_ids:
        rel = {k: counts[k][t] / totals[k] for k in LANGS}
        s = sum(rel.values())
        best = max(rel, key=rel.__getitem__)
        if counts[best][t] >= MIN_COUNT and rel[best] / s >= PURITY:
            vocab[best].add(t)
    return vocab


@torch.no_grad()
def lens_masses(model, tok, prompt: str, completion: str, ids: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    p_ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    c_ids = tok(completion, return_tensors="pt", add_special_tokens=False)["input_ids"]
    full = torch.cat([p_ids, c_ids], dim=1).to(model.device)
    start, end = p_ids.shape[1] - 1, full.shape[1] - 1  # positions predicting completion tokens
    captured: list[torch.Tensor] = []
    hooks = [
        layer.register_forward_hook(lambda _m, _i, out: captured.append(out[0] if isinstance(out, tuple) else out))
        for layer in layers(model)
    ]
    try:
        model(input_ids=full)
    finally:
        for h in hooks:
            h.remove()
    out: dict[str, np.ndarray] = {k: np.zeros(len(captured)) for k in ids}
    for l, h in enumerate(captured):
        h = h.reshape(-1, h.shape[-1])[start:end]
        logits = model.lm_head(model.model.norm(h)).float() / getattr(model.config, "logits_scaling", 1.0)
        probs = torch.softmax(logits, dim=-1)
        # Early layers mostly "echo" the current input token (tied embeddings). Remove that
        # token's probability so the curve measures prediction, not copying of the input.
        cur = full[0, start:end]
        probs[torch.arange(probs.shape[0], device=probs.device), cur] = 0.0
        for k, v in ids.items():
            out[k][l] = probs[:, v].sum(dim=-1).mean().item()
    return out


def main() -> None:
    spec = model_arg()
    model, tok = load_model(spec)
    vocab = language_vocab(tok)
    print({k: len(v) for k, v in vocab.items()})
    src = ntrex("en", N_PROMPTS, offset=OFFSET)
    n_layers = len(layers(model))
    tmass: dict[str, list[float]] = {}
    emass: dict[str, list[float]] = {}
    first: dict[str, int | None] = {}
    for tgt in TARGETS:
        prompts = [chat_prompt(tok, f"Translate into {LANGS[tgt].name}:\n{s}") for s in src]
        outs = generate(model, tok, prompts, max_new_tokens=60)
        ids = {
            "target": torch.tensor(sorted(vocab[tgt]), device=model.device),
            "english": torch.tensor(sorted(vocab["en"]), device=model.device),
        }
        acc = {"target": np.zeros(n_layers), "english": np.zeros(n_layers)}
        for p, o in zip(prompts, outs):
            if not o:
                continue
            m = lens_masses(model, tok, p, o, ids)
            for k in acc:
                acc[k] += m[k] / len(prompts)
        tmass[tgt] = acc["target"].tolist()
        emass[tgt] = acc["english"].tolist()
        # decision layer: first layer from which target-language mass stays above English mass
        stays = [l for l in range(n_layers) if all(acc["target"][j] > acc["english"][j] for j in range(l, n_layers))]
        first[tgt] = stays[0] if stays else None
        print(tgt, "target", np.round(acc["target"], 3).tolist())
        print(tgt, "english", np.round(acc["english"], 3).tolist())

    save_json(
        spec,
        "exp2_logit_lens.json",
        LensResult(
            model=spec.name,
            n_prompts=N_PROMPTS,
            vocab_sizes={k: len(v) for k, v in vocab.items()},
            target_mass=tmass,
            english_mass=emass,
            decision_layer=first,
            peak_english_layer={k: int(np.argmax(v)) for k, v in emass.items()},
        ).model_dump(),
    )
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(3.2 * len(TARGETS), 3.2), sharey=True)
    for ax, tgt in zip(axes, TARGETS):
        ax.plot(tmass[tgt], label=f"{LANGS[tgt].name} tokens")
        ax.plot(emass[tgt], label="English tokens")
        ax.set_title(f"en -> {tgt}")
        ax.set_xlabel("layer")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("logit-lens probability mass")
    fig.tight_layout()
    fig.savefig(out_dir(spec) / "exp2_logit_lens.png", dpi=150)


if __name__ == "__main__":
    main()
