"""Experiment 3: are the language-selective experts causally involved in the output language?

(a) Ablation. While the model translates English -> L, we remove (router logit = -inf) the
    K experts that are most L-selective (vs English, from experiment 1) in the layers where
    L and English routing diverge most. Control: remove the same number of random experts in
    the same layers (3 seeds).
(b) Boost. On prompts that invite language confusion (English context, answer requested in L),
    we add a positive bias to the router logits of the same experts and check whether the model
    answers in L more often. Control: the same bias on random experts.

Requires experiment 1 to have been run for the same model.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from mcs.common import bootstrap_diff, generate, load_json, load_model, model_arg, ntrex, router_bias, save_json
from mcs.langscore import METRICS, OutputScore, summarise
from mcs.models import ModelSpec
from mcs.prompts import confusion_prompts, translation_prompts

N_LAYERS_SEL = 8
K_PER_LAYER = 2
N_PROMPTS = 60
OFFSET = 1000  # sentences not used in experiments 1 and 2
TARGETS = ["fr", "de", "ja"]
BOOSTS = [2.0, 4.0]
SEEDS = [0, 1, 2]


def chosen_experts(spec: ModelSpec, tgt: str) -> dict[int, list[int]]:
    r = load_json(spec, "exp1_routing.json")
    jsd = np.array(r["jsd_vs_english"][tgt])
    chosen = sorted(int(l) for l in np.argsort(-jsd)[:N_LAYERS_SEL])
    return {l: r["top_selective"][tgt][l][:K_PER_LAYER] for l in chosen}


def bias_for(spec: ModelSpec, experts: dict[int, list[int]], value: float) -> dict[int, torch.Tensor]:
    out = {}
    for l, es in experts.items():
        b = torch.zeros(spec.n_experts or 0)
        b[es] = value
        out[l] = b
    return out


def random_experts(spec: ModelSpec, experts: dict[int, list[int]], seed: int) -> dict[int, list[int]]:
    rng = random.Random(seed)
    n = spec.n_experts or 0
    return {l: rng.sample([e for e in range(n) if e not in es], len(es)) for l, es in experts.items()}


def effect(base: list[OutputScore], other: list[OutputScore], field: str) -> dict[str, float]:
    a = [float(getattr(s, field)) for s in base]
    b = [float(getattr(s, field)) for s in other]
    d, lo, hi = bootstrap_diff(a, b)
    return {"diff": d, "ci_lo": lo, "ci_hi": hi}


def main() -> None:
    spec = model_arg()
    model, tok = load_model(spec)
    src = ntrex("en", N_PROMPTS, offset=OFFSET)
    results: dict[str, dict] = {}
    for tgt in TARGETS:
        experts = chosen_experts(spec, tgt)
        print(tgt, "experts", experts)
        res: dict = {"experts": {str(k): v for k, v in experts.items()}}

        # (a) ablation on translation prompts
        tr = translation_prompts(tok, src, tgt)
        base_c, base_s = summarise("baseline", generate(model, tok, tr), tgt)
        with router_bias(model, spec, bias_for(spec, experts, float("-inf"))):
            abl_c, abl_s = summarise("remove language-selective experts", generate(model, tok, tr), tgt)
        rand = []
        for seed in SEEDS:
            with router_bias(model, spec, bias_for(spec, random_experts(spec, experts, seed), float("-inf"))):
                rand.append(summarise(f"remove random experts (seed {seed})", generate(model, tok, tr), tgt))
        rand_scores = [s for _, ss in rand for s in ss]
        res["ablation"] = {
            "conditions": [c.model_dump() for c in [base_c, abl_c] + [c for c, _ in rand]],
            "selective_minus_baseline": {m: effect(base_s, abl_s, m) for m in METRICS},
            "random_minus_baseline": {m: effect(base_s * len(SEEDS), rand_scores, m) for m in METRICS},
        }
        print(tgt, "ablation in_target", base_c.in_target_rate, abl_c.in_target_rate, [c.in_target_rate for c, _ in rand])

        # (b) boost on prompts that invite language confusion
        cf = confusion_prompts(tok, src, tgt)
        cb_c, cb_s = summarise("confusion baseline", generate(model, tok, cf), tgt)
        boosts = []
        for b in BOOSTS:
            with router_bias(model, spec, bias_for(spec, experts, b)):
                c, s = summarise(f"boost language-selective experts +{b}", generate(model, tok, cf), tgt)
            with router_bias(model, spec, bias_for(spec, random_experts(spec, experts, 0), b)):
                rc, rs = summarise(f"boost random experts +{b}", generate(model, tok, cf), tgt)
            boosts.append(
                {
                    "bias": b,
                    "condition": c.model_dump(),
                    "effect": {m: effect(cb_s, s, m) for m in METRICS},
                    "random_control": {"condition": rc.model_dump(), "effect": {m: effect(cb_s, rs, m) for m in METRICS}},
                }
            )
            print(tgt, "boost", b, cb_c.in_target_rate, c.in_target_rate, rc.in_target_rate)
        res["boost"] = {"baseline": cb_c.model_dump(), "runs": boosts}
        results[tgt] = res
        save_json(
            spec,
            "exp3_causal.json",
            {"model": spec.name, "n_prompts": N_PROMPTS, "k_per_layer": K_PER_LAYER, "n_layers": N_LAYERS_SEL, "results": results},
        )


if __name__ == "__main__":
    main()
