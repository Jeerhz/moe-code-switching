"""Experiment 4: is code-switching more frequent in MoE models than in a comparable dense model?

Same prompts for every model (identical sources, so comparisons are paired):
  - translation: English -> L
  - confusion:   English context, English instruction, answer requested in L
Default comparison inside one family (Granite 3.0, same tokenizer and data recipe):
  granite-moe-1b (1.3B total / 0.4B active), granite-dense-2b (2.5B), granite-moe-3b (3.3B / 0.8B).
The dense model sits between the two MoE models in total parameters, which brackets the size
confound; active parameters and training tokens still differ (see README).

Run:  uv run python -m mcs.exp4_moe_vs_dense --models granite-moe-1b,granite-dense-2b,granite-moe-3b
"""

from __future__ import annotations

import argparse
import gc
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from mcs.common import LANGS, RESULTS, bootstrap_diff, generate, load_json, load_model, ntrex, out_dir, save_json
from mcs.langscore import METRICS, OutputScore, score, summarise
from mcs.models import MODELS
from mcs.prompts import confusion_prompts, translation_prompts

TARGETS = ["fr", "de", "es", "ja", "zh"]
N_PROMPTS = 60
OFFSET = 1100
TASKS = {"translation": translation_prompts, "confusion": confusion_prompts}


def leak_metric(tgt: str) -> str:
    return "latin_share" if tgt in ("ja", "zh") else "english_word_share"


def run_model(name: str, rerun: bool) -> dict:
    spec = MODELS[name]
    if not rerun and (out_dir(spec) / "exp4_outputs.json").exists():
        print(name, "using saved outputs")
        return load_json(spec, "exp4_outputs.json")
    model, tok = load_model(spec)
    src = ntrex("en", N_PROMPTS, offset=OFFSET)
    out: dict = {"model": name, "spec": spec.model_dump(), "tasks": {}}
    for task, make in TASKS.items():
        out["tasks"][task] = {}
        for tgt in TARGETS:
            cond, _ = summarise(f"{name} {task} {tgt}", generate(model, tok, make(tok, src, tgt)), tgt)
            out["tasks"][task][tgt] = cond.model_dump()
            print(name, task, tgt, f"in_target={cond.in_target_rate:.2f} cs={cond.code_switch_rate:.2f}")
    save_json(spec, "exp4_outputs.json", out)
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return out


def scores(run: dict, task: str, tgt: str) -> list[OutputScore]:
    return [score(o, tgt) for o in run["tasks"][task][tgt]["outputs"]]


def compare(runs: dict[str, dict], dense: str) -> dict:
    """Paired bootstrap of (MoE - dense) for each MoE model, task, language and metric."""
    out: dict = {}
    for name, run in runs.items():
        if name == dense:
            continue
        out[name] = {}
        for task in TASKS:
            out[name][task] = {}
            for tgt in TARGETS:
                a, b = scores(runs[dense], task, tgt), scores(run, task, tgt)
                cell = {}
                for m in METRICS:
                    d, lo, hi = bootstrap_diff([float(getattr(s, m)) for s in a], [float(getattr(s, m)) for s in b])
                    cell[m] = {"moe_minus_dense": d, "ci_lo": lo, "ci_hi": hi}
                out[name][task][tgt] = cell
    return out


def plot(runs: dict[str, dict]) -> None:
    names = list(runs)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    width = 0.8 / len(names)
    panels = [
        ("confusion", "in_target_rate", "answers in requested language\n(confusion prompts)"),
        ("confusion", "code_switch_rate", "outputs with a segment in another language\n(confusion prompts)"),
        ("translation", None, "English leaking into translations\n(English-only words; Latin chars for ja/zh)"),
    ]
    for ax, (task, field, title) in zip(axes, panels):
        for i, name in enumerate(names):
            vals = []
            for tgt in TARGETS:
                c = runs[name]["tasks"][task][tgt]
                vals.append(c[field] if field else c["mean_" + leak_metric(tgt)])
            kind = runs[name]["spec"]["kind"]
            ax.bar(np.arange(len(TARGETS)) + (i - (len(names) - 1) / 2) * width, vals, width, label=f"{name} ({kind})", hatch="" if kind == "moe" else "//")
        ax.set_xticks(range(len(TARGETS)), TARGETS)
        ax.set_title(title, fontsize=9)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "exp4_moe_vs_dense.png", dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="granite-moe-1b,granite-dense-2b,granite-moe-3b")
    parser.add_argument("--dense", default="granite-dense-2b")
    parser.add_argument("--rerun", action="store_true", help="regenerate even if saved outputs exist")
    args = parser.parse_args()
    runs = {name: run_model(name, args.rerun) for name in args.models.split(",")}
    comparison = compare(runs, args.dense)
    summary = {
        name: {
            task: {tgt: {k: v for k, v in c.items() if k != "outputs"} for tgt, c in run["tasks"][task].items()} for task in TASKS
        }
        for name, run in runs.items()
    }
    (RESULTS / "exp4_moe_vs_dense.json").write_text(
        json.dumps({"summary": summary, "moe_minus_dense": comparison, "n_prompts": N_PROMPTS}, indent=2),
        encoding="utf-8",
    )
    plot(runs)


if __name__ == "__main__":
    main()
