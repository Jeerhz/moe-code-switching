"""Figure for experiment 3: effect of removing / boosting language-selective experts."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from mcs.common import LANGS, load_json, model_arg, out_dir


def main() -> None:
    spec = model_arg()
    r = load_json(spec, "exp3_causal.json")["results"]
    targets = list(r)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    # (a) ablation: share of English inserted into the output
    ax = axes[0]
    width = 0.25
    for i, tgt in enumerate(targets):
        metric = "mean_latin_share" if tgt in ("ja", "zh") else "mean_english_word_share"
        conds = r[tgt]["ablation"]["conditions"]
        base = conds[0][metric]
        sel = conds[1][metric]
        rand = float(np.mean([c[metric] for c in conds[2:]]))
        ax.bar(i - width, base, width, color="0.7", label="baseline" if i == 0 else None)
        ax.bar(i, rand, width, color="tab:blue", label="random experts removed" if i == 0 else None)
        ax.bar(i + width, sel, width, color="tab:red", label="language-selective experts removed" if i == 0 else None)
    ax.set_xticks(range(len(targets)), [f"en -> {t}\n({'Latin chars' if t in ('ja', 'zh') else 'English-only words'})" for t in targets])
    ax.set_ylabel("share of output")
    ax.set_title("(a) Translation: English leaking into the output")
    ax.legend(fontsize=7)

    # (b) boost: answering in the requested language
    ax = axes[1]
    for i, tgt in enumerate(targets):
        b = r[tgt]["boost"]
        base = b["baseline"]["in_target_rate"]
        xs = [0.0] + [run["bias"] for run in b["runs"]]
        ax.plot(xs, [base] + [run["condition"]["in_target_rate"] for run in b["runs"]], "o-", label=f"{LANGS[tgt].name}: selective")
        ax.plot(xs, [base] + [run["random_control"]["condition"]["in_target_rate"] for run in b["runs"]], "x--", label=f"{LANGS[tgt].name}: random")
    ax.set_xlabel("router bias added to the chosen experts")
    ax.set_ylabel("answers in the requested language")
    ax.set_title("(b) 'Answer in L' prompts: boosting experts")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir(spec) / "exp3_causal.png", dpi=150)


if __name__ == "__main__":
    main()
