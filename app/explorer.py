"""MoE Language Explorer v0 (Gradio). Launch with:  uv run python app/explorer.py

Type a prompt, pick a model and the language the answer should be in, and generate. The answer is
shown token by token, coloured by detected language (green: target language, red: English, orange:
another language). For MoE models, a heatmap shows the routing weights (layers x experts) for one
generated token or averaged over the answer. Set experts to mask (router logit -inf) or boost
(+bias) in chosen layers and the answer is regenerated with the intervention, next to the
unmodified one. Runs on Apple MPS or CPU. Core logic: src/mcs/explorer.py.
"""

from __future__ import annotations

import gc
import json
import math

import gradio as gr
import torch
from matplotlib.figure import Figure
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from mcs.common import RESULTS, load_model
from mcs.explorer import Trace, bias_tensors, format_experts, generate_traced, parse_experts, routing_matrix
from mcs.lcb.data import LANG_NAMES
from mcs.lcb.metrics import score_response
from mcs.models import DEFAULT_MOE, MODELS, ModelSpec

COLORS = {"target": "#2e9d4f", "English": "#d9473b", "other": "#f0a030"}
_loaded: dict[str, tuple[PreTrainedModel, PreTrainedTokenizerBase]] = {}


def get_model(name: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Keep one model in memory at a time (16 GB laptops)."""
    if name not in _loaded:
        _loaded.clear()
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        _loaded[name] = load_model(MODELS[name])
    return _loaded[name]


def highlighted(trace: Trace, target: str) -> list[tuple[str, str | None]]:
    def cat(lang: str | None) -> str | None:
        if lang is None:
            return None
        return "target" if lang == target else "English" if lang == "en" else "other"

    return [(p, cat(lang)) for p, lang in zip(trace.pieces, trace.langs) if p]


def summary(trace: Trace, target: str) -> str:
    s = score_response(trace.text, target)
    langs = [lang for lang in trace.langs if lang is not None]
    off = sum(lang != target for lang in langs)
    verdict = "no scorable line (< 5 tokens)" if not s.scored else "line-level error" if s.line_error else "word-level error" if s.word_error else "pass"
    others = sorted({lang for lang in langs if lang != target})
    return (
        f"**LCB check:** {verdict} · line labels: {', '.join(s.line_langs) or '–'}"
        + (f" · off-language words: {', '.join(s.off_words[:8])}" if s.off_words else "")
        + f"\n\n**Tokens:** {len(trace.token_ids)} · off-target tokens: {off}/{len(langs)}"
        + (f" ({', '.join(others)})" if others else "")
    )


def heatmap(spec: ModelSpec, traces: list[tuple[str, Trace]], token: int, marked: dict[int, list[int]]) -> Figure | None:
    traces = [(t, tr) for t, tr in traces if tr.experts]
    if spec.kind != "moe" or not traces:
        return None
    n = spec.n_experts or 0
    fig = Figure(figsize=(6.5 * len(traces), 5))  # no pyplot: thread-safe, no GUI backend
    axes = fig.subplots(1, len(traces), squeeze=False)
    for ax, (title, tr) in zip(axes[0], traces):
        j = None if token < 0 else min(token, len(tr.experts or []) - 1)
        m = routing_matrix(tr, n, j)
        im = ax.imshow(m, aspect="auto", cmap="viridis", origin="lower", vmin=0)
        for layer, es in marked.items():
            ax.scatter(es, [layer] * len(es), marker="s", s=40, facecolors="none", edgecolors="red", linewidths=1.2)
        which = "mean over the answer" if j is None else f"token {j}: {tr.pieces[j]!r}"
        ax.set_title(f"{title}\n{which}", fontsize=9)
        ax.set_xlabel("expert")
        ax.set_ylabel("layer")
        fig.colorbar(im, ax=ax, fraction=0.046, label="routing weight")
    fig.tight_layout()
    return fig


def fill_selective(model_name: str, target: str, n_layers: int, k: int) -> str:
    """Language-selective experts from experiment 1 (layers where target and English routing diverge most)."""
    spec = MODELS[model_name]
    path = RESULTS / spec.name / "exp1_routing.json"
    if not path.exists():
        raise gr.Error(f"no exp1 results for {model_name}: run `uv run python -m mcs.exp1_routing --model {model_name}`")
    r = json.loads(path.read_text(encoding="utf-8"))
    if target not in r["jsd_vs_english"]:
        raise gr.Error(f"exp1 has no routing statistics for {target}; available: {', '.join(r['jsd_vs_english'])}")
    jsd = r["jsd_vs_english"][target]
    layers = sorted(sorted(range(len(jsd)), key=lambda i: -jsd[i])[: int(n_layers)])
    return format_experts({layer: r["top_selective"][target][layer][: int(k)] for layer in layers})


def run(
    model_name: str, prompt: str, target: str, use_chat: bool, max_new: int, temperature: float, seed: int,
    experts_text: str, mask: bool, bias_value: float,
) -> tuple:  # fmt: skip
    spec = MODELS[model_name]
    if not prompt.strip():
        raise gr.Error("type a prompt")
    try:
        experts = parse_experts(experts_text) if spec.kind == "moe" else {}
        bias = bias_tensors(spec, experts, -math.inf if mask else float(bias_value)) if experts else None
    except ValueError as e:
        raise gr.Error(str(e)) from e
    model, tok = get_model(model_name)
    kw = {"use_chat": use_chat, "max_new_tokens": int(max_new), "temperature": float(temperature), "seed": int(seed)}
    base = generate_traced(model, tok, spec, prompt, target, **kw)
    alt = generate_traced(model, tok, spec, prompt, target, bias=bias, **kw) if bias else None
    action = "masked" if mask else f"bias {bias_value:+g}"
    alt_title = f"intervened ({action} on {sum(map(len, experts.values()))} experts)" if alt else "intervened"
    marked = {str(layer): es for layer, es in experts.items()}  # JSON keys must be strings
    state = {"base": base.model_dump(), "alt": alt.model_dump() if alt else None, "model": model_name, "marked": marked}
    traces = [("unmodified", base)] + ([(alt_title, alt)] if alt else [])
    note = "" if spec.kind == "moe" else "\n\n_Dense model: no routing to show or intervene on._"
    return (
        highlighted(base, target),
        summary(base, target) + note,
        highlighted(alt, target) if alt else [],
        summary(alt, target) if alt else "_No intervention set: enter experts below (e.g. `20-23: 4, 7`)._",
        gr.update(maximum=max(len(base.token_ids) - 1, 0), value=-1),
        heatmap(spec, traces, -1, experts),
        state,
        {"target": target, "settings": kw, "action": action, **state},
    )


def replot(state: dict | None, token: int) -> Figure | None:
    if not state:
        return None
    spec = MODELS[state["model"]]
    traces = [("unmodified", Trace(**state["base"]))]
    if state["alt"]:
        traces.append(("intervened", Trace(**state["alt"])))
    return heatmap(spec, traces, int(token), {int(k): v for k, v in state["marked"].items()})


def build() -> gr.Blocks:
    with gr.Blocks(title="MoE Language Explorer") as demo:
        gr.Markdown("# MoE Language Explorer (v0)\nWhere does a mixture-of-experts model decide the language of its answer?")
        with gr.Row():
            with gr.Column(scale=3):
                prompt = gr.Textbox(label="Prompt", lines=4, value="Reply in French. Explain why the sky is blue in three sentences.")
            with gr.Column(scale=2):
                model_name = gr.Dropdown(sorted(MODELS), value=DEFAULT_MOE, label="Model")
                target = gr.Dropdown([(f"{n} ({c})", c) for c, n in LANG_NAMES.items()], value="fr", label="Target language")
                use_chat = gr.Checkbox(value=True, label="Apply chat template")
        with gr.Accordion("Decoding", open=False):
            with gr.Row():
                max_new = gr.Slider(8, 200, value=80, step=1, label="Max new tokens")
                temperature = gr.Slider(0, 1.5, value=0, step=0.05, label="Temperature (0 = greedy; top-p 0.75)")
                seed = gr.Number(value=0, precision=0, label="Seed")
        with gr.Accordion("Intervention (MoE only)", open=True):
            experts_text = gr.Textbox(label="Experts: 'layers: experts; ...' e.g. '20-23: 4, 7; 12: 3'", value="")
            with gr.Row():
                mask = gr.Checkbox(value=True, label="Mask (remove from top-k)")
                bias_value = gr.Slider(-10, 10, value=4, step=0.5, label="Router bias if not masking (+ boosts, − suppresses)")
            with gr.Row():
                n_layers = gr.Slider(1, 24, value=8, step=1, label="Selective experts: layers")
                k = gr.Slider(1, 8, value=2, step=1, label="experts per layer")
                fill = gr.Button("Fill with target-language-selective experts (exp 1)")
        go = gr.Button("Generate", variant="primary")
        with gr.Row():
            with gr.Column():
                out_base = gr.HighlightedText(label="Unmodified", color_map=COLORS, show_legend=True, show_inline_category=False)
                sum_base = gr.Markdown()
            with gr.Column():
                out_alt = gr.HighlightedText(label="Intervened", color_map=COLORS, show_legend=True, show_inline_category=False)
                sum_alt = gr.Markdown()
        token = gr.Slider(-1, 80, value=-1, step=1, label="Token for the routing heatmap (−1 = mean over the answer)")
        plot = gr.Plot(label="Routing (red squares: intervened experts)")
        with gr.Accordion("Trace (JSON export)", open=False):
            trace_json = gr.JSON()
        state = gr.State(None)

        fill.click(fill_selective, [model_name, target, n_layers, k], experts_text, api_name="fill_selective")
        go.click(
            run,
            [model_name, prompt, target, use_chat, max_new, temperature, seed, experts_text, mask, bias_value],
            [out_base, sum_base, out_alt, sum_alt, token, plot, state, trace_json],
            api_name="generate",
        )
        token.release(replot, [state, token], plot, api_name=False)
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", show_error=True)
