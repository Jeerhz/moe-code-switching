"""Model registry. Every experiment takes a model name from MODELS, so models are swappable.

Router access is described by `router_path` (attribute path from a decoder layer to its router
module) and `router_softmax` (how the routing weights are computed from the router logits).
In transformers >= 5, GraniteMoe, OLMoE, Qwen2-MoE and Qwen3-MoE routers all return
`(router_logits, weights, top_k_index)` and own a `weight` matrix and a `top_k` attribute,
which is what `mcs.common` relies on. Only the Granite models have been run so far; the
other entries are for the GPU scale-up and are untested.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ModelSpec(BaseModel):
    name: str
    hf_id: str
    tokenizer_id: str | None = None  # load the tokenizer from another repo (identical vocabulary)
    kind: Literal["moe", "dense"]
    family: str  # models in the same family share tokenizer and (mostly) training data
    total_params_b: float
    active_params_b: float
    n_experts: int | None = None
    top_k: int | None = None
    router_path: str | None = None  # e.g. "block_sparse_moe.router" or "mlp.gate"
    router_softmax: Literal["over_topk", "over_all"] | None = None
    shared_experts: bool = False
    tested: bool = False
    notes: str = ""


MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in [
        ModelSpec(
            name="granite-moe-1b",
            hf_id="ibm-granite/granite-3.0-1b-a400m-instruct",
            kind="moe",
            family="granite-3.0",
            total_params_b=1.3,
            active_params_b=0.4,
            n_experts=32,
            top_k=8,
            router_path="block_sparse_moe.router",
            router_softmax="over_topk",
            tested=True,
        ),
        ModelSpec(
            name="granite-moe-3b",
            hf_id="ibm-granite/granite-3.0-3b-a800m-instruct",
            # this repo ships only vocab.json/merges.txt, which transformers 5 fails to convert;
            # the 1B repo has the same vocabulary and chat template in tokenizer.json
            tokenizer_id="ibm-granite/granite-3.0-1b-a400m-instruct",
            kind="moe",
            family="granite-3.0",
            total_params_b=3.3,
            active_params_b=0.8,
            n_experts=40,
            top_k=8,
            router_path="block_sparse_moe.router",
            router_softmax="over_topk",
            tested=True,
        ),
        ModelSpec(
            name="granite-dense-2b",
            hf_id="ibm-granite/granite-3.0-2b-instruct",
            kind="dense",
            family="granite-3.0",
            total_params_b=2.5,
            active_params_b=2.5,
            tested=True,
        ),
        # --- GPU scale-up (untested here) ---
        ModelSpec(
            name="olmoe-1b-7b",
            hf_id="allenai/OLMoE-1B-7B-0125-Instruct",
            kind="moe",
            family="olmo",
            total_params_b=6.9,
            active_params_b=1.3,
            n_experts=64,
            top_k=8,
            router_path="mlp.gate",
            router_softmax="over_all",
            notes="Dense counterpart: OLMo-2 1B/7B (same group, different data mix).",
        ),
        ModelSpec(
            name="olmo2-1b",
            hf_id="allenai/OLMo-2-0425-1B-Instruct",
            kind="dense",
            family="olmo",
            total_params_b=1.5,
            active_params_b=1.5,
        ),
        ModelSpec(
            name="qwen3-moe-30b-a3b",
            hf_id="Qwen/Qwen3-30B-A3B",
            kind="moe",
            family="qwen3",
            total_params_b=30.5,
            active_params_b=3.3,
            n_experts=128,
            top_k=8,
            router_path="mlp.gate",
            router_softmax="over_all",
            notes="Dense counterparts: Qwen3-4B (active-matched) and Qwen3-32B (total-matched).",
        ),
        ModelSpec(
            name="qwen3-4b",
            hf_id="Qwen/Qwen3-4B",
            kind="dense",
            family="qwen3",
            total_params_b=4.0,
            active_params_b=4.0,
        ),
    ]
}

DEFAULT_MOE = "granite-moe-1b"
