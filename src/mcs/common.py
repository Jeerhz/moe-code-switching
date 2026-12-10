"""Shared helpers: model loading, NTREX data, router recording and router interventions."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from mcs.models import DEFAULT_MOE, MODELS, ModelSpec

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


class Lang(BaseModel):
    code: str  # NTREX file code
    iso: str  # langid code
    name: str


LANGS: dict[str, Lang] = {
    "en": Lang(code="eng-US", iso="en", name="English"),
    "fr": Lang(code="fra", iso="fr", name="French"),
    "de": Lang(code="deu", iso="de", name="German"),
    "es": Lang(code="spa", iso="es", name="Spanish"),
    "ja": Lang(code="jpn", iso="ja", name="Japanese"),
    "zh": Lang(code="zho-CN", iso="zh", name="Chinese"),
}


def device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def model_arg(default: str = DEFAULT_MOE) -> ModelSpec:
    """Read `--model NAME` from the command line (names are the keys of mcs.models.MODELS)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=default, choices=sorted(MODELS))
    return MODELS[parser.parse_args().model]


def load_model(spec: ModelSpec) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    dev = device()
    dtype = torch.bfloat16 if dev.type in ("mps", "cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(spec.tokenizer_id or spec.hf_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, dtype=dtype).to(dev)
    model.eval()
    return model, tok


def layers(model: PreTrainedModel) -> torch.nn.ModuleList:
    return model.model.layers


def ntrex(lang: str, n: int | None = None, offset: int = 0) -> list[str]:
    lines = (DATA / f"ntrex.{LANGS[lang].code}.txt").read_text(encoding="utf-8").splitlines()
    lines = [x.strip() for x in lines]
    end = None if n is None else offset + n
    return lines[offset:end]


def routers(model: PreTrainedModel, spec: ModelSpec) -> list[torch.nn.Module | None]:
    """Router module of every decoder layer (None for dense layers, e.g. in hybrid models)."""
    if spec.kind != "moe" or spec.router_path is None:
        raise ValueError(f"{spec.name} is not a mixture-of-experts model")
    out: list[torch.nn.Module | None] = []
    for layer in layers(model):
        mod: object = layer
        for attr in spec.router_path.split("."):
            mod = getattr(mod, attr, None)
        out.append(mod if isinstance(mod, torch.nn.Module) and hasattr(mod, "weight") else None)
    return out


@contextmanager
def record_topk(model: PreTrainedModel, spec: ModelSpec) -> Iterator[list[list[torch.Tensor]]]:
    """Collect the top-k expert indices chosen at every layer (one tensor per forward call)."""
    rs = routers(model, spec)
    store: list[list[torch.Tensor]] = [[] for _ in rs]
    handles = []
    for i, r in enumerate(rs):
        if r is None:
            continue

        def hook(_m: torch.nn.Module, _inp: tuple, out: tuple, i: int = i) -> None:
            store[i].append(out[2].detach().cpu())

        handles.append(r.register_forward_hook(hook))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextmanager
def record_routing(model: PreTrainedModel, spec: ModelSpec) -> Iterator[list[list[tuple[torch.Tensor, torch.Tensor]]]]:
    """Like `record_topk`, but keep (top-k indices, top-k routing weights) for every forward call."""
    rs = routers(model, spec)
    store: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in rs]
    handles = []
    for i, r in enumerate(rs):
        if r is None:
            continue

        def hook(_m: torch.nn.Module, _inp: tuple, out: tuple, i: int = i) -> None:
            store[i].append((out[2].detach().cpu(), out[1].detach().float().cpu()))

        handles.append(r.register_forward_hook(hook))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextmanager
def router_bias(model: PreTrainedModel, spec: ModelSpec, bias: dict[int, torch.Tensor]) -> Iterator[None]:
    """Add a per-expert bias to the router logits of the given layers before top-k.

    A bias of -inf removes an expert from the candidates (ablation); a positive bias makes
    the router more likely to pick it (boost). The bias only changes *which* experts are
    selected: the routing weights are computed from the unbiased logits, following the
    model's own rule (softmax over the top-k logits for Granite; softmax over all experts,
    optionally renormalised over the top-k, for OLMoE/Qwen).
    """
    rs = routers(model, spec)
    originals = {}
    for layer, b in bias.items():
        r = rs[layer]
        if r is None:
            continue
        originals[layer] = r.forward
        b_dev = b.to(r.weight.device)

        def fwd(self: torch.nn.Module, hidden_states: torch.Tensor, b_dev: torch.Tensor = b_dev) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            hidden_states = hidden_states.reshape(-1, self.weight.shape[1])
            logits = F.linear(hidden_states, self.weight).float()
            top_k_index = (logits + b_dev).topk(self.top_k, dim=-1).indices
            if spec.router_softmax == "over_topk":
                weights = torch.softmax(logits.gather(-1, top_k_index), dim=-1)
            else:
                weights = torch.softmax(logits, dim=-1).gather(-1, top_k_index)
                if getattr(self, "norm_topk_prob", False):
                    weights = weights / weights.sum(dim=-1, keepdim=True)
            return logits, weights.type_as(hidden_states), top_k_index

        r.forward = MethodType(fwd, r)
    try:
        yield
    finally:
        for layer, f in originals.items():
            rs[layer].forward = f


def chat_prompt(tok: PreTrainedTokenizerBase, user: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    prompts: list[str],
    max_new_tokens: int = 60,
    batch_size: int = 16,
) -> list[str]:
    outs: list[str] = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return [o.strip() for o in outs]


def out_dir(spec: ModelSpec) -> Path:
    d = RESULTS / spec.name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(spec: ModelSpec, name: str, obj: object) -> None:
    (out_dir(spec) / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(spec: ModelSpec, name: str) -> dict:
    return json.loads((out_dir(spec) / name).read_text(encoding="utf-8"))


def bootstrap_diff(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap of mean(b) - mean(a): returns (diff, lo95, hi95)."""
    rng = random.Random(seed)
    k = len(a)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        diffs.append(sum(b[j] - a[j] for j in idx) / k)
    diffs.sort()
    return sum(b) / k - sum(a) / k, diffs[int(0.025 * n)], diffs[int(0.975 * n)]
