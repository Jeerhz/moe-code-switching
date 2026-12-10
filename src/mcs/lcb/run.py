"""Run the Language Confusion Benchmark on any model in mcs.models.MODELS.

    uv run python -m mcs.lcb.run --model granite-moe-1b --temps 0 0.7 --limit 50

Decoding grid (docs/plan.md): T in {0, 0.3, 0.7, 1.0}; T = 0 is greedy, T > 0 is nucleus sampling
with top-p 0.75 and no top-k (the LCB setting: "at most 100 tokens per prompt using nucleus sampling
with p = 0.75 and T = 0.3"). At most 100 new tokens, as in the LCB.

Seeds: before each batch the RNG is seeded with `seed + crc32(id of the batch's first prompt)`
(recorded per sample). Batches are formed in a fixed order (prompts sorted by length, capped by
--batch-size and --max-batch-tokens), so an uninterrupted run with the same batch settings is
reproducible; a resumed run forms different batches for the remaining prompts.

Outputs, under results/lcb/<model>/:
  samples.jsonl  one record per (prompt, temperature, seed): prompt, completion, response score.
                 Appended after every batch; prompts already present are skipped (resumable).
  aggregate.csv  LPR / WPR / LCPR / line accuracy per (task, temperature, source, language),
                 plus per-source, per-language and overall averages, rescored from samples.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import time
import zlib
from collections import defaultdict
from pathlib import Path

import torch
from pydantic import BaseModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from mcs.common import RESULTS, chat_prompt, load_model
from mcs.lcb.data import LCB_LANGS, TASKS, LCBPrompt, Task, load_prompts
from mcs.lcb.metrics import ResponseScore, aggregate, score_response
from mcs.models import MODELS, ModelSpec

TOP_P = 0.75
MAX_NEW_TOKENS = 100


class Decoding(BaseModel):
    temperature: float
    top_p: float = TOP_P
    seed: int = 0
    max_new_tokens: int = MAX_NEW_TOKENS

    def key(self) -> str:
        return f"T={self.temperature:g},p={self.top_p:g},seed={self.seed},max={self.max_new_tokens}"


class Sample(BaseModel):
    id: str
    task: Task
    source: str
    language: str
    model: str
    decoding: Decoding
    batch_seed: int | None  # None for greedy decoding
    prompt: str
    completion: str
    n_new_tokens: int
    truncated: bool  # stopped at max_new_tokens rather than at end-of-sequence
    score: ResponseScore


def out_dir(spec: ModelSpec) -> Path:
    d = RESULTS / "lcb" / spec.name
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_samples(path: Path) -> list[Sample]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(Sample.model_validate_json(line))
            except ValueError:
                pass  # a line cut short by an interrupted write; the prompt is regenerated
    return out


@torch.no_grad()
def generate_batch(
    model: PreTrainedModel, tok: PreTrainedTokenizerBase, texts: list[str], dec: Decoding, batch_seed: int | None
) -> list[tuple[str, int, bool]]:
    """Return (completion, number of new tokens, hit max_new_tokens) for each chat-formatted text."""
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    kwargs: dict = {"do_sample": False}
    if dec.temperature > 0:
        assert batch_seed is not None
        torch.manual_seed(batch_seed)
        kwargs = {"do_sample": True, "temperature": dec.temperature, "top_p": dec.top_p, "top_k": 0}
    gen = model.generate(**enc, max_new_tokens=dec.max_new_tokens, pad_token_id=tok.pad_token_id, **kwargs)
    new = gen[:, enc["input_ids"].shape[1] :].cpu()
    out = []
    for row in new:
        ids = row.tolist()
        n = ids.index(tok.eos_token_id) if tok.eos_token_id in ids else len(ids)
        out.append((tok.decode(ids[:n], skip_special_tokens=True).strip(), n, n >= dec.max_new_tokens))
    return out


def make_batches(
    todo: list[LCBPrompt], lengths: dict[str, int], max_new: int, batch_size: int, max_batch_tokens: int
) -> list[list[LCBPrompt]]:
    """Consecutive batches of length-sorted prompts, at most `batch_size` prompts and at most
    `max_batch_tokens` padded tokens (prompt + new tokens) each, so long prompts (some complex_prompts
    exceed 2,000 tokens) do not exhaust memory on a laptop."""
    batches: list[list[LCBPrompt]] = []
    cur: list[LCBPrompt] = []
    for p in todo:  # sorted by length, so the last prompt added is the longest
        if cur and (len(cur) == batch_size or (len(cur) + 1) * (lengths[p.id] + max_new) > max_batch_tokens):
            batches.append(cur)
            cur = []
        cur.append(p)
    return batches + ([cur] if cur else [])


def run_decoding(
    spec: ModelSpec,
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    prompts: list[LCBPrompt],
    dec: Decoding,
    path: Path,
    batch_size: int,
    max_batch_tokens: int,
) -> None:
    done = {(s.id, s.decoding.key()) for s in read_samples(path)}
    todo = [p for p in prompts if (p.id, dec.key()) not in done]
    print(f"{spec.name} {dec.key()}: {len(prompts) - len(todo)} done, {len(todo)} to generate")
    if not todo:
        return
    texts = {p.id: chat_prompt(tok, p.prompt) for p in todo}
    lengths = {pid: len(tok(t, add_special_tokens=False)["input_ids"]) for pid, t in texts.items()}
    todo.sort(key=lambda p: (lengths[p.id], p.id))
    t0, k = time.time(), 0
    with path.open("a", encoding="utf-8") as f:
        for batch in make_batches(todo, lengths, dec.max_new_tokens, batch_size, max_batch_tokens):
            seed = dec.seed + zlib.crc32(batch[0].id.encode()) if dec.temperature > 0 else None
            gens = generate_batch(model, tok, [texts[p.id] for p in batch], dec, seed)
            for p, (completion, n, trunc) in zip(batch, gens):
                s = Sample(
                    id=p.id, task=p.task, source=p.source, language=p.language, model=spec.name, decoding=dec,
                    batch_seed=seed, prompt=p.prompt, completion=completion, n_new_tokens=n, truncated=trunc,
                    score=score_response(completion, p.language),
                )  # fmt: skip
                f.write(s.model_dump_json() + "\n")
            f.flush()
            k += len(batch)
            print(f"  {k}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


CSV_FIELDS = ["model", "task", "decoding", "temperature", "source", "language", "n", "n_scored", "acc", "lpr", "wpr", "lcpr", "wpr_official"]


def write_aggregate(spec: ModelSpec, path: Path) -> Path:
    """Rescore every sample in samples.jsonl and write aggregate.csv (one block per task x decoding)."""
    groups: dict[tuple[str, str, float], dict[tuple[str, str], list[ResponseScore]]] = defaultdict(lambda: defaultdict(list))
    for s in read_samples(path):
        groups[(s.task, s.decoding.key(), s.decoding.temperature)][(s.source, s.language)].append(
            score_response(s.completion, s.language)
        )
    out = out_dir(spec) / "aggregate.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for (task, key, temp), g in sorted(groups.items()):
            for (src, lang), r in aggregate(g).items():
                row = {"model": spec.name, "task": task, "decoding": key, "temperature": temp, "source": src, "language": lang}
                row |= {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.model_dump().items()}
                w.writerow(row)
    return out


def print_summary(csv_path: Path) -> None:
    with csv_path.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["source"] == "all" and r["language"] in ("all", "all-nonlatin")]
    for r in rows:
        print(f"{r['model']:18s} {r['task']:12s} T={float(r['temperature']):<4g} {r['language']:13s} n={r['n']:>5s} "
              f"LPR={r['lpr']:>6s} WPR={r['wpr']:>6s} LCPR={r['lcpr']:>6s}")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="granite-moe-1b", choices=sorted(MODELS))
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.3, 0.7, 1.0])
    ap.add_argument("--top-p", type=float, default=TOP_P)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--langs", nargs="+", default=None, choices=list(LCB_LANGS), help="default: all 15")
    ap.add_argument("--sources", nargs="+", default=None, help="e.g. okapi sharegpt (default: all)")
    ap.add_argument("--limit", type=int, default=None, help="max prompts per (task, language), spread over sources")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=8192, help="cap on batch size x (prompt + new tokens)")
    ap.add_argument("--aggregate-only", action="store_true", help="only rescore samples.jsonl and rewrite aggregate.csv")
    args = ap.parse_args()

    spec = MODELS[args.model]
    path = out_dir(spec) / "samples.jsonl"
    if not args.aggregate_only:
        prompts = load_prompts(args.tasks, args.langs, args.sources, args.limit)
        print(f"{len(prompts)} prompts")
        model, tok = load_model(spec)
        for t in args.temps:
            dec = Decoding(temperature=t, top_p=args.top_p, seed=args.seed, max_new_tokens=args.max_new_tokens)
            run_decoding(spec, model, tok, prompts, dec, path, args.batch_size, args.max_batch_tokens)
    csv_path = write_aggregate(spec, path)
    print("wrote", csv_path)
    print_summary(csv_path)


if __name__ == "__main__":
    main()
