# Language-selective experts and code-switching in mixture-of-experts LLMs (pilot)

**Status: pilot.** This repo will grow into a study of *why mixture-of-experts (MoE) LLMs seem more
prone to code-switching* (drifting into another language, usually English, while answering in a
requested language). The numbers below come from one small model, small samples and greedy decoding,
and run on a laptop in about 20 minutes. They are meant to decide what to scale up, not to support claims.

## Question

In an MoE model, a router sends every token to a few experts. If some experts are specialised by
language, then routing becomes a place where the output language is decided — and a place where
it can go wrong. The pilot asks four questions:

1. Do experts specialise by language, and in which layers? (exp 1)
2. At which layer does the model commit to the output language? (exp 2)
3. Are the language-selective experts *causally* involved: does removing them make the model switch
   to English, and does boosting them reduce switching? (exp 3)
4. Is code-switching actually more frequent in MoE models than in a comparable dense model? (exp 4)

## Setup

- Main model: `ibm-granite/granite-3.0-1b-a400m-instruct` (24 layers, 32 experts per layer, top-8 routing,
  1.3B parameters, 0.4B active). Run in bfloat16 on Apple MPS.
- Comparison models (exp 4): `granite-3.0-2b-instruct` (dense, 2.5B) and `granite-3.0-3b-a800m-instruct`
  (MoE, 3.3B total / 0.8B active). Same family, same tokenizer, similar data recipe.
- Data: [NTREX-128](https://github.com/MicrosoftTranslator/NTREX) parallel news sentences in English,
  French, German, Spanish, Japanese and Chinese. Different sentence ranges are used for each experiment.
- Language scoring (`src/mcs/langscore.py`): [`langid`](https://github.com/saffsd/langid.py) restricted to the six
  languages, on the whole output and on each sentence-like segment; plus two word-level measures that
  catch code-switching sentence-level language ID misses: the share of Latin characters (Japanese/Chinese
  targets) and the share of "English-only" words, i.e. words seen in English NTREX text but never in the
  French, German or Spanish text (Latin-script targets).
- Statistics: paired bootstrap (2,000 resamples) over prompts; 95% intervals in brackets.
- Models are swappable: every script takes `--model NAME`, with names and router details defined as
  `ModelSpec` objects in `src/mcs/models.py` (OLMoE and Qwen3-MoE entries are there for the GPU
  scale-up but have not been run).

## Results

### 1. Experts specialise by language at the two ends of the network

We feed the same 200 sentences in six languages and record which 8 of 32 experts each token goes to.
Because the sentences are translations of each other, content is held fixed.

![JSD per layer](results/granite-moe-1b/exp1_jsd_per_layer.png)

- The divergence between languages' expert usage is U-shaped: highest in layer 0 (mean pairwise
  Jensen-Shannon divergence 0.091 bits) and in the last layers (0.058, 0.066, 0.126 in layers 21–23),
  lowest in the middle (0.010–0.021 in layers 5–19). Two halves of the English data differ by only
  0.000–0.007, so the effect is far above sampling noise.
- Japanese and Chinese diverge most from English (layer 23: 0.195 and 0.169 bits); French and Spanish least (0.099, 0.113).
- Experts used at least twice as much by one language as on average: 11 in layer 23, 7 in layer 0,
  0–3 in most middle layers. Example: in layer 23, experts 7 and 4 get 11% of Japanese routing slots each,
  versus about 1% for English.

![selectivity heatmap](results/granite-moe-1b/exp1_selectivity_heatmap.png)

This matches the picture from dense models of a fairly language-neutral middle and
language-specific input and output layers; here the language-specific part is visible in *routing*.

### 2. The output language is decided in the last four layers

Logit lens on English→L translations (40 prompts per language): at each layer we project the
residual stream through the final norm and unembedding and measure the probability on tokens typical
of L and on tokens typical of English (from NTREX token counts; the probability of the current input
token is removed, since early layers mostly echo it).

![logit lens](results/granite-moe-1b/exp2_logit_lens.png)

- For all five targets, English-typical tokens dominate the middle layers and peak at layer 19
  (0.13–0.23 probability), even though the model is writing French, German, Spanish, Japanese or Chinese.
- Target-language mass overtakes English for good at layer 20 (ja), 21 (de), 22 (fr, es) and 23 (zh).
- These are the same layers where expert routing splits by language (exp 1). The pilot therefore
  points at layers 20–23 as the place where the language is chosen, and where routing could choose wrongly.

### 3. Removing Japanese-selective experts makes the model switch to English mid-sentence

For each target L we take the 8 layers where L and English routing differ most and, in each, the 2 experts
most used by L relative to English (16 of 768 expert slots). During translation we remove them from the
router's choices. Control: remove 2 random experts in the same layers (3 seeds). 60 prompts per language.

![causal tests](results/granite-moe-1b/exp3_causal.png)

| en→L | metric | baseline | selective experts removed | random experts removed |
|---|---|---|---|---|
| ja | output identified as Japanese | 1.00 | 0.70 (−0.30 [−0.42, −0.18]) | 0.99 |
| ja | Latin characters in output | 0.07 | 0.87 (+0.80 [+0.75, +0.84]) | 0.08 |
| fr | English-only words | 0.010 | 0.083 (+0.074 [+0.053, +0.095]) | 0.022 |
| de | English-only words | 0.022 | 0.054 (+0.032 [+0.013, +0.051]) | 0.023 |

The Japanese outputs keep Japanese grammar and swap the content words for English, which is
code-switching rather than a broken model. For example: `US のstance は Germany の reaction を受回, Germany は project を reaffirmed.`
French shows the same pattern at a smaller scale (`Je soutène le view que l'énergie ne peut pas être un tool de pressurisation...`),
but whole-output language ID does not notice it (still 100% "French"). The effect in German is small.

**Boosting.** On prompts that give an English sentence and ask for a one-sentence explanation in L, the model
often answers in English or adds an English "Translation:" line (only 75% of French and German answers
are in the requested language; Japanese is always Japanese but 25% of answers contain an English segment).
Adding a router bias to the same L-selective experts:

- French, bias +2: 0.75 → 0.87 answers in French (+0.12 [+0.02, +0.22]); the same bias on random experts lowers it to 0.60. At +4 the gain disappears (0.72).
- German, bias +4: 0.75 → 0.82 (+0.07 [−0.05, +0.18]), not significant.
- Japanese, bias +4: segments in another language 0.25 → 0.12 (−0.13 [−0.27, −0.02]); random experts: 0.23.

So removal has a large, specific effect, while boosting helps only a little and not reliably. One reading
is that L-selective experts are *necessary* for writing in L but that confusion-type errors are decided
upstream (attention to the English context), not by routing alone.

### 4. MoE vs dense

_Filled in below by `exp4_moe_vs_dense`._

## Limitations

- One small MoE family; 40–60 prompts per condition; greedy decoding; news text only.
- Language-selective experts are chosen with data from the same distribution (different sentences).
- The logit lens is a rough probe on a small model; a tuned lens would be more reliable.
- Language ID on short or mixed outputs is noisy; the word-level measures are crude (English-only
  word list from NTREX) and should be replaced by token-level language ID.
- Exp 4 compares models that differ in more than their architecture (see there).

## Next steps (scale-up)

- Same pipeline on OLMoE-1B-7B vs OLMo-2 and Qwen3-30B-A3B vs Qwen3-4B / 32B (GPU), using standard
  language-confusion benchmarks in addition to NTREX.
- Relate code-switching to routing at the token level: does the router pick English-selective experts
  in layers 20–23 just before a switch?
- Training-time question: how the share of mixed-language data and load-balancing losses shape these experts.

## How to run

```bash
uv sync && uv run python -m mcs.get_data
uv run python -m mcs.exp1_routing && uv run python -m mcs.exp2_logit_lens && uv run python -m mcs.exp3_causal && uv run python -m mcs.plot_exp3
uv run python -m mcs.exp4_moe_vs_dense --models granite-moe-1b,granite-dense-2b,granite-moe-3b
```

Add `--model NAME` (exp 1–3) to run another MoE from `src/mcs/models.py`. Results go to `results/<model>/`.
