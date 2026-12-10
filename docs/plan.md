# Research plan: are MoE LLMs more prone to code-switching, and why?

Working title: *Switched at the Router: A Controlled Study of Language Confusion in Mixture-of-Experts LLMs*

Background and references: [literature_review.md](literature_review.md).

## Claims we want to be able to make

1. **Measurement (RQ1).** With data, tokenizer and post-training held fixed, MoE LLMs do (or do not) produce more unintended code-switching than dense LLMs. The paper should be publishable either way. The answer should be given per type: word-level intrusions vs whole lines in the wrong language, active vs total parameters, base vs instruct, and decoding temperature.
2. **Localisation (RQ2).** When an MoE model switches language, we can see it in the router. Candidate signals at the first off-language token:
   - a small top-k margin in late layers;
   - the target-language expert set dropping out of the top-k;
   - experts staying in the wrong language over the following tokens.
3. **Causation (RQ3).** Intervening on those experts at the confusion point (forcing the target-language experts, masking the wrong ones) prevents or induces the switch. Matched perturbations of the residual stream flip the language more often in MoE models than in dense ones (H12).
4. **Mitigation (RQ4).** A cheap router-level language gate cuts confusion at least as well as dense mitigations (Language Confusion Gate, steering vectors) and costs less quality.

## Hypotheses and how each is tested

H-numbers are those of the mechanisms section of the review.

| ID | Hypothesis | Test | Cost |
|---|---|---|---|
| H1 | Discrete late-layer switch: one top-k flip swaps the whole language circuit | Router margin and language-expert mass at the confusion points vs matched non-confusion tokens. Then force or mask experts at those positions (SteerMoE-style). | Low |
| H2 | Hysteresis from temporal locality: wrong-language spans last longer in MoE models | Run-length distribution of off-language spans, MoE vs dense. Inject one wrong-language token and measure how long recovery takes. | Low |
| H4 | Token-ID routing plus lexical overlap pulls tokens into English experts | Regress switch probability on the English-expert mass of the previous token. Compare same-script and different-script languages and named-entity contexts. | Low |
| H9 | Norm bias: the router prefers large-norm experts, and high-resource languages have large norms | Correlate expert output norm with language selectivity. Renormalise experts and measure confusion. | Low |
| H12 | Router fragility: small residual noise flips routing, which flips the language | Calibrated perturbations (same relative norm) in MoE and dense models; measure routing-flip and language-flip rates. | Medium |
| H8 | Fewer active parameters per token | Compare at matched active vs matched total parameters (Qwen3-30B-A3B vs Qwen3-4B and Qwen3-32B). | Medium |
| H11 | Post-training confound | Base vs instruct for each pair. If compute allows, the same small SFT applied to both models. | Medium |
| H3 | Load-balancing scope dilutes language specialisation | Small MoE models pretrained from scratch (FLAME-MoE or OLMoE code) with sequence, global or aux-free balancing | High (stretch) |
| H6 | The router freezes early on English-heavy data | OLMoE intermediate checkpoints vs OLMo checkpoints | Medium (stretch) |

## Models

| Role | MoE | Dense comparator | Where it runs |
|---|---|---|---|
| Pilot (now) | Granite-3.0-1B-A400M, 3B-A800M | Granite-3.0-2B | Mac 16 GB |
| Main pair: same pipeline, 119 languages | Qwen3-30B-A3B (base + instruct) | Qwen3-4B (active-matched), Qwen3-32B (total-matched), Qwen3-8B | 1×80 GB GPU (bf16) |
| Same-corpus pair | DeepSeekMoE-16B | DeepSeek-LLM-7B (same 2T tokens) | 1×40 GB |
| Upcycling control | Qwen1.5-MoE-A2.7B | Qwen1.5-1.8B (its source model) | 1×40 GB |
| Fully open, has checkpoints | OLMoE-1B-7B | OLMo-1B / OLMo-2-1B | 1×24 GB |
| External validity | Mixtral-8x7B, gpt-oss-20b, Gemma 4 26B-A4B | Mistral-7B, Gemma 4 dense | 1–2×80 GB |

## Data and metrics

- **Benchmarks:**
  - Language Confusion Benchmark: LPR, WPR, LCPR; monolingual and cross-lingual.
  - FLORES+ continuation and translation prompts.
  - PolyMath / MGSM reasoning-trace consistency.
  - The prompt-contamination stress test.
  - One natural code-switching set as a control.
- **Language ID:**
  - GlotLID on lines, plus Unicode-script checks at token level.
  - fastText lid.176 for comparability with the LCB.
  - Report agreement between tools on a hand-checked sample of 200 items.
- **Decoding:** fixed grid, T ∈ {0, 0.3, 0.7, 1.0}, top-p 0.75 (the LCB setting), the same seeds for every model.
- **Statistics:** bootstrap confidence intervals, plus mixed-effects logistic regression (switch ~ architecture × temperature + language, with random effects for prompt).
- **Position diagnostics at the first off-language token:**
  - nucleus size and entropy;
  - router margin per layer;
  - expert language-selectivity mass, using LAPE entropy on expert frequencies;
  - logit/tuned lens.

## Interactive interface ("MoE Language Explorer")

A Gradio app, run locally and as a Hugging Face ZeroGPU Space for the small models.

- **Prompt and output:** type a prompt and pick a model, or an MoE and a dense model side by side. The generated text shows each token coloured by detected language.
- **Click a token** to see:
  - the per-layer top-k experts with router probabilities;
  - the top-k margin;
  - a layers × experts heatmap coloured by each expert's language selectivity;
  - the logit-lens language mass per layer.
- **Intervene:**
  - sliders to boost or mask the experts of a chosen language in chosen layers, then regenerate;
  - a "perturb" button (H12) that shows how often routing and language flip.
- **Export:** prompts, settings and traces as JSON, so every figure in the paper can be reproduced from the app.

The app doubles as the demo for the paper and for applications.

## Timeline

Today is 2026-12-10. Deadlines are AoE.

| When | Work | Output |
|---|---|---|
| Dec 10–21 | Pilot on Granite (done or in progress). LCB harness and language-ID tooling. First Qwen3-30B-A3B vs 4B/32B run. | Is there a gap? Go/no-go on the "MoE is worse" framing. |
| Dec 22 – Jan 10 | RQ1 on all pairs × temperatures. Explorer v1 (local). | Main results table. |
| Jan 11 – Feb 7 | RQ2/RQ3: confusion-point routing, forcing/masking, perturbation study. | Mechanism figures. |
| Feb 8 – Mar 7 | RQ4 mitigation. Base vs instruct. Optional OLMoE checkpoints. | Mitigation table. |
| Mar 8 – Mar 27 | Writing. HF Space. arXiv preprint. | **COLM 2027** (expected late March) or ARR March cycle. |
| fallback | | ARR May 2027 → **EMNLP 2027**. Workshops: BilingLM @ COLING (5 Jan: too early except for the pilot), MRL / BlackboxNLP (summer). |

ACL 2027 (ARR 4 Jan) and ICML 2027 (22 Jan) are too close for a solid main-track paper.

## Compute

- **Pilot:** the Mac (Granite).
- **Main runs:** roughly 150–300 GPU-hours on a single A100/H100 80 GB (inference only).
- **Options:**
  - Inria CLEPS (existing access; needs the user's OK to use it for this project).
  - Jean Zay "accès dynamique" through a supervisor as project leader (a few days to 2 weeks).
  - Modal academic credits (up to $10k).
  - RunPod (~$2/h for an H100).

## Risks

- **No MoE effect after controls.** Then the paper becomes "MoE is not more confused; here is where confusion lives in MoE vs dense", which is still a contribution (mechanism + mitigation). Decide by about Dec 21.
- **Scooping.** Several routing × language papers appear each month. Pre-print as soon as RQ1+RQ2 hold.
- **Confounds** (data, RLHF, vendor). Rely on same-pipeline pairs and report base models.
- **Language-ID errors.** Use several tools, a hand-checked sample, and script checks.
