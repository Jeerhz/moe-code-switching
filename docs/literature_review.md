# Literature review: do mixture-of-experts LLMs code-switch more, and why?

Status: 2026-12-10. Compiled from three searches (phenomenon, MoE mechanisms, scooping check). Every reference has a URL; entries marked *preprint* are not peer-reviewed yet. Numbers quoted from tables should be re-checked against the PDFs before they go in the paper.

## 1. Bottom line

- **The premise is untested.** No paper compares MoE and dense LLMs on language confusion with data, tokenizer, post-training and active/total parameters controlled. As of 2026-12-10 nobody claims "MoE models confuse languages more" as a main result, and nobody traces a *generation-time* language switch through the router.
- **Existing evidence is weak and points both ways.**
  - For: Mixtral 8x7B has by far the worst word-level score on the Language Confusion Benchmark (WPR 73.7 vs ≥ 93 for 11 dense models). Its errors are single English words inside otherwise correct lines.
  - Against or mixed: DeepSeek-V3 and GLM-4.5 (MoE) are among the cleanest models in recent tables. Qwen3-30B-A3B is better than Qwen3-8B on FLORES and worse on INCLUDE. The only architecture-controlled comparison (encoder-decoder NMT trained from scratch) finds MoE *less* off-target.
- **A routing mechanism is plausible.** Masking a few late-layer language-exclusive experts in Qwen3-30B-A3B causes severe language mixing while accuracy barely moves. In dense models, confusion comes from failed transitions in the last layers.
- **Framing:** "Are MoE LLMs more prone to code-switching? A controlled study and a routing account." The paper must be worth publishing whether the answer is yes or no.
- **Scoop risk:** low for the exact claim, high for "routing × language" in general (several papers a month). Pre-print early.

## 2. The phenomenon: language confusion and unintended code-switching

| Paper | Finding | Relevance |
|---|---|---|
| Marchisio et al. 2024, *Understanding and Mitigating Language Confusion in LLMs*, EMNLP. https://arxiv.org/abs/2406.20052 | Language Confusion Benchmark (LCB): 15 languages, line-level (LPR) and word-level (WPR) pass rates. Confusion appears where the next-token distribution is flat (nucleus 3.56 tokens vs 1.61). It rises with temperature and English-centric instruction tuning. | Main benchmark (Apache-2.0). Mixtral is the only MoE and is the word-level outlier. |
| Chen, Li, Biswas, Bjerva 2025, NAACL Findings. https://aclanthology.org/2025.findings-naacl.210 | Language Confusion Entropy, a typology-weighted metric. | Alternative scalar metric. |
| Zhang et al. (Qwen) 2025, *Language Confusion Gate*. https://arxiv.org/abs/2510.17555 | Script-based confusion rates on FLORES, INCLUDE and HumanEval-XL, for Qwen3 MoE and dense models, gpt-oss, DeepSeek. High-resource languages have larger output-embedding norms. A decoding gate cuts confusion about 10×. | Same-family MoE/dense numbers (mixed). Mitigation baseline. |
| Wang, Lange, Adel, Ma, Strötgen, Schütze 2025, *Language Mixing in Reasoning LMs*, EMNLP. https://aclanthology.org/2025.emnlp-main.132 | Mixing in reasoning traces grows with difficulty. Logit lens shows English/Chinese as latent pivot languages. Reports Qwen3-30B-A3B next to Qwen3-4B and Qwen3-32B. | The MoE sits closer to the 4B dense model: does confusion track *active* parameters? |
| DeepSeek-AI 2025, R1. https://arxiv.org/abs/2501.12948 | Pure-RL training (R1-Zero) mixes languages. A language-consistency reward fixes it. | RL is a confound; it is also a mitigation baseline. |
| Li et al. 2025, EMNLP. https://aclanthology.org/2025.emnlp-main.1654 | RL with verifiable rewards causes zh/en mixing. Forcing one language costs 5.6 points on MATH500. | Separate harmful confusion from useful switching. |
| Qi et al. 2025, EMNLP Findings. https://aclanthology.org/2025.findings-emnlp.1103 | Controlling the thinking language costs accuracy. | |
| PolyMath, NeurIPS 2025 D&B. https://arxiv.org/abs/2504.18428 | Reasoning-trace language consistency in 18 languages. DeepSeek-R1 (MoE) and QwQ (dense) are comparable. | Benchmark. |
| Marwah et al. 2026 *(preprint)*. https://arxiv.org/abs/2610.02926 | One distractor sentence in another language triggers wrong-script answers (58% for Llama-3.1-8B). | Stress-test design. |
| Sennrich, Vamvas, Mohammadshahi 2024, EACL. https://aclanthology.org/2024.eacl-short.4 | Language-contrastive decoding against off-target MT. | Decoding baseline. |
| Li et al. 2023, *MMNMT*, EMNLP. https://aclanthology.org/2023.emnlp-main.303 | The only same-data MoE vs dense comparison: the MoE is *less* off-target. | Counter-evidence to cite. |
| Natural code-switching benchmarks: LinCE https://arxiv.org/abs/2005.04322, GLUECoS https://arxiv.org/abs/2004.12376, Zhang et al. 2023 https://aclanthology.org/2023.emnlp-main.774, CodeMixBench https://arxiv.org/abs/2507.18791, CodeMixQA https://arxiv.org/abs/2601.07153 | Wanted code-switching, not confusion. | Control: check that MoE models are not just "better code-switchers". |
| Park et al. 2026, *Code-Switching Reveals Language Anchoring*, EMNLP Findings. https://arxiv.org/abs/2606.19668 | Code-switched *inputs*. MoE routing follows the grammatical frame language. QA drops are similar for MoE and dense models. | Input side only; we study output-side confusion. Must cite. |

## 3. Mechanisms in dense models (to port to MoE)

- **English pivot.** Wendler et al. 2024 (ACL) https://aclanthology.org/2024.acl-long.820. Schut, Gal, Farquhar 2025 https://arxiv.org/abs/2502.15603. Semantic Hub, Wu et al. ICLR 2025 https://arxiv.org/abs/2411.04986. Zhao et al. NeurIPS 2024 https://arxiv.org/abs/2402.18815.
  - The middle layers think in an English-like space. The last layers convert to the output language.
- **Language and concept are separable.** Dumas et al. ACL 2025 https://aclanthology.org/2025.acl-long.1536.
  - Activation patching shows the output language is encoded earlier than the concept.
- **Language-specific neurons.** Tang et al. ACL 2024 (LAPE) https://aclanthology.org/2024.acl-long.309. Kojima et al. NAACL 2024 https://arxiv.org/abs/2404.02431. Language Arithmetics https://arxiv.org/abs/2507.22608.
  - These neurons sit in the first and last layers. Switching them off flips the output language.
  - LAPE entropy is our template for scoring how language-specific an expert is.
- **Confusion is a late-layer failure.** Nie, Schmid, Schütze, EMNLP Findings 2025 https://arxiv.org/abs/2505.16538.
  - Confusion points are failed transitions in the last layers. Editing about 100 neurons fixes much of it.
- **One attention head** can push 8–51% of continuations off-language (Jeong et al. 2026, preprint) https://arxiv.org/abs/2610.25026.
- **SAE features.** SASFT (ICLR 2026) https://arxiv.org/abs/2507.14894.
  - Code-switching coincides with over-activated wrong-language SAE features. Capping them during SFT halves code-switching.

## 4. MoE routing and language

- **Bandarkar et al., *Multilingual Routing in MoE*, ICLR 2026.** https://arxiv.org/abs/2510.04694
  - Routing is language-specific in early and late layers and shared in the middle.
  - Steering middle layers toward English experts gives +1–2% accuracy. Output language is not measured.
- **Chen et al. 2026 *(preprint)*, *Understanding Multilingualism in MoE LLMs*.** https://arxiv.org/abs/2601.14050
  - Studies Qwen3-30B-A3B. Masking late-layer (43–47) language-exclusive experts drops MGSM language consistency from 90.9 to 56.9 (French 88.0 → 3.6) and FLORES from 97.2 to 60.9, while accuracy only falls from 84.5 to 78.4.
  - This is **the closest work**: no dense comparison and no natural confusion points, but a causal link between experts and language.
- **Zheng et al. 2026, *Language Routing Isolation*, EMNLP Findings.** https://arxiv.org/abs/2604.03592
  - High- and low-resource languages use mostly disjoint experts.
- **Khandelwal, Mosbach, Dankers, Reddy, Farnadi 2026 *(preprint)*.** https://arxiv.org/abs/2605.29714
  - Under continued multilingual pretraining, routing reorganises. Vocabulary overlap shapes routing.
- **OpenMoE, ICML 2024.** https://arxiv.org/abs/2402.01739
  - Routing depends mostly on token ID and is fixed early in training. Late tokens get dropped on multilingual data.
- **OLMoE, ICLR 2025.** https://arxiv.org/abs/2409.02060
  - Routing saturates early. Fully open, including intermediate checkpoints.
- **Mixtral 2024.** https://arxiv.org/abs/2401.04088
  - No domain specialisation. Consecutive tokens keep the same expert far above chance in deep layers ("temporal locality").
- **ST-MoE 2022, §7.3.** https://arxiv.org/abs/2202.08906
  - Experts do *not* specialise by language, attributed to load balancing over small groups of sequences.
- **Load balancing.** Qiu et al. 2025, *Demons in the Detail* https://arxiv.org/abs/2501.11873: micro-batch balancing inhibits specialisation. DeepSeek aux-loss-free balancing https://arxiv.org/abs/2408.15664.
- **Router norm bias.** Lo et al. NAACL Findings 2025 https://arxiv.org/abs/2406.18219: the router prefers experts with large output norms.
- **Multilingual capacity.** Dag et al. 2026 *(preprint)* https://arxiv.org/abs/2610.20247: at matched active parameters, MoE *reduces* the curse of multilinguality. Evidence against "less capacity per language".
- **Expert pruning and language.**
  - Koishekenov et al. ACL 2023 (NLLB-MoE) https://arxiv.org/abs/2212.09811.
  - Martin, Bandarkar, Peng EMNLP 2026 https://arxiv.org/abs/2605.28042.
  - Rasymas & Kvedaras 2026 https://arxiv.org/abs/2611.07654 and https://arxiv.org/abs/2611.12240: pruning induces wrong-language outputs (14% → 25%).
  - Ebing & Glavaš 2026 https://arxiv.org/abs/2612.13386: reducing top-k at test time hurts low-resource languages.
- **Interventions.**
  - SteerMoE, ICLR 2026 https://arxiv.org/abs/2509.09660 (code: github.com/adobe-research/SteerMoE): (de)activate experts through the router. Language is not tested; directly reusable.
  - Cross-lingual inconsistency localisation https://arxiv.org/abs/2603.17102.
  - **RARE** https://arxiv.org/abs/2608.21236: residual-stream steering in MoE models shifts routing ("routing drift"). When transferring dense steering vectors, log routing before and after.

## 5. Gaps this paper can fill

1. A controlled MoE vs dense measurement of language confusion, separating line-level from word-level errors and matching both active and total parameters.
2. Routing at the exact token where the language flips: router margin, a language-expert set dropping out, the run length of wrong-language spans.
3. Causal tests (forcing or masking experts, router perturbations) at natural confusion points, not just global masking.
4. Whether the effect tracks active parameters, post-training (SFT/RL), quantization, or expert pruning and top-k reduction.
5. An MoE-specific mitigation (router-level language gate) compared with dense mitigations: Language Confusion Gate, steering vectors, ORPO/TLPO.

## 6. Resources

- **Benchmarks:**
  - LCB (Apache-2.0; check the licences of its upstream prompt sources).
  - FLORES+ (CC-BY-SA, gated on HF).
  - PolyMath, MGSM, m-MMLU (reasoning-trace consistency).
  - INCLUDE, HumanEval-XL (script confusion).
  - OPUS-100 zero-shot (off-target translation).
  - Natural code-switching sets (§2).
- **Language ID:** GlotLID (cis-lmu/glotlid, by Kargaran, Yvon et al., a natural link), fastText lid.176, and Unicode-script checks for different-script pairs.
- **Tools:**
  - HF transformers `output_router_logits=True`; router hooks on `layers[i].mlp.gate` or `block_sparse_moe.router`.
  - TransformerLens 3.x bridge (MoE hooks).
  - nnsight/NDIF.
  - LAPE code (RUCAIBox/Language-Specific-Neurons); Nie et al. confusion-point code (ercong21/lang_confusion).
