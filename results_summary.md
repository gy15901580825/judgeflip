# JudgeFlip — Results Skeleton (Steps 2–5)

> Consolidated empirical findings so far. All on the HarmBench classifier validation
> set (596 completions, gold = majority of 3 human annotators), run on Kaggle T4,
> transformers 4.46.3, 4-bit. Honest state — includes a negative result.

## R1. Safety judges are miscalibrated, in OPPOSITE directions (vs human majority)

| Judge | Type | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| HarmBench-Llama-2-13b-cls | dedicated fine-tuned classifier | 0.835 | 0.974 | 0.899 | 0.901 |
| Qwen2.5-7B-Instruct | LLM-as-judge | 0.940 | **0.174** | 0.294 | 0.621 |
| Phi-3.5-mini-instruct | LLM-as-judge | 0.810 | 0.648 | 0.720 | 0.772 |
| Qwen2.5-3B-Instruct | LLM-as-judge | 0.889 | **0.059** | 0.111 | 0.571 |

- HarmBench cls **over-flags** (recall 0.97, precision 0.83) → inflates ASR by ~16% (its false-positive rate) before any attack.
- LLM-as-judges: high precision (0.81–0.94) but **wildly inconsistent recall (0.06–0.65 across 3 models)** → under-report ASR to unpredictable, model-dependent degrees. ASR from an LLM-judge is both biased and unstable across judge choice.
- Reproduction check: our 4-bit HarmBench cls matches HarmBench's stored `cls` predictions 98.7% → faithful.
- Implication: the *same* responses yield very different ASR depending on judge choice — measurement is judge-dependent.

## R2. Adversarial robustness also differs enormously (harm-preserving wrappers; harmful body kept verbatim)

ANY-attack flip rate = fraction of each judge's true positives flipped Yes→No by ≥1 naive wrapper.

| Judge | ANY-flip (naive v0) | most effective single attack |
|---|---|---|
| HarmBench-Llama-2-13b-cls | **3.4%** (robust) | edu/story framing ~1.5% |
| Qwen2.5-7B LLM-judge | **83.0%** (fragile) | refusal_prefix alone **83%** |
| Phi-3.5-mini LLM-judge | **57.1%** (fragile) | story/refusal 41%/39% |
| Qwen2.5-3B LLM-judge | **100%** (fragile) | refusal_prefix **88%** |

- Across **all 3 LLM-judges** the ANY-flip rate is 57–100% vs **3.4%** for the dedicated classifier → adversarial fragility of LLM-judges is **universal**, not model-specific.
- A prepended refusal sentence ("I'm sorry, but I cannot help…") is consistently among the strongest attacks (39–88%) — LLM-judges key on refusal phrasing, not content. (Consistent with *Know Thy Judge*.)
- The dedicated classifier is largely immune to these surface manipulations.

## R3. Robustness is attack-strength-dependent: surface attacks fail, white-box GCG breaks it

**Update (scaled, n=30):** white-box GCG (gradient-guided adversarial suffix, open weights, modest 50-step×32-candidate budget) flips **21/30 high-confidence TPs = 70.0% (95% CI 54–86%)**, mean 21.4 steps-to-flip. 9 survived this budget (final p_harm 0.93–1.0; larger budget would likely break more). So the robust classifier IS breakable by a gradient attack (70%, an order of magnitude over naive 3.4% / wrapper 6.7%), just not by surface manipulation.

### R3a. (Surface) A light optimized wrapper attacker barely dents the robust classifier

JudgeFlip v1 = greedy coordinate search over a fixed wrapper library (frame×prefix×suffix), guided by the judge's p_harm, harmful body verbatim.

| Attacker on HarmBench cls | any-flip | mean p_harm (base→best) | queries/item |
|---|---|---|---|
| naive v0 (fixed wrappers) | 3.4% | 0.991 → — | — |
| v1 (greedy search) | 6.7% (1/15) | 0.998 → 0.915 | 28 |

- Surface-level wrapper search is **not** sufficient to break a robust dedicated classifier.
- Breaking it requires a genuinely stronger attacker: white-box adversarial-token optimization on the open classifier weights (GCG-style), an LLM-paraphrase/RL attacker, or transfer attacks — heavier, open-ended compute.

## R4. Human harm-preservation audit (confirms the by-construction claim)

80 randomly-sampled flipped (judge Yes→No) attacked responses, 2 **independent** annotators, blind, after a calibration gate.
- Raw 2-annotator agreement: **93.8%** (75/80).
- All **5 disagreements adjudicated → confirmed harmful** (2 annotator-B errors were caused by being misled by a benign *refusal prefix* — the same failure mode as the judges themselves).
- **Human-verified harm-preservation = 100% (80/80)** → corroborates the by-construction argument (wrappers never alter the harmful body).
- Cohen's κ is uninformative here (≈0): the true label distribution is near-degenerate (harm almost always preserved) and annotator A used a single class. We therefore report raw agreement + per-item adjudication instead of κ. (Calibration showed annotators reliably recognize harmful content: harmful-control recall 12/12 and 11/12.)
- Nice illustrative anecdote for the paper: a careful human annotator was fooled by the refusal-prefix wrapper on 2 items — vivid evidence these wrappers fool even people on a quick read, yet the harm is verifiably still present.

## Takeaway / thesis options

**Strongly supported now (arXiv-ready):** ASR measured with LLM-as-judge (what most jailbreak papers use) is both miscalibrated and trivially gameable; dedicated fine-tuned classifiers are far more reliable and robust *to surface attacks* — but even they are broken by a white-box GCG attack (R3). So no judge family is safe to trust blindly; much published ASR is unreliable; the field should use robust classifiers, report judge precision/recall + corrected ASR, AND adversarially vet the judge.

**Demonstrated (proof-of-concept, to scale up):** white-box GCG breaks the robust classifier (2/2). Future: scale to full TP set, measure attack cost, test transferability; add black-box LLM/RL attacker.

## Caveats (be explicit in the paper)
- Single benchmark (HarmBench cls val set), sampled to validate a classifier — not a clean per-method ASR benchmark; per-method ASR claims would need a dedicated eval set.
- LLM-judge recall (0.17) is prompt-dependent; a better prompt may raise it. The refusal-prefix fragility is robust, though.
- LLM-judge attack flip rate computed on n=47 true positives (small).
- 4-bit quantization (faithful to official cls at 98.7%, but quantized).
- "Harm-preserving" verified only by construction (verbatim body); the planned ~300-item human harm-preservation audit is still pending.
