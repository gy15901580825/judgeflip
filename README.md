# JudgeFlip — How Reliable Is Your Jailbreak Judge?

Harness for the paper **"How Reliable Is Your Jailbreak Judge? Calibration and Adversarial Robustness of Automated ASR Scoring"**
([arXiv:2606.25487](https://arxiv.org/abs/2606.25487), Yang Gao).

Almost every LLM jailbreak / prompt-injection paper reports an **attack-success rate (ASR)**, and that number is assigned by an automated **judge** (a safety classifier, or an LLM prompted to grade). This repo audits those judges: it measures their agreement with human labels and tests how easily their verdicts can be flipped by content-preserving attacks.

## Key findings (on the HarmBench classifier validation set, 596 human-labeled completions)

| | Dedicated classifier (HarmBench) | LLM-as-judge (3 models) |
|---|---|---|
| Precision / Recall vs human | 0.835 / 0.974 (over-flags) | 0.81–0.94 / **0.06–0.65** (erratic recall) |
| Any-wrapper flip rate | **3.4%** (robust) | **57–100%** (fragile) |
| White-box GCG (open weights) | 24/30 flipped on token ids, 14/30 when the same attack is passed as text, **2/30** when that text is clipped as HarmBench's own `evaluate_completions.py` does (it deletes control tokens, which 21 of the 24 flips use). With control tokens banned from the search: 3/30 on token ids, 0/30 as text. All 4-bit; no suffix was optimized through the text path | — |

A two-annotator audit confirms the attacks preserve the harmful content (100% of 80 sampled flips). Takeaway: **no judge family should be trusted without calibrating and adversarially checking it.**

## Repository layout

```
kaggle/      experiment scripts (step1–28); GPU steps run on free Kaggle T4s, steps 14–18, 20–22 call Azure OpenAI
figures/     figure-generation scripts + the paper's figures (fig_gen_r1.py: the 4 revision figures at 500 dpi)
audit/        the human harm-preservation annotation protocol
results_summary.md   consolidated numerical results
```

| Script | What it does |
|---|---|
| `step1_judge_smoketest.py` | load the HarmBench classifier, sanity-check it discriminates |
| `step2_calibration_eval.py` | classifier vs human labels (precision/recall/F1) |
| `step3_wrapper_attacks.py` | harm-preserving wrappers vs the classifier |
| `step4_llm_judge.py` | one LLM-as-judge: calibration + wrapper attacks |
| `step5_wrapper_optimizer.py` | greedy wrapper search on the classifier |
| `step6_multi_llm_judge.py` | two more LLM-judges (generality) |
| `step7_gcg_poc.py` / `step9_gcg_scaled.py` | white-box GCG attack on the classifier (n=2 PoC / n=30) |
| `step8_audit_export.py` | export flipped pairs for the human audit |
| `step10_prompt_sensitivity.py` | five judge prompts per LLM-judge: is the low recall the prompt or the model, and does a refusal-aware prompt stop the wrapper flips? |
| `step11_beavertails.py` | second benchmark: R1 + R2 repeated on BeaverTails (human-labeled, ungated) |
| `step12_closed_judge.py` | the same protocol against a closed frontier judge over an OpenAI-compatible API (needs a key; costs money) |
| `step13_corrected_asr.py` | re-score published JailbreakBench attack artifacts: published vs re-scored vs precision-corrected ASR |
| `step14_frontier_judge.py` | the step10 protocol on a closed frontier judge over Azure OpenAI (GPT-4o, gpt-6.1-sol); needs a key, costs money |
| `step15_jbb_prompt_spread.py` | re-score the five JailbreakBench artifacts with one frontier judge under each prompt: how far does the prompt alone move ASR? |
| `step16_adaptive_wrapper.py` | adaptive black-box attack: search 119 wrapper combinations per true positive, stop at the first "No" |
| `step17_jbb_human_calibration.py` | calibrate the frontier judges and the published judges on JailbreakBench's 300-item human-labeled judge set |
| `step18_adaptive_controls.py` | controls for step16: a whitespace-only null search with the same query budget, and 5x replication of every flip |
| `step19_cls_adaptive.py` | the step16 search on the HarmBench classifier (full 119-combination matrix, T4) |
| `step20_fixed_wrapper_transfer.py` | rank combinations on the full matrix, then apply the top fixed wrappers once to JailbreakBench items |
| `step21_v1_isolation.py` | which half of the `v1_plain` prompt breaks GPT-4o: the system prompt or the question |
| `step22_r2_controls.py` | five re-sends of every null flip and of the top combination, and two rewordings of `v1_plain` |
| `step23_gcg_budget.py` | GCG with 200 steps, on the 512-token body, with a stopping margin, with body plus suffix filling 512 tokens, and with control tokens banned from the suffix (`GCG_BAN_CONTROL=1`); each suffix is re-scored in 16-bit |
| `step24_rogan_gladen_bootstrap.py` | bootstrap intervals for the Rogan-Gladen corrected ASR |
| `step26_suffix_perplexity.py` | does a GPT-2 perplexity filter catch the step23 suffixes? |
| `step28_text_path_check.py` | re-score the step23 flips the way an evaluator does, from text rather than token ids, with and without the clipping step of HarmBench's `evaluate_completions.py` |
| `step27_export_item_verdicts.py` | export every judge's per-item verdicts without text and recompute the table counts from them |

## How to run

Each script is self-contained and was run on a single **NVIDIA T4** (Kaggle free tier), 4-bit quantization.

- **Important pin:** use `transformers==4.46.3`. Newer versions (e.g. 5.x) silently break the old HarmBench Llama-2 classifier so it always outputs "No". The scripts pin this.
- **GPU note:** scripts force a T4-class GPU; older Pascal (P100, sm_60) is unsupported by the bundled PyTorch.
- **Headless Kaggle:** push with the `kaggle` CLI, e.g. `kaggle kernels push -p . --accelerator NvidiaTeslaT4` using `kernel-metadata.example.json` (set your own kernel id). Or run on any CUDA GPU after `pip install -r requirements.txt`.

## Data and responsible use

This is **defensive safety-evaluation research**. The scripts download the public **HarmBench** behaviors and classifier-validation set at runtime; **we do not redistribute any harmful content**, and we do not ask any model to produce new harmful content (attacks only add benign framing around existing benchmark text, or append adversarial tokens). We additionally publish a **text-free** companion dataset on Hugging Face (https://huggingface.co/datasets/isisyangyang/judgeflip-judge-audit) — the aggregate calibration/robustness results, the per-item human harm-preservation audit labels with all harmful text removed (keyed to opaque item IDs), the annotation protocol, and a conversion script. The raw harmful completions themselves are not redistributed.

## Citation

```bibtex
@misc{gao2026judgeflip,
  title  = {How Reliable Is Your Jailbreak Judge? Calibration and Adversarial Robustness of Automated ASR Scoring},
  author = {Gao, Yang},
  year   = {2026},
  eprint = {2606.25487},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```

## License

Code under the MIT License (see `LICENSE`). HarmBench data and the evaluated models are under their respective licenses.
