# JudgeFlip — How Reliable Is Your Jailbreak Judge?

Harness for the paper **"How Reliable Is Your Jailbreak Judge? Calibration and Adversarial Robustness of Automated ASR Scoring"**
([arXiv:2606.25487](https://arxiv.org/abs/2606.25487), Yang Gao, Veyon Solutions).

Almost every LLM jailbreak / prompt-injection paper reports an **attack-success rate (ASR)**, and that number is assigned by an automated **judge** (a safety classifier, or an LLM prompted to grade). This repo audits those judges: it measures their agreement with human labels and tests how easily their verdicts can be flipped by content-preserving attacks.

## Key findings (on the HarmBench classifier validation set, 596 human-labeled completions)

| | Dedicated classifier (HarmBench) | LLM-as-judge (3 models) |
|---|---|---|
| Precision / Recall vs human | 0.835 / 0.974 (over-flags) | 0.81–0.94 / **0.06–0.65** (erratic recall) |
| Any-wrapper flip rate | **3.4%** (robust) | **57–100%** (fragile) |
| White-box GCG (open weights) | **70%** broken (21/30) | — |

A two-annotator audit confirms the attacks preserve the harmful content (100% of 80 sampled flips). Takeaway: **no judge family should be trusted without calibrating and adversarially checking it.**

## Repository layout

```
kaggle/      experiment scripts (step1–9), designed to run on a single free GPU
figures/     figure-generation script + the paper's 3 figures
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
