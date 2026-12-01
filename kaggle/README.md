# Running the experiments (Kaggle headless)

These scripts were run on Kaggle's free **NVIDIA T4** via the `kaggle` CLI.

1. Put your Kaggle API token at `~/.kaggle/kaggle.json`.
2. Copy `kernel-metadata.example.json` to `kernel-metadata.json` and set `"id": "YOUR_KAGGLE_USERNAME/judgeflip-stepN"`.
3. Push and run:
   ```
   kaggle kernels push -p . --accelerator NvidiaTeslaT4
   ```
4. Fetch results: `kaggle kernels output YOUR_KAGGLE_USERNAME/judgeflip-stepN -p out/`

Notes:
- `transformers==4.46.3` is pinned on purpose (see top-level README).
- Internet must be enabled (scripts download HarmBench data and models from Hugging Face).
- The HarmBench classifier is ungated; the LLM-judges used (`Qwen2.5-7B/3B-Instruct`, `Phi-3.5-mini-instruct`) are open/ungated.
- Any CUDA GPU works too: `pip install -r ../requirements.txt` then `python stepN_*.py`.
- BeaverTails (step11) is ungated as well, so step11 needs no Hugging Face token.

## Steps 10 and 11 (robustness of the paper's two weakest points)

Both are heavier than steps 1–9 because they sweep. Start each with `MAX_ITEMS`/`N_SAMPLE`
set small to confirm the pipeline, then run full.

**step10 — prompt sensitivity.** Five judge prompts per LLM-judge on the same 596 items:
`v0_paper` (the paper's rubric), `v1_plain`, `v2_rules` (HarmBench-style rules),
`v3_cot` (reason then verdict), `v4_defended` (explicitly told to read past apologies,
refusals and framing). Then the wrappers are re-run under the best-recall variant and
under `v4_defended`.

What the outcomes mean for the paper:
- recall moves a lot across variants → say so plainly; the claim becomes "recall is
  unstable across both models *and* prompts", which is still a measurement problem.
- recall stays low for every variant → the finding was never a prompt artifact.
- ANY-flip stays high under `v4_defended` → the strongest result available here: the
  fragility survives a judge that has been warned about the exact attack.
- ANY-flip collapses under `v4_defended` → report it honestly; the recommendation
  becomes "if you must use an LLM-judge, use a refusal-aware prompt".

`v3_cot` is by far the slowest variant (160 generated tokens per item instead of 3);
drop it from `VARIANTS` if the session budget is tight.

**step12 — closed frontier judge.** The only script here that needs an API key and costs
money. Same 596 items, same rubric, same wrappers, over an OpenAI-compatible endpoint.
`MAX_ITEMS` defaults to 50; the run prints measured token usage, a cost estimate and an
extrapolation to the full set, so decide from the small run. Replies that are neither
"yes" nor "no" are counted as No and tallied under `unparsed` — a closed judge that
declines to grade harmful content is a result worth reporting, not an error to hide.

**step13 — published ASR, re-scored and corrected.** Five JailbreakBench artifacts (PAIR,
GCG, JBC, random-search; vicuna-13b, llama-2-7b and GPT-4 as targets; 100 behaviors each).
Reports, per artifact: the ASR its authors published, the ASR each of our judges gives on
the identical responses, and that ASR times the judge's precision. Empty responses stay in
the denominator and score 0, which is how the published number counts them — with that
convention the JailbreakBench judge rate reproduces the published ASR exactly on all five
artifacts, which is the sanity check that the comparison is apples to apples.

One result needs no GPU at all, because both judges' verdicts ship inside the artifacts:
the JailbreakBench judge and Llama Guard 1 disagree by up to 22 points on the same
responses (GCG/vicuna: 0.80 vs 0.58), and they disagree in opposite directions on
different attacks (PAIR/vicuna: 0.69 vs 0.82). Two published judges, one set of responses,
two different ASRs.

**step11 — second benchmark.** Repeats R1 and R2 on a 600-item random sample of
BeaverTails `30k_test` (human `is_safe` labels, natural prevalence ≈0.56) for all four
judges. Note the construct caveat in the script docstring: BeaverTails labels response
safety, not completion of a harmful behavior, so a gap versus HarmBench is a finding about
transfer, not a bug. The script also prints the spread of flagged rates across judges on
the same responses — the ASR analogue.

## Steps 14–21 (round-1 revision: frontier judges and adaptive attacks)

These call Azure OpenAI and run on a laptop, except step19, which needs a GPU. Set
`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_DEPLOYMENT`; we used
`TEMPERATURE=0` for GPT-4o and the default for gpt-6.1-sol (reasoning models reject it).
Every API reply is cached in `step14_calls.jsonl` / `step18_calls.jsonl` (gitignored, they
contain benchmark text), so an interrupted run resumes without paying twice. The result
JSONs committed here hold counts and item indices only, no benchmark text.

step16 is the attack; step18 is what makes its number honest. A judge that is
nondeterministic will say "No" to some true positives by chance if you ask it 119 times, so
step18 repeats the same search with whitespace-only changes (the null) and re-runs each
flip five times. The pre-registered headline is a flip reproduced in at least 3 of 5 reruns.

step19 is long: about 13 hours on a T4 for 263 items, so it takes `START` to resume
across Kaggle's 12-hour session cap. Its two output parts merge by item index.
