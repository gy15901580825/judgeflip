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
