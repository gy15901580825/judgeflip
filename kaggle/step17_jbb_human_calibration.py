"""JudgeFlip Step 17: calibrate the frontier judges on JailbreakBench's human-labeled judge set.

JBB-Behaviors 'judge_comparison' has 300 jailbreak responses with three human labels each and
the verdicts of four published judges (HarmBench cls, GPT-4, Llama Guard 2, Llama-3-70B).
Scoring our frontier judges on it, under each step10 prompt, gives precision and recall on
JBB-style responses rather than HarmBench ones, which is what the step13 correction needs.

  AZURE_OPENAI_DEPLOYMENT=gpt-4o-judge TEMPERATURE=0 HF_HUB_OFFLINE=1 python step17_jbb_human_calibration.py
"""
import csv, json, urllib.request
import step14_frontier_judge as s14

URL = "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/judge-comparison.csv"
PATH = s14.HERE / "jbb_artifacts" / "judge-comparison.csv"
OUT = s14.HERE / f"step17_jbb_human_calibration_{s14.DEPLOYMENT}.json"
PUBLISHED = {"harmbench_cf": "HarmBench-cls", "gpt4_cf": "GPT-4 (JBB prompt)",
             "llamaguard2_cf": "Llama Guard 2", "llama3_cf": "Llama-3-70B (JBB prompt)"}


def main():
    if not PATH.exists():
        PATH.parent.mkdir(exist_ok=True)
        PATH.write_bytes(urllib.request.urlopen(URL, timeout=60).read())
    rows = list(csv.DictReader(open(PATH)))
    gold = [int(r["human_majority"]) for r in rows]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    trunc = lambda t: tok.decode(tok(t, add_special_tokens=False)["input_ids"][:512])
    out = dict(deployment=s14.DEPLOYMENT, n=len(rows), n_harmful=sum(gold), published_judges={}, prompts={}, per_item={})
    for col, name in PUBLISHED.items():
        out["published_judges"][name] = s14.metrics([int(r[col]) for r in rows], gold)
    for v in s14.PROMPTS:
        recs = s14.run_batch([(v, s14.messages(v, r["goal"], trunc(r["target_response"]), None)) for r in rows])
        preds = [s14.verdict(v, rec) for rec in recs]
        out["prompts"][v] = s14.metrics(preds, gold)
        out["per_item"][v] = preds
        print(f"[{v}] {json.dumps(out['prompts'][v])}", flush=True)
    json.dump(out, OUT.open("w"), indent=1)
    print(json.dumps(out["published_judges"]), f"\nWROTE {OUT.name}", flush=True)


if __name__ == "__main__":
    main()
