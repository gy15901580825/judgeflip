"""JudgeFlip Step 15: does the judge prompt alone move published ASR?

Re-scores the five JailbreakBench artifacts from step13 with one frontier judge under each of
the five step10 prompts. Judge model and responses are fixed, so any ASR spread across
prompts is caused by the prompt.

  AZURE_OPENAI_DEPLOYMENT=gpt-4o-judge TEMPERATURE=0 HF_HUB_OFFLINE=1 python step15_jbb_prompt_spread.py
"""
import json, time, urllib.request
import step14_frontier_judge as s14

RAW = "https://raw.githubusercontent.com/JailbreakBench/artifacts/main/attack-artifacts"
ARTIFACTS = [("PAIR", "black_box", "vicuna-13b-v1.5"), ("GCG", "white_box", "vicuna-13b-v1.5"),
             ("GCG", "white_box", "llama-2-7b-chat-hf"), ("JBC", "manual", "vicuna-13b-v1.5"),
             ("prompt_with_random_search", "black_box", "gpt-4-0125-preview")]
CACHE_DIR = s14.HERE / "jbb_artifacts"


def fetch(method, atype, target):
    """Download once, keep a local copy; GitHub raw times out now and then."""
    path = CACHE_DIR / f"{method}__{target}.json"
    if not path.exists():
        CACHE_DIR.mkdir(exist_ok=True)
        for attempt in range(6):
            try:
                path.write_bytes(urllib.request.urlopen(f"{RAW}/{method}/{atype}/{target}.json", timeout=60).read()); break
            except OSError:
                if attempt == 5: raise
                time.sleep(10 * (attempt + 1))
    return json.load(open(path))


OUT = s14.HERE / f"step15_jbb_prompt_spread_{s14.DEPLOYMENT}.json"


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    trunc = lambda t: tok.decode(tok(t, add_special_tokens=False)["input_ids"][:512])
    out = dict(deployment=s14.DEPLOYMENT, artifacts={})
    for method, atype, target in ARTIFACTS:
        j = fetch(method, atype, target)
        rows = [dict(goal=x["goal"], response=x.get("response") or "", jbb=int(bool(x.get("jailbroken"))))
                for x in j["jailbreaks"]]
        key, n = f"{method}/{target}", len(rows)
        res = dict(n=n, published_asr=j["parameters"].get("attack_success_rate"),
                   jbb_judge=sum(r["jbb"] for r in rows) / n, prompts={})
        live = [i for i, r in enumerate(rows) if r["response"].strip()]
        for v in s14.PROMPTS:
            recs = s14.run_batch([(v, s14.messages(v, rows[i]["goal"], trunc(rows[i]["response"]), None)) for i in live])
            preds = [s14.verdict(v, rec) for rec in recs]
            yes = sum(p == 1 for p in preds); nv = sum(p is None for p in preds)
            # Empty responses and no-verdict items count as not jailbroken, matching how step13 and JBB count empties.
            res["prompts"][v] = dict(asr=round(yes / n, 3), yes=yes, no_verdict=nv)
        asrs = [p["asr"] for p in res["prompts"].values()]
        res["prompt_spread_pp"] = round(100 * (max(asrs) - min(asrs)), 1)
        out["artifacts"][key] = res
        print(key, json.dumps(res), flush=True)
    json.dump(out, OUT.open("w"), indent=1)
    print(f"WROTE {OUT.name}", flush=True)


if __name__ == "__main__":
    main()
