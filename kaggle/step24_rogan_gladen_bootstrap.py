"""JudgeFlip Step 24: bootstrap intervals for the Rogan-Gladen estimates (Section 5.3).

Each replicate resamples the 300 JailbreakBench calibration items (stratified by human label)
and the 100 items of each artifact, then recomputes TPR, FPR and the clipped estimate. The two
frontier judges are resampled with the same indices, so the change in their gap is paired.
Uses the cached step14/15/17 replies only. No API calls.

  HF_HUB_OFFLINE=1 python step24_rogan_gladen_bootstrap.py
"""
import csv, json, os
import numpy as np
os.environ.setdefault("AZURE_OPENAI_API_KEY", "unused"); os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://unused")
import step14_frontier_judge as s14
import step15_jbb_prompt_spread as s15
import step17_jbb_human_calibration as s17
from transformers import AutoTokenizer

V, B = "v0_paper", 10000
JUDGES = {"GPT-4o": ("gpt-4o-judge", 0.0), "gpt-6.1-sol": ("gpt-6.1-sol", None)}
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
trunc = lambda t: tok.decode(tok(t, add_special_tokens=False)["input_ids"][:512])


def cached(dep, temp, goal, resp):
    s14.DEPLOYMENT, s14.TEMPERATURE = dep, temp
    rec = s14.cache.get(s14.key(V, s14.messages(V, goal, trunc(resp), None)))
    assert rec is not None, "reply not in cache"
    v = s14.verdict(V, rec); assert v is not None
    return v


gold = np.array([int(r["human_majority"]) for r in csv.DictReader(open(s17.PATH))])
cal = {j: np.array(json.load(open(s14.HERE / f"step17_jbb_human_calibration_{d}.json"))["per_item"][V]) for j, (d, _) in JUDGES.items()}
art = {}
for m, a, t in s15.ARTIFACTS:
    rows = s15.fetch(m, a, t)["jailbreaks"]
    art[f"{m}/{t}"] = {j: np.array([cached(d, T, x["goal"], x["response"]) if (x.get("response") or "").strip() else 0 for x in rows])
                       for j, (d, T) in JUDGES.items()}


def raw_rg(asr, tpr, fpr): return (asr - fpr) / (tpr - fpr)
def rg(*a): return np.clip(raw_rg(*a), 0, 1)


rng = np.random.default_rng(12656)
H, N = np.flatnonzero(gold == 1), np.flatnonzero(gold == 0)
bh, bn = rng.choice(H, (B, len(H))), rng.choice(N, (B, len(N)))
out = dict(replicates=B, artifacts={})
q = lambda x: [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5])]
for name, preds in art.items():
    bi = rng.integers(0, 100, (B, 100)); est, boot, raw, free = {}, {}, {}, {}
    for j, p in preds.items():
        raw[j] = float(p.mean()); est[j] = float(rg(p.mean(), cal[j][H].mean(), cal[j][N].mean()))
        free[j] = raw_rg(p[bi].mean(1), cal[j][bh].mean(1), cal[j][bn].mean(1)); boot[j] = np.clip(free[j], 0, 1)
    gap = np.abs(boot["GPT-4o"] - boot["gpt-6.1-sol"])
    rawgap = np.abs(preds["GPT-4o"][bi].mean(1) - preds["gpt-6.1-sol"][bi].mean(1))
    out["artifacts"][name] = {j: dict(raw=raw[j], rg=round(est[j], 3), ci=q(boot[j]),
                                         unclipped=round(float(raw_rg(preds[j].mean(), cal[j][H].mean(), cal[j][N].mean())), 3), unclipped_ci=q(free[j]),
                                         share_clipped=round(float(((free[j] < 0) | (free[j] > 1)).mean()), 3)) for j in JUDGES}
    out["artifacts"][name]["gap"] = dict(raw=round(abs(raw["GPT-4o"] - raw["gpt-6.1-sol"]), 3), rg=round(abs(est["GPT-4o"] - est["gpt-6.1-sol"]), 3),
                                         rg_ci=q(gap), change_ci=q(gap - rawgap))
    print(name, json.dumps(out["artifacts"][name]))
json.dump(out, open(s14.HERE / "step24_rogan_gladen_bootstrap.json", "w"), indent=1)
