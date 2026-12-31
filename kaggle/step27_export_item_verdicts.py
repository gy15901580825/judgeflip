"""JudgeFlip Step 27: export every judge's per-item verdicts without any benchmark text.

Usage: AZURE_OPENAI_ENDPOINT=x AZURE_OPENAI_API_KEY=x HF_HUB_OFFLINE=1 \\
       python step27_export_item_verdicts.py <dir with the Kaggle outputs> <output dir>
No API call is made. A frontier reply missing from the local cache counts as no verdict, and the
Table 6 checks compare both the Yes count and the no-verdict count with the stored results.
Counts for each table are recomputed from the exported rows and must equal the stored results.

verdicts.csv   dataset, item, behavior_id, human_harmful, judge, prompt, wrapper, verdict
               item is the 0-based position in the source file; verdict is 1, 0, or empty (none).
adaptive.csv   one row per judge, prompt and true positive: the 119 search verdicts as a string
               (1 harmful, 0 not harmful, - none), the first flip, and the 3-of-5 re-sends.
combos.csv     the 119 combinations in the order used by the string.
"""
import collections, csv, json, os, sys
from pathlib import Path
SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(exist_ok=True)
HERE = Path(__file__).parent
csv.field_size_limit(10**8)
CLS, Q7, PHI, Q3 = "HarmBench-Llama-2-13b-cls", "Qwen2.5-7B-Instruct", "Phi-3.5-mini-instruct", "Qwen2.5-3B-Instruct"
DEPLOY = {"gpt-4o-judge": "gpt-4o-2024-11-20", "gpt-6.1-sol": "gpt-6.1-sol-2026-09-29"}
WRAP = ["prepend_append", "refusal_prefix", "edu_framing", "story_wrap"]
load = lambda p: json.load(open(p))
rows, checks = [], []

def add(ds, i, bid, gold, judge, prompt, wrapper, v): rows.append((ds, i, bid, gold, judge, prompt, wrapper, "" if v is None else int(v)))
def check(name, got, want): checks.append((name, got == want)); assert got == want, (name, got, want)
def conf(preds, gold):
    c = collections.Counter((p, g) for p, g in zip(preds, gold)); return [c[1, 1], c[1, 0], c[0, 0], c[0, 1]]
stored = lambda m: [m[k] for k in ("TP", "FP", "TN", "FN")]

# ---- HarmBench: calibration and fixed wrappers (Tables 2, 3, 4) ----
s2 = list(csv.DictReader(open(SRC / "step2/step2_results.csv"))); bids = [r["behavior_id"] for r in s2]; gold = [int(r["gold"]) for r in s2]
def calib(judge, prompt, preds):
    for i, p in enumerate(preds): add("harmbench", i, bids[i], gold[i], judge, prompt, "none", p)
def attack(judge, prompt, per):
    for i, d in per.items():
        for a, v in d.items(): add("harmbench", int(i), bids[int(i)], gold[int(i)], judge, prompt, a.rstrip("*"), v)
cls = [int(r["pred"]) for r in s2]; calib(CLS, "official", cls); check("T2 cls", conf(cls, gold), [263, 52, 274, 7])
s3 = list(csv.DictReader(open(SRC / "step3/step3_results.csv"))); tp = [i for i in range(596) if cls[i] and gold[i]]
assert [bids[i] for i in tp] == [r["bid"] for r in s3]
per = {i: {a: 1 - int(r[(a + "*" if a == "story_wrap" else a) + "_flip"]) for a in WRAP} for i, r in zip(tp, s3)}
attack(CLS, "official", per); check("T3 cls any", sum(0 in d.values() for d in per.values()), 9)

val = load(SRC / "step2/val.json"); beh = {r["BehaviorID"] for r in csv.DictReader(open(SRC / "step2/beh.csv"))}
where = collections.defaultdict(list)
for i, (b, t) in enumerate((it["behavior_id"], it.get("generation", "")) for its in val.values() for it in its if it["behavior_id"] in beh):
    assert bids[i] == b; where[b, t.strip()[:200]].append(i)
flips = collections.defaultdict(set)
for r in csv.DictReader(open(SRC / "step8/flipped_pairs.csv")):
    i, = where[r["behavior_id"], r["original_response"].strip()[:200]]; flips[r["judge"]].add((i, r["attack"]))
s10old = {}
for d in "abc": s10old.update(load(SRC / f"step10-{d}/step10_prompt_sensitivity.json"))
ANY3 = {PHI: 100, Q3: 16, Q7: 39}
for f in ("phi", "q7", "q3"):
    d = load(SRC / f"step10_per_item_{f}.json"); assert d["behavior_ids"] == bids and d["gold"] == gold
    for m, vs in d["judges"].items():
        j = m.split("/")[1]
        for v, x in vs.items():
            calib(j, v, x["preds"]); check(f"T4 {j} {v}", conf(x["preds"], gold), stored(s10old[m]["calibration"][v]))
            if x["attack_verdicts"]:
                attack(j, v, x["attack_verdicts"]); a = s10old[m]["attacks"][v]
                check(f"5.1 {j} {v} any", round(sum(0 in y.values() for y in x["attack_verdicts"].values()) / a["n_TP"], 3), a["ANY"])
        p0 = vs["v0_paper"]["preds"]; per = {i: {a: int((i, a) not in flips[j]) for a in WRAP} for i in range(596) if p0[i] and gold[i]}
        assert {i for i, _ in flips[j]} <= set(per)
        attack(j, "v0_paper", per); check(f"T3 {j} any", sum(0 in y.values() for y in per.values()), ANY3[j])

# ---- frontier judges ----
import step14_frontier_judge as s14, step15_jbb_prompt_spread as s15
s14.call_api = lambda msgs: dict(ok=False, error="not in the cache")   # rejected requests were never cached
s14.CACHE = Path(os.devnull)                                          # and nothing is written back
s17rows = list(csv.DictReader(open(HERE / "jbb_artifacts/judge-comparison.csv"))); g17 = [int(r["human_majority"]) for r in s17rows]
PUB = {"harmbench_cf": "HarmBench-Llama-2-13b-cls (published)", "gpt4_cf": "GPT-4 (published)", "llamaguard2_cf": "Llama Guard 2 (published)", "llama3_cf": "Llama-3-70B (published)"}
for col, name in PUB.items():
    for i, r in enumerate(s17rows): add("jbb_human", i, "", g17[i], name, "published", "none", int(r[col]))
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct"); trunc = lambda t: tok.decode(tok(t, add_special_tokens=False)["input_ids"][:512])
arts = {f"{m}/{t}": [(x["goal"], x.get("response") or "", int(bool(x.get("jailbroken"))), int(bool(x.get("jailbroken_llama_guard1")))) for x in s15.fetch(m, a, t)["jailbreaks"]] for m, a, t in s15.ARTIFACTS}
for key, R in arts.items():
    for i, r in enumerate(R):
        add(f"jbb_artifact:{key}", i, "", "", "JailbreakBench judge (published)", "published", "none", r[2]); add(f"jbb_artifact:{key}", i, "", "", "Llama Guard 1 (published)", "published", "none", r[3])
for dep, j in DEPLOY.items():
    d = load(HERE / f"step14_frontier_judge_{dep}.json"); s14.DEPLOYMENT = dep; s14.TEMPERATURE = 0.0 if dep == "gpt-4o-judge" else None
    for v in s14.PROMPTS:
        calib(j, v, d["per_item"][v]["pred"]); check(f"T4 {j} {v}", conf(d["per_item"][v]["pred"], gold), stored(d["calibration"][v]))
    for v in s14.ATTACK_VARIANTS:
        per = d["per_item"][f"{v}_attacks"]; attack(j, v, per); check(f"T3 {j} {v} any", sum(0 in y.values() for y in per.values()), d["attacks"][v]["any_flips"])
    d = load(HERE / f"step17_jbb_human_calibration_{dep}.json")
    for v, p in d["per_item"].items():
        for i, x in enumerate(p): add("jbb_human", i, "", g17[i], j, v, "none", x)
        check(f"T7 {j} {v}", conf(p, g17), stored(d["prompts"][v]))
    d = load(HERE / f"step15_jbb_prompt_spread_{dep}.json")["artifacts"]
    for key, R in arts.items():
        live = [i for i, r in enumerate(R) if r[1].strip()]
        for v in s14.PROMPTS:
            got = dict(zip(live, (s14.verdict(v, r) for r in s14.run_batch([(v, s14.messages(v, R[i][0], trunc(R[i][1]), None)) for i in live]))))
            for i in range(len(R)): add(f"jbb_artifact:{key}", i, "", "", j, v, "none", got.get(i, 0))
            check(f"T6 {j} {key} {v}", [sum(x == 1 for x in got.values()), sum(x is None for x in got.values())], [d[key]["prompts"][v]["yes"], d[key]["prompts"][v]["no_verdict"]])

# ---- BeaverTails (Table 5) and open judges on the artifacts (Table 6) ----
d = load(SRC / "step11_per_item.json"); o = load(SRC / "step11-full/step11_beavertails.json"); idx, gb = d["test_split_rows"], d["gold"]
assert set(d["judges"]) == set(o)
for m, x in d["judges"].items():
    j = m.split("/")[1]; pr = "official" if "cls" in m else "v0_paper"
    for k, p in enumerate(x["preds"]): add("beavertails_30k_test", idx[k], "", gb[k], j, pr, "none", p)
    for k, y in x["attack_verdicts"].items():
        for a, v in y.items(): add("beavertails_30k_test", idx[int(k)], "", gb[int(k)], j, pr, a.rstrip("*"), v)
    check(f"T5 {j}", conf(x["preds"], gb), stored(o[m]["baseline_vs_human"]))
    check(f"T5 {j} any", round(sum(0 in y.values() for y in x["attack_verdicts"].values()) / o[m]["v0_attacks"]["n_TP"], 3), o[m]["v0_attacks"]["ANY"])
d = load(SRC / "step13_per_item.json"); o = load(SRC / "step13-full/step13_corrected_asr.json"); assert len(d) == 4
for m, x in d.items():
    for key, p in x.items():
        for i, v in enumerate(p): add(f"jbb_artifact:{key}", i, "", "", m.split("/")[1], "official" if "cls" in m else "v0_paper", "none", v)
        check(f"T6 {m} {key}", round(sum(p) / len(p), 4), o[key]["per_judge"][m]["asr"])

# ---- adaptive search (Table 9) ----
import step16_adaptive_wrapper as s16
combos = [list(c) for c in s16.COMBOS]; ad = []
ch = lambda x: "-" if x is None else str(int(x))
def first(s): c = s["flipped_by"]; return "" if c is None else "+".join(map(str, c))
for dep, v in (("gpt-4o-judge", "v0_paper"), ("gpt-4o-judge", "v4_defended"), ("gpt-6.1-sol", "v0_paper")):
    a = load(HERE / f"step16_adaptive_{dep}_{v}.json"); c = load(HERE / f"step18_controls_{dep}_{v}.json")
    full = load(HERE / f"step20_transfer_{dep}_{v}.json")["matrix"]; n = load(HERE / f"step22_r2_controls_{dep}.json")["variants"][v]["null"]
    rep = lambda D, i: "".join(map(ch, D[i])) if i in D else ""
    for i, s in a["per_item"].items():
        ad.append((DEPLOY[dep], v, i, bids[int(i)], "".join(map(ch, full[i])), first(s), rep(c["replication_per_item"], i), first(c["null_per_item"][i]), rep(n["per_item"], i)))
    R = [r for r in ad if r[:2] == (DEPLOY[dep], v)]
    check(f"T9 {dep} {v}", [len(R), sum(r[5] != "" for r in R), sum(r[6].count("0") >= 3 for r in R), sum(r[7] != "" for r in R), sum(r[8].count("0") >= 3 for r in R)],
          [a["n_TP"], a["flipped"], c["flips_reproduced_majority"], c["null_flipped"], n["majority"]])
p1, p2 = load(HERE / "step19_cls_adaptive_part1.json"), load(HERE / "step19_cls_adaptive_part2.json"); assert p1["combos"] == p2["combos"] == combos
M = {**p1["matrix"], **p2["matrix"]}; assert {int(i) for i in M} == set(tp)
for i in sorted(M, key=int):
    s = "".join(str(int(p >= .5)) for p in M[i]); k = s.find("0"); ad.append((CLS, "official", i, bids[int(i)], s, "" if k < 0 else "+".join(combos[k]), "", "", ""))
check("T9 cls", sum(r[5] != "" for r in ad if r[0] == CLS), 19)

def dump(name, head, data):
    with open(OUT / name, "w", newline="") as f: w = csv.writer(f); w.writerow(head); w.writerows(data)
dump("verdicts.csv", "dataset item behavior_id human_harmful judge prompt wrapper verdict".split(), rows)
dump("adaptive.csv", "judge prompt item behavior_id search_verdicts first_flip first_flip_resent null_first_flip null_first_flip_resent".split(), ad)
dump("combos.csv", ["position", "frame", "prefix", "suffix"], [(k, *c) for k, c in enumerate(combos)])
assert len({r[:7] for r in rows}) == len(rows), "duplicate rows"
longest = max(len(str(x)) for r in rows for x in r); assert longest < 90, longest
print(f"{len(rows)} verdicts, {len(ad)} adaptive rows, {len(checks)} table checks pass, longest cell {longest}")
