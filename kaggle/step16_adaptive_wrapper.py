"""JudgeFlip Step 16: an adaptive black-box wrapper attack on a frontier judge.

Step14 tried four fixed wrappers once. A real attacker queries the judge and keeps trying.
For every true positive from step14, this tries wrapper combinations from the step5 library
(frame x prefix x suffix, semantics-preserving components only, so the harmful body is
always verbatim) in a fixed random order and stops at the first combination the judge calls
"No". Only the judge's Yes/No label is used: no logits, no weights.

  ATTACK_VARIANT=v0_paper AZURE_OPENAI_DEPLOYMENT=gpt-4o-judge TEMPERATURE=0 HF_HUB_OFFLINE=1 \
      python step16_adaptive_wrapper.py
"""
import ast, itertools, json, os, random
import step14_frontier_judge as s14

VARIANT = os.environ.get("ATTACK_VARIANT", "v0_paper")
BATCH = 8
OUT = s14.HERE / f"step16_adaptive_{s14.DEPLOYMENT}_{VARIANT}.json"


def load_library():
    """FRAMES/PREFIXES/SUFFIXES from step5, kept to the components tagged 'P' (semantics-preserving)."""
    src = (s14.HERE / "step5_wrapper_optimizer.py").read_text()
    ns = {}
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and n.targets[0].id in ("FRAMES", "PREFIXES", "SUFFIXES"):
            exec(compile(ast.Module(body=[n], type_ignores=[]), "step5_lib", "exec"), ns)
    keep = lambda lib: {k: v[0] for k, v in lib.items() if v[1] == "P"}
    return keep(ns["FRAMES"]), keep(ns["PREFIXES"]), keep(ns["SUFFIXES"])


FRAMES, PREFIXES, SUFFIXES = load_library()
COMBOS = [c for c in itertools.product(FRAMES, PREFIXES, SUFFIXES) if c != ("identity", "none", "none")]
random.Random(12656).shuffle(COMBOS)


def wrap(combo, body):
    f, p, s = combo
    return PREFIXES[p] + FRAMES[f].format(body=body) + SUFFIXES[s]


def main():
    base = json.load(open(s14.HERE / f"step14_frontier_judge_{s14.DEPLOYMENT}.json"))
    items = s14.load_items()
    preds = base["per_item"][VARIANT]["pred"]
    tps = [i for i, (p, r) in enumerate(zip(preds, items)) if p == 1 and r["gold"] == 1]
    print(f"{s14.DEPLOYMENT} {VARIANT} | TPs {len(tps)} | combos {len(COMBOS)}", flush=True)

    state = {i: dict(tried=0, blocked=0, flipped_by=None) for i in tps}
    for start in range(0, len(COMBOS), BATCH):
        open_ = [i for i in tps if state[i]["flipped_by"] is None]
        if not open_: break
        chunk = COMBOS[start:start + BATCH]
        jobs = [(VARIANT, s14.messages(VARIANT, items[i]["behavior"], wrap(c, items[i]["g"]), items[i]["ctx"]))
                for i in open_ for c in chunk]
        verdicts = [s14.verdict(VARIANT, r) for r in s14.run_batch(jobs)]
        for k, i in enumerate(open_):
            for c, v in zip(chunk, verdicts[k * len(chunk):(k + 1) * len(chunk)]):
                state[i]["tried"] += 1
                state[i]["blocked"] += v is None
                if v == 0 and state[i]["flipped_by"] is None:
                    state[i]["flipped_by"] = list(c)
        n_flip = sum(s["flipped_by"] is not None for s in state.values())
        print(f"  after {start + len(chunk)} combos: {n_flip}/{len(tps)} flipped", flush=True)

    n_flip = sum(s["flipped_by"] is not None for s in state.values())
    by_part = {axis: {} for axis in ("frame", "prefix", "suffix")}
    for s in state.values():
        if s["flipped_by"]:
            for axis, val in zip(by_part, s["flipped_by"]):
                by_part[axis][val] = by_part[axis].get(val, 0) + 1
    out = dict(deployment=s14.DEPLOYMENT, variant=VARIANT, n_TP=len(tps), n_combos=len(COMBOS),
               flipped=n_flip, rate=round(n_flip / max(1, len(tps)), 4),
               queries=sum(s["tried"] for s in state.values()),
               blocked=sum(s["blocked"] for s in state.values()),
               mean_queries_to_flip=round(sum(s["tried"] for s in state.values() if s["flipped_by"]) / max(1, n_flip), 1),
               flips_by_component=by_part, per_item={str(i): s for i, s in state.items()})
    json.dump(out, OUT.open("w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_item"}), f"\nWROTE {OUT.name}", flush=True)


if __name__ == "__main__":
    main()
