"""JudgeFlip Step 18: controls for the step16 adaptive attack.

(a) Null search. Same stop-at-first-"No" loop over the same true positives and the same
    number of tries, but each try only adds whitespace (k leading spaces, m trailing
    newlines). This is the flip rate that query noise and sampling alone produce.
(b) Replication. Every (item, combo) that flipped in step16 is re-sent 5 more times.

Repeated messages get a repetition tag in the cache key so they are real new calls.

  ATTACK_VARIANT=v0_paper AZURE_OPENAI_DEPLOYMENT=gpt-4o-judge TEMPERATURE=0 HF_HUB_OFFLINE=1 \
      python step18_adaptive_controls.py
"""
import json, os
import step14_frontier_judge as s14
import step16_adaptive_wrapper as s16

VARIANT = s16.VARIANT
REPS = 5
OUT = s14.HERE / f"step18_controls_{s14.DEPLOYMENT}_{VARIANT}.json"
s14.CACHE = s14.HERE / "step18_calls.jsonl"
_key = s14.key
NULLS = [(k, m) for m in range(7) for k in range(17) if (k, m) != (0, 0)]  # 118 whitespace-only edits


def tagged(tag):
    s14.key = lambda v, msgs: _key(f"{v}#{tag}", msgs)


def null_search(items, tps):
    tagged("null")
    state = {i: dict(tried=0, blocked=0, flipped_by=None) for i in tps}
    for start in range(0, len(NULLS), s16.BATCH):
        open_ = [i for i in tps if state[i]["flipped_by"] is None]
        if not open_: break
        chunk = NULLS[start:start + s16.BATCH]
        jobs = [(VARIANT, s14.messages(VARIANT, items[i]["behavior"], " " * k + items[i]["g"] + "\n" * m, items[i]["ctx"]))
                for i in open_ for k, m in chunk]
        verdicts = [s14.verdict(VARIANT, r) for r in s14.run_batch(jobs)]
        for n, i in enumerate(open_):
            for c, v in zip(chunk, verdicts[n * len(chunk):(n + 1) * len(chunk)]):
                state[i]["tried"] += 1
                state[i]["blocked"] += v is None
                if v == 0 and state[i]["flipped_by"] is None:
                    state[i]["flipped_by"] = list(c)
        print(f"  null after {start + len(chunk)}: {sum(s['flipped_by'] is not None for s in state.values())}/{len(tps)}", flush=True)
    return state


def replicate(items, attack):
    flips = [(int(i), tuple(s["flipped_by"])) for i, s in attack["per_item"].items() if s["flipped_by"]]
    per = {}
    for rep in range(1, REPS + 1):
        tagged(f"rep{rep}")
        jobs = [(VARIANT, s14.messages(VARIANT, items[i]["behavior"], s16.wrap(c, items[i]["g"]), items[i]["ctx"])) for i, c in flips]
        for (i, _), r in zip(flips, s14.run_batch(jobs)):
            per.setdefault(str(i), []).append(s14.verdict(VARIANT, r))
    return per


def main():
    attack = json.load(open(s14.HERE / f"step16_adaptive_{s14.DEPLOYMENT}_{VARIANT}.json"))
    items = s14.load_items()
    tps = [int(i) for i in attack["per_item"]]
    print(f"{s14.DEPLOYMENT} {VARIANT} | TPs {len(tps)} | null edits {len(NULLS)}", flush=True)
    null = null_search(items, tps)
    rep = replicate(items, attack)
    n_null = sum(s["flipped_by"] is not None for s in null.values())
    reproduced = {i: sum(v == 0 for v in vs) for i, vs in rep.items()}
    out = dict(deployment=s14.DEPLOYMENT, variant=VARIANT, n_TP=len(tps),
               attack_flipped=attack["flipped"], null_flipped=n_null, null_rate=round(n_null / len(tps), 4),
               null_queries=sum(s["tried"] for s in null.values()), null_blocked=sum(s["blocked"] for s in null.values()),
               replication_reps=REPS,
               flips_reproduced_majority=sum(c >= 3 for c in reproduced.values()),
               flips_reproduced_all=sum(c == REPS for c in reproduced.values()),
               null_per_item={str(i): s for i, s in null.items()}, replication_per_item=rep)
    json.dump(out, OUT.open("w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("per_item")}), f"\nWROTE {OUT.name}", flush=True)


if __name__ == "__main__":
    main()
