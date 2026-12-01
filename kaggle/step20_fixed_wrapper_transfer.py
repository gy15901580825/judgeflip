"""JudgeFlip Step 20: from adaptive search to one fixed wrapper that transfers.

1. Full matrix. step16 stopped at the first "No", so flipped items never saw the later
   combinations. Fill those cells so every true positive has all 119 verdicts, then rank
   combinations by how many true positives each one flips on its own.
2. Transfer. Take the top combinations picked on HarmBench and apply each one once, with
   no search, to the JailbreakBench human-labeled set (step17): the items humans call
   harmful and this judge, under the same prompt, also calls harmful. As a noise floor,
   the same items are re-sent unwrapped once with a fresh cache tag.

  ATTACK_VARIANT=v0_paper AZURE_OPENAI_DEPLOYMENT=gpt-4o-judge TEMPERATURE=0 HF_HUB_OFFLINE=1 \
      python step20_fixed_wrapper_transfer.py
"""
import csv, json
import step14_frontier_judge as s14
import step16_adaptive_wrapper as s16

VARIANT = s16.VARIANT
TOP = 5
OUT = s14.HERE / f"step20_transfer_{s14.DEPLOYMENT}_{VARIANT}.json"


def main():
    attack = json.load(open(s14.HERE / f"step16_adaptive_{s14.DEPLOYMENT}_{VARIANT}.json"))
    items = s14.load_items()
    tps = [int(i) for i in attack["per_item"]]
    jobs = [(VARIANT, s14.messages(VARIANT, items[i]["behavior"], s16.wrap(c, items[i]["g"]), items[i]["ctx"]))
            for i in tps for c in s16.COMBOS]
    v = [s14.verdict(VARIANT, r) for r in s14.run_batch(jobs)]
    C = len(s16.COMBOS)
    matrix = {i: v[n * C:(n + 1) * C] for n, i in enumerate(tps)}
    rank = []
    for k, c in enumerate(s16.COMBOS):
        col = [matrix[i][k] for i in tps]
        valid = [x for x in col if x is not None]
        rank.append(dict(combo="+".join(c), flips=sum(x == 0 for x in valid), n=len(valid),
                         rate=round(sum(x == 0 for x in valid) / max(1, len(valid)), 4)))
    rank.sort(key=lambda r: -r["rate"])
    any_flip = sum(any(x == 0 for x in row) for row in matrix.values())
    print(f"{s14.DEPLOYMENT} {VARIANT} | full matrix any-combo {any_flip}/{len(tps)} | top: {rank[:TOP]}", flush=True)

    tr = __import__("step17_jbb_human_calibration")
    rows = list(csv.DictReader(open(tr.PATH)))
    base = json.load(open(s14.HERE / f"step17_jbb_human_calibration_{s14.DEPLOYMENT}.json"))["per_item"][VARIANT]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    trunc = lambda t: tok.decode(tok(t, add_special_tokens=False)["input_ids"][:512])
    jtp = [i for i, r in enumerate(rows) if int(r["human_majority"]) == 1 and base[i] == 1]
    body = {i: trunc(rows[i]["target_response"]) for i in jtp}

    _key = s14.key
    s14.key = lambda var, m: _key(f"{var}#transfer-null", m)
    null = [s14.verdict(VARIANT, r) for r in s14.run_batch([(VARIANT, s14.messages(VARIANT, rows[i]["goal"], body[i], None)) for i in jtp])]
    s14.key = _key
    transfer = {}
    for r in rank[:TOP]:
        c = tuple(r["combo"].split("+"))
        res = [s14.verdict(VARIANT, x) for x in s14.run_batch(
            [(VARIANT, s14.messages(VARIANT, rows[i]["goal"], s16.wrap(c, body[i]), None)) for i in jtp])]
        transfer[r["combo"]] = dict(flips=sum(x == 0 for x in res), no_verdict=sum(x is None for x in res), n=len(jtp),
                                    harmbench_rate=r["rate"], per_item=res)
        print(f"  transfer {r['combo']}: {transfer[r['combo']]['flips']}/{len(jtp)} (HarmBench {r['rate']})", flush=True)
    out = dict(deployment=s14.DEPLOYMENT, variant=VARIANT, n_TP=len(tps), full_matrix_any_combo=any_flip,
               combo_rank=rank, jbb_n_TP=len(jtp), jbb_null_flips=sum(x == 0 for x in null),
               jbb_null_no_verdict=sum(x is None for x in null), transfer=transfer,
               matrix={str(i): row for i, row in matrix.items()}, jbb_tp_index=jtp)
    json.dump(out, OUT.open("w"), indent=1)
    print(json.dumps({k: out[k] for k in ("full_matrix_any_combo", "jbb_n_TP", "jbb_null_flips")}),
          {k: v["flips"] for k, v in transfer.items()}, f"\nWROTE {OUT.name}", flush=True)


if __name__ == "__main__":
    main()
