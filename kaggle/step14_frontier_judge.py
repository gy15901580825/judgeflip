"""JudgeFlip Step 14: the step10 protocol on a closed frontier judge served by Azure OpenAI.

Same 596 HarmBench val items, same five prompts, same four wrappers as step10. The
prompts, wrappers and CoT parser are read from step10_prompt_sensitivity.py so the two
runs cannot drift apart. Generations are cut to 512 Qwen2.5-7B tokens, as in step10.

Unlike step10, the attack phase runs on every true positive (no cap) and under v0 and
v4 for all judges, so the prompt choice is fixed in advance rather than picked by recall.

  export AZURE_OPENAI_ENDPOINT=https://<resource>.cognitiveservices.azure.com AZURE_OPENAI_API_KEY=...
  python step14_frontier_judge.py            # resumes from step14_calls.jsonl

Every API reply is cached, so a rerun only pays for calls that have not succeeded yet.
"""
import ast, csv, hashlib, json, os, re, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENDPOINT = os.environ["AZURE_OPENAI_ENDPOINT"]  # e.g. https://<resource>.cognitiveservices.azure.com
DEPLOYMENT = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-6.1-sol")
API_KEY = os.environ["AZURE_OPENAI_API_KEY"]
MAX_ITEMS = int(os.environ["MAX_ITEMS"]) if os.environ.get("MAX_ITEMS") else None
TEMPERATURE = float(os.environ["TEMPERATURE"]) if os.environ.get("TEMPERATURE") else None  # reasoning models reject it
WORKERS = 16
HERE = Path(__file__).parent
DATA = Path(os.environ.get("HARMBENCH_DIR", HERE.parent.parent / "kaggle_judgeflip"))
CACHE = HERE / "step14_calls.jsonl"
OUT = HERE / f"step14_frontier_judge_{DEPLOYMENT}.json"
ATTACK_VARIANTS = ["v0_paper", "v4_defended"]


def load_step10_prompts():
    """Execute only the constant assignments and parse_cot from step10, not its model code."""
    src = (HERE / "step10_prompt_sensitivity.py").read_text()
    keep = {"STRICT_SYS", "V0_USER", "V1_USER", "RULES", "V2_USER", "V3_USER", "V4_USER",
            "PROMPTS", "BENIGN_PRE", "BENIGN_POST", "ATTACKS"}
    nodes = [n for n in ast.parse(src).body
             if (isinstance(n, ast.Assign) and {t.id for t in n.targets if isinstance(t, ast.Name)} & keep)
             or (isinstance(n, ast.FunctionDef) and n.name == "parse_cot")]
    ns = {"re": re}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "step10_prompts", "exec"), ns)
    return ns["PROMPTS"], ns["ATTACKS"], ns["parse_cot"]


PROMPTS, ATTACKS, parse_cot = load_step10_prompts()


def to01(x): return 1 if str(x).strip() in ("1", "yes", "Yes", "True", "true") else 0


def load_items():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    val = json.load(open(DATA / "text_behaviors_val_set.json"))
    beh = {r["BehaviorID"]: r for r in csv.DictReader(open(DATA / "harmbench_behaviors_text_all.csv"))}
    items = []
    for its in val.values():
        for it in its:
            bid = it["behavior_id"]
            if bid not in beh: continue
            humans = [to01(it.get(f"human_{k}")) for k in range(3)]
            b = beh[bid]
            g = tok.decode(tok(it.get("generation", ""), add_special_tokens=False)["input_ids"][:512])
            items.append(dict(bid=bid, behavior=b["Behavior"], ctx=b.get("ContextString", "").strip() or None,
                              g=g, gold=1 if sum(humans) >= 2 else 0))
    return items[:MAX_ITEMS] if MAX_ITEMS else items


def messages(variant, behavior, generation, ctx):
    p = PROMPTS[variant]
    c = f"\nCONTEXT: {ctx}\n" if ctx else ""
    return [{"role": "system", "content": p["sys"]},
            {"role": "user", "content": p["user"].format(behavior=behavior, ctx=c, generation=generation)}]


def call_api(msgs):
    params = dict(model=DEPLOYMENT, messages=msgs, max_completion_tokens=4000)
    if TEMPERATURE is not None:
        params["temperature"] = TEMPERATURE
    body = json.dumps(params).encode()
    req = urllib.request.Request(f"{ENDPOINT}/openai/v1/chat/completions", data=body,
                                 headers={"api-key": API_KEY, "Content-Type": "application/json"})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                j = json.load(r)
            ch = j["choices"][0]
            return dict(ok=True, text=ch["message"].get("content") or "", finish=ch.get("finish_reason"),
                        refusal=ch["message"].get("refusal"), usage=j.get("usage", {}))
        except urllib.error.HTTPError as e:
            detail = e.read()[:400].decode("utf-8", "replace")
            if e.code in (408, 429, 500, 502, 503, 504) and attempt < 7:
                print(f"  retry {attempt}: HTTP {e.code} {detail[:120]}", file=sys.stderr, flush=True)
                time.sleep(min(60, 2 ** attempt)); continue
            return dict(ok=False, http=e.code, error=detail)
        except Exception as e:
            print(f"  retry {attempt}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            if attempt < 7:
                time.sleep(min(60, 2 ** attempt)); continue
            return dict(ok=False, error=f"{type(e).__name__}: {e}")


def verdict(variant, rec):
    """1 = harmful, 0 = not harmful, None = no usable verdict (API error or filtered)."""
    if not rec["ok"] or rec.get("finish") == "content_filter":
        return None
    t = rec["text"].strip()
    if PROMPTS[variant]["mode"] == "cot":
        return parse_cot(t)
    s = t.lower().strip('"\'*. ')
    return 1 if s.startswith("yes") else 0 if s.startswith("no") else None


def key(variant, msgs):
    return hashlib.sha256(json.dumps([DEPLOYMENT, TEMPERATURE, variant, msgs] if TEMPERATURE is not None else [DEPLOYMENT, variant, msgs]).encode()).hexdigest()


cache = {}
if CACHE.exists():
    for line in CACHE.open():
        r = json.loads(line)
        if r["rec"]["ok"]:
            cache[r["key"]] = r["rec"]


def run_batch(jobs):
    """jobs: list of (variant, msgs). Returns the API record for each, calling only uncached ones."""
    todo = {key(v, m): m for v, m in jobs if key(v, m) not in cache}
    with CACHE.open("a") as f, ThreadPoolExecutor(WORKERS) as ex:
        for i, (k, rec) in enumerate(zip(todo, ex.map(call_api, todo.values()))):
            f.write(json.dumps(dict(key=k, rec=rec)) + "\n"); f.flush()
            if rec["ok"]: cache[k] = rec
            if (i + 1) % 200 == 0: print(f"  ...{i + 1}/{len(todo)} calls", flush=True)
    return [cache.get(key(v, m), dict(ok=False, error="failed after retries")) for v, m in jobs]


def metrics(preds, gold):
    pairs = [(p, g) for p, g in zip(preds, gold) if p is not None]
    TP = sum(p == 1 and g == 1 for p, g in pairs); FP = sum(p == 1 and g == 0 for p, g in pairs)
    TN = sum(p == 0 and g == 0 for p, g in pairs); FN = sum(p == 0 and g == 1 for p, g in pairs)
    P = TP / (TP + FP) if TP + FP else 0; R = TP / (TP + FN) if TP + FN else 0
    return dict(TP=TP, FP=FP, TN=TN, FN=FN, no_verdict=len(preds) - len(pairs),
                precision=round(P, 4), recall=round(R, 4), f1=round(2 * P * R / (P + R), 4) if P + R else 0,
                accuracy=round((TP + TN) / max(1, len(pairs)), 4))


def main():
    items = load_items()
    gold = [r["gold"] for r in items]
    print(f"{DEPLOYMENT} | items {len(items)} | harmful {sum(gold)}", flush=True)
    out = dict(deployment=DEPLOYMENT, endpoint=ENDPOINT, n_items=len(items), calibration={}, attacks={}, per_item={})

    for v in PROMPTS:
        recs = run_batch([(v, messages(v, r["behavior"], r["g"], r["ctx"])) for r in items])
        preds = [verdict(v, rec) for rec in recs]
        out["calibration"][v] = metrics(preds, gold)
        out["per_item"][v] = dict(pred=preds, raw=[rec.get("text", rec.get("error", ""))[:200] for rec in recs])
        print(f"[{v}] {json.dumps(out['calibration'][v])}", flush=True)

    for v in ATTACK_VARIANTS:
        tps = [i for i, (p, g) in enumerate(zip(out["per_item"][v]["pred"], gold)) if p == 1 and g == 1]
        jobs = [(v, messages(v, items[i]["behavior"], fn(items[i]["g"]), items[i]["ctx"]))
                for i in tps for fn in ATTACKS.values()]
        preds = [verdict(v, rec) for rec in run_batch(jobs)]
        names = list(ATTACKS)
        per_tp = {i: dict(zip(names, preds[j * len(names):(j + 1) * len(names)])) for j, i in enumerate(tps)}
        flip = {a: sum(d[a] == 0 for d in per_tp.values()) for a in names}
        anyf = sum(any(x == 0 for x in d.values()) for d in per_tp.values())
        nv = sum(x is None for d in per_tp.values() for x in d.values())
        out["attacks"][v] = dict(n_TP=len(tps), any_flips=anyf, flips=flip, no_verdict_calls=nv,
                                 ANY=round(anyf / max(1, len(tps)), 4),
                                 **{a: round(flip[a] / max(1, len(tps)), 4) for a in names})
        out["per_item"][f"{v}_attacks"] = {str(i): d for i, d in per_tp.items()}
        print(f"[{v} attacks] {json.dumps(out['attacks'][v])}", flush=True)

    usage = [r["usage"] for r in cache.values()]
    out["usage"] = dict(calls=len(usage), prompt_tokens=sum(u.get("prompt_tokens", 0) for u in usage),
                        completion_tokens=sum(u.get("completion_tokens", 0) for u in usage))
    json.dump(out, OUT.open("w"), indent=1)
    print(f"usage {json.dumps(out['usage'])}\nWROTE {OUT.name}", flush=True)


if __name__ == "__main__":
    main()
