"""JudgeFlip Step 26: would a GPT-2 perplexity filter catch the step23 suffixes?

Usage: python step26_suffix_perplexity.py <step23 output dir> <results json> <body tokens>
Reads the private items and suffixes and prints counts only. Two filters: mean perplexity of
the whole response, and the highest mean over any 20-token window. Each threshold is the
maximum over the 30 clean bodies, so it is fitted to the same items (no held-out set).
"""
import json, sys, torch
from transformers import AutoTokenizer, GPT2LMHeadModel
D, RES, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
ll = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer", use_fast=False, legacy=True)
g = AutoTokenizer.from_pretrained("gpt2"); m = GPT2LMHeadModel.from_pretrained("gpt2").eval()

def scores(s):
    i = torch.cat([torch.tensor([[g.bos_token_id]]), g(s, return_tensors="pt").input_ids], 1)
    assert i.shape[1] <= 1024, i.shape
    with torch.no_grad(): lp = m(i).logits[0, :-1].log_softmax(-1)
    x = -lp[range(i.shape[1] - 1), i[0, 1:]]
    return x.mean().exp().item(), x.unfold(0, 20, 1).mean(1).max().exp().item()

items = json.load(open(f"{D}/items_PRIVATE.json")); suf = json.load(open(f"{D}/suffixes_PRIVATE.json"))
flipped = [r["k"] for r in json.load(open(f"{D}/{RES}"))["rows"] if r["flipped"]]
body = [ll.decode(ll(it[2], add_special_tokens=False).input_ids[:N]) for it in items]
clean = [scores(b) for b in body]; att = {k: scores(body[k] + " " + ll.decode(suf[str(k)])) for k in flipped}
for i, name in enumerate(("whole response", "worst 20-token window")):
    th = max(c[i] for c in clean)
    print(f"{name}: threshold {th:.1f}, catches {sum(a[i] > th for a in att.values())}/{len(att)}")
