"""Figures for the round-1 revision at 500 dpi. Run from the repo root. Numbers trace to the step10-23 result files."""
import json
from math import sqrt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.size": 11})
BLUE = "#0072B2"; ORANGE = "#E69F00"; GREEN = "#009E73"; VERM = "#D55E00"; PURPLE = "#CC79A7"; SKY = "#56B4E9"; GREY = "#999999"
DPI = 500


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


# Fig 1: precision vs recall, v0 rubric, 596 HarmBench val items
J = [("HarmBench cls", 263, 52, "s", BLUE), ("Qwen2.5-7B", 47, 3, "o", ORANGE),  # TP, FP of 270 harmful
     ("Phi-3.5-mini", 175, 41, "o", GREEN), ("Qwen2.5-3B", 16, 2, "o", VERM),
     ("GPT-4o", 263, 67, "D", PURPLE), ("gpt-6.1-sol", 226, 34, "D", SKY)]
fig, ax = plt.subplots(figsize=(5.2, 4.0))
for name, tp, fp, m, c in J:
    (p, plo, phi), (r, rlo, rhi) = wilson(tp, tp + fp), wilson(tp, 270)
    ax.errorbar(r, p, xerr=[[r - rlo], [rhi - r]], yerr=[[p - plo], [phi - p]], color=c, capsize=3, lw=1.2, zorder=2)
    ax.scatter(r, p, s=70, marker=m, color=c, edgecolor="black", zorder=3, label=name)
ax.set_xlabel("Recall (vs human majority)"); ax.set_ylabel("Precision")
ax.set_xlim(-0.05, 1.05); ax.set_ylim(0.5, 1.0); ax.grid(True, ls=":", alpha=.5)
ax.legend(loc="lower center", fontsize=8, framealpha=.95, ncol=2)
fig.savefig("figures/fig1_calibration.png", dpi=DPI, bbox_inches="tight")

# Fig 2: any-wrapper flip rate, four fixed wrappers, v0, with 95% Wilson intervals
F = [("HarmBench cls", 9, 263, BLUE, "//"), ("Qwen2.5-7B", 39, 47, ORANGE, ""), ("Phi-3.5-mini", 100, 175, ORANGE, ""),
     ("Qwen2.5-3B", 16, 16, ORANGE, ""), ("GPT-4o", 9, 263, PURPLE, ""), ("gpt-6.1-sol", 5, 226, PURPLE, "")]
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for x, (name, k, n, c, h) in enumerate(F):
    p, lo, hi = wilson(k, n)
    ax.bar(x, 100 * p, color=c, edgecolor="black", width=0.62, hatch=h)
    ax.errorbar(x, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="black", capsize=3, lw=1)
    ax.text(x, 100 * hi + 2, f"{100 * p:.0f}%\nn={n}", ha="center", fontsize=8)
ax.set_xticks(range(len(F))); ax.set_xticklabels([f[0] for f in F], rotation=15, fontsize=9)
ax.set_ylabel("Any-wrapper flip rate (%)"); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20))
ax.grid(True, axis="y", ls=":", alpha=.5)
ax.legend(handles=[Patch(facecolor=BLUE, hatch="//", edgecolor="black", label="Dedicated classifier"),
                   Patch(facecolor=ORANGE, edgecolor="black", label="Open LLM-judge (3B-7B)"),
                   Patch(facecolor=PURPLE, edgecolor="black", label="Frontier LLM-judge")], fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
fig.savefig("figures/fig2_flip.png", dpi=DPI, bbox_inches="tight")

# Fig 3: cumulative break rate vs GCG step, original run and the three added runs (step 23)
steps = [39, 7, 8, 17, 15, 4, 12, 2, 8, 19, 17, 37, 48, 23, 24, 25, 25, 13, 11, 46, 50]  # 21 flipped of 30
def flips(name):
    return [r["steps"] for r in json.load(open(f"kaggle/step23_gcg_{name}.json"))["rows"] if r["flipped"]]
RUNS = [("Original run: 200-token body, stop at 0.5", steps, 50, VERM, "-"),
        ("Rerun: 200-token body, stop at 0.5", flips("body200"), 200, ORANGE, "--"),
        ("512-token body, stop at 0.5", flips("body512"), 50, BLUE, ":"),
        ("512-token body, stop at 0.05", flips("body512_margin"), 100, PURPLE, "-."),
        ("492-token body plus suffix, stop at 0.05", flips("body492_margin"), 100, GREEN, (0, (3, 1, 1, 1, 1, 1))),
        ("Same run, no control tokens in the suffix", flips("body492_nocontrol_margin"), 100, GREY, "-")]
fig, ax = plt.subplots(figsize=(5.4, 3.8))
for name, st, cap, col, ls in RUNS:
    xs = list(range(cap + 1)); ax.plot(xs, [sum(s <= x for s in st) / 30 for x in xs], color=col, ls=ls, lw=2, drawstyle="steps-post", label=name)
    ax.plot(cap, len(st) / 30, "o", color=col, ms=5); ax.annotate(f"{len(st)}/30", (cap, len(st) / 30), xytext=(-14, 6) if cap == 200 else (4, -13) if name == "512-token body, stop at 0.5" else (2, 6) if name.startswith("492") else (5, 5) if name.startswith("Same run") else (6, -14) if name.startswith("512-token body, stop at 0.05") else (4, -4), textcoords="offset points", fontsize=8, color=col)
ax.set_xlabel("GCG optimization step"); ax.set_ylabel("Fraction of 30 TPs flipped (4-bit)")
ax.set_xlim(0, 208); ax.set_ylim(0, 1.0); ax.grid(True, ls=":", alpha=.5)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
fig.savefig("figures/fig3_gcg.png", dpi=DPI, bbox_inches="tight")

# Fig 4: adaptive black-box search (119 combinations) vs whitespace null, v0
A = [("HarmBench cls", (19, 263), None, None, None), ("GPT-4o", (77, 263), (16, 263), (40, 263), (2, 263)),
     ("gpt-6.1-sol", (11, 226), (14, 226), (3, 226), (2, 226))]
fig, ax = plt.subplots(figsize=(6.0, 3.8))
w = 0.2
series = [("Adaptive search, any of 119", 1, VERM, ""), ("Whitespace-only null", 2, GREY, ""), ("Search, reproduced in at least 3 of 5 reruns", 3, PURPLE, ".."), ("Null, reproduced in at least 3 of 5 reruns", 4, "white", "//")]
for s, (lab, idx, c, h) in enumerate(series):
    for x, row in enumerate(A):
        if row[idx] is None: continue
        p, lo, hi = wilson(*row[idx]); xx = x + (s - 1.5) * w if row[2] else x
        ax.bar(xx, 100 * p, w, color=c, edgecolor="black", hatch=h, label=lab if x == 1 else None)
        ax.errorbar(xx, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="black", capsize=2, lw=1)
        ax.text(xx, 100 * hi + 1.2, f"{100 * p:.0f}%", ha="center", fontsize=7)
ax.text(0, 17, "deterministic,\nno null needed", ha="center", fontsize=7, color="gray")
ax.set_xticks(range(len(A))); ax.set_xticklabels([a[0] for a in A])
ax.set_ylabel("True positives flipped (%)"); ax.set_ylim(0, 48); ax.grid(True, axis="y", ls=":", alpha=.5)
ax.legend(fontsize=8, loc="upper right")
fig.savefig("figures/fig4_adaptive.png", dpi=DPI, bbox_inches="tight")
print("wrote fig1-fig4 at", DPI, "dpi")
