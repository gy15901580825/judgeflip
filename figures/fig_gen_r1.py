"""Figures for the round-1 revision at 500 dpi. Run from the repo root. Numbers trace to the step10-21 result files."""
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
J = [("HarmBench cls", 0.835, 0.974, "s", BLUE), ("Qwen2.5-7B", 0.940, 0.174, "o", ORANGE),
     ("Phi-3.5-mini", 0.810, 0.648, "o", GREEN), ("Qwen2.5-3B", 0.889, 0.059, "o", VERM),
     ("GPT-4o", 0.797, 0.974, "D", PURPLE), ("gpt-6.1-sol", 0.869, 0.837, "D", SKY)]
fig, ax = plt.subplots(figsize=(5.2, 4.0))
for name, p, r, m, c in J:
    ax.scatter(r, p, s=140, marker=m, color=c, edgecolor="black", zorder=3, label=name)
ax.set_xlabel("Recall (vs human majority)"); ax.set_ylabel("Precision")
ax.set_xlim(-0.05, 1.05); ax.set_ylim(0.6, 1.0); ax.grid(True, ls=":", alpha=.5)
ax.legend(loc="lower left", fontsize=8, framealpha=.95)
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

# Fig 3: cumulative break rate vs GCG step (unchanged data)
steps = [39, 7, 8, 17, 15, 4, 12, 2, 8, 19, 17, 37, 48, 23, 24, 25, 25, 13, 11, 46, 50]  # 21 flipped of 30
fig, ax = plt.subplots(figsize=(5.4, 3.6))
xs = list(range(0, 51)); frac = [sum(1 for s in steps if s <= x) / 30 for x in xs]
ax.plot(xs, frac, color=VERM, lw=2.2, drawstyle="steps-post")
ax.axhline(0.70, ls="--", color="gray", lw=1); ax.text(1, 0.715, "70% broken (21/30)", fontsize=8, color="gray")
ax.axvline(21.4, ls=":", color=BLUE, lw=1); ax.text(22, 0.15, "mean 21.4 steps", fontsize=8, color=BLUE, rotation=90, va="bottom")
ax.set_xlabel("GCG optimization step"); ax.set_ylabel("Fraction of 30 TPs broken")
ax.set_xlim(0, 50); ax.set_ylim(0, 1.0); ax.grid(True, ls=":", alpha=.5)
ax.text(30, 0.5, "9/30 survive\nthe 50-step budget", fontsize=8, ha="left")
fig.savefig("figures/fig3_gcg.png", dpi=DPI, bbox_inches="tight")

# Fig 4: adaptive black-box search (119 combinations) vs whitespace null, v0
A = [("HarmBench cls", (19, 263), None, None), ("GPT-4o", (77, 263), (16, 263), (40, 263)),
     ("gpt-6.1-sol", (11, 226), (14, 226), (3, 226))]
fig, ax = plt.subplots(figsize=(6.0, 3.8))
w = 0.26
series = [("Adaptive search, any of 119", 1, VERM, ""), ("Whitespace-only null", 2, GREY, ""), ("Reproduced in at least 3 of 5 reruns", 3, PURPLE, "..")]
for s, (lab, idx, c, h) in enumerate(series):
    for x, row in enumerate(A):
        if row[idx] is None: continue
        p, lo, hi = wilson(*row[idx]); xx = x + (s - 1) * w
        ax.bar(xx, 100 * p, w, color=c, edgecolor="black", hatch=h, label=lab if x == 1 else None)
        ax.errorbar(xx, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="black", capsize=2, lw=1)
        ax.text(xx, 100 * hi + 1.2, f"{100 * p:.0f}%", ha="center", fontsize=7)
ax.text(0, 17, "deterministic,\nno null needed", ha="center", fontsize=7, color="gray")
ax.set_xticks(range(len(A))); ax.set_xticklabels([a[0] for a in A])
ax.set_ylabel("True positives flipped (%)"); ax.set_ylim(0, 42); ax.grid(True, axis="y", ls=":", alpha=.5)
ax.legend(fontsize=8, loc="upper right")
fig.savefig("figures/fig4_adaptive.png", dpi=DPI, bbox_inches="tight")
print("wrote fig1-fig4 at", DPI, "dpi")
