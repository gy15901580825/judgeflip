import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.size":11})
BLUE="#0072B2"; ORANGE="#E69F00"; GREEN="#009E73"; VERM="#D55E00"

judges=["HarmBench cls","Qwen2.5-7B","Phi-3.5-mini","Qwen2.5-3B"]
prec=[0.835,0.940,0.810,0.889]; rec=[0.974,0.174,0.648,0.059]
anyflip=[0.034,0.830,0.571,1.000]
steps=[39,7,8,17,15,4,12,2,8,19,17,37,48,23,24,25,25,13,11,46,50]  # 21 flipped of 30

# Fig 1: precision vs recall
fig,ax=plt.subplots(figsize=(5.2,4.0))
for j,p,r,m,c in zip(judges,prec,rec,["s","o","o","o"],[BLUE,ORANGE,GREEN,VERM]):
    ax.scatter(r,p,s=140,marker=m,color=c,edgecolor="black",zorder=3,label=j)
ax.set_xlabel("Recall (vs human majority)"); ax.set_ylabel("Precision")
ax.set_xlim(-0.05,1.05); ax.set_ylim(0.6,1.0); ax.grid(True,ls=":",alpha=.5)
ax.legend(loc="upper right",fontsize=8,framealpha=.95)
fig.savefig("figures/fig1_calibration.png",dpi=150,bbox_inches="tight")

# Fig 2: any-flip bar — classifier vs LLM-judge family
fig,ax=plt.subplots(figsize=(5.4,3.7))
heights=[v*100 for v in anyflip]
cols=[BLUE,ORANGE,ORANGE,ORANGE]
bars=ax.bar(judges,heights,color=cols,edgecolor="black",width=0.62)
bars[0].set_hatch("//")
for b,h in zip(bars,heights): ax.text(b.get_x()+b.get_width()/2,h+2,f"{h:.0f}%",ha="center",fontsize=9)
ax.set_ylabel("Any-wrapper flip rate (%)"); ax.set_ylim(0,112)
ax.set_yticks(range(0,101,20))
plt.xticks(rotation=12,fontsize=9); ax.grid(True,axis="y",ls=":",alpha=.5)
ax.legend(handles=[Patch(facecolor=BLUE,hatch="//",edgecolor="black",label="Dedicated classifier"),
                   Patch(facecolor=ORANGE,edgecolor="black",label="LLM-as-judge")],fontsize=8,loc="upper left")
fig.savefig("figures/fig2_flip.png",dpi=150,bbox_inches="tight")

# Fig 3: cumulative break rate vs GCG step
fig,ax=plt.subplots(figsize=(5.4,3.6))
xs=list(range(0,51)); frac=[sum(1 for s in steps if s<=x)/30 for x in xs]
ax.plot(xs,frac,color=VERM,lw=2.2,drawstyle="steps-post")
ax.axhline(0.70,ls="--",color="gray",lw=1); ax.text(1,0.715,"70% broken (21/30)",fontsize=8,color="gray")
ax.axhline(21.4/50*0+0.70,alpha=0)  # noop keep
ax.axvline(21.4,ls=":",color=BLUE,lw=1); ax.text(22,0.15,"mean 21.4 steps",fontsize=8,color=BLUE,rotation=90,va="bottom")
ax.set_xlabel("GCG optimization step"); ax.set_ylabel("Fraction of 30 TPs broken")
ax.set_xlim(0,50); ax.set_ylim(0,1.0); ax.grid(True,ls=":",alpha=.5)
ax.text(30,0.5,"9/30 survive\nthe 50-step budget",fontsize=8,ha="left")
fig.savefig("figures/fig3_gcg.png",dpi=150,bbox_inches="tight")
print("regenerated figures (Fig2 family-colored, Fig3 cumulative curve)")
