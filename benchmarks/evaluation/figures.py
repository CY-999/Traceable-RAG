"""Produce exportable vector figures from verified scores and completed case reading."""
import argparse
import os
from collections import Counter
from .common import OUT, PUBLISHED, ROOT, load
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", action="store_true", help="Plot a new evaluation in its own output directory")
new_run = parser.parse_args().run
D = OUT if new_run else PUBLISHED
S = load(D / "summary.json")
names=["iterative","original","compact","plan"]
colors=["#697786","#476ea1","#d18628","#157d70"]
figdir = (OUT if new_run else ROOT) / "figures"
figdir.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.spines.right":False,"axes.spines.top":False,"svg.fonttype":"none"})
def finish(fig,file):
    fig.tight_layout()
    fig.savefig(figdir/(file+".svg"),bbox_inches="tight")
    plt.close(fig)
def bars(data,labels,title,ylabel,file):
    fig,ax=plt.subplots(figsize=(8.2,4.2))
    x=np.arange(len(labels))
    for j,(name,values) in enumerate(zip(names,data)):
        ax.bar(x+(j-1.5)*.19,values,.18,color=colors[j],label=name.title())
    ax.set_xticks(x,labels);ax.set_ylim(0,105);ax.set_ylabel(ylabel)
    ax.set_title(title,loc="left");ax.legend(ncols=4,loc="upper left",bbox_to_anchor=(0,-.12),frameon=False)
    finish(fig,file)
bars([[100*S["main"][a]["mean"][k] for k in ("em","f1","support","exposure")] for a in names],
     ["Answer EM","Answer F1","Support F1","Evidence exposed"],"Final holdout  ·  102 paired questions","Percent","overall")
bars([[100*S["by_hop"][h][a]["mean"]["f1"] for h in ("2","3","4")] for a in names],
     ["2-hop  ·  60","3-hop  ·  30","4-hop  ·  12"],"Answer F1 across reasoning depth","Answer F1 (%)","hops")
pairs=list(S["paired"])
fig,ax=plt.subplots(figsize=(8.2,4.2))
for j,k in enumerate(("em","f1")):
    for i,pair in enumerate(pairs):
        r=S["paired"][pair]["metrics"][k]
        d=r["delta"]*100
        low,high=np.array(r["ci95"])*100
        ax.errorbar(d,i+(j-.5)*.21,xerr=[[d-low],[high-d]],fmt="o",capsize=4,color=colors[j+1],
                    label=("EM","Answer F1")[j] if i==0 else None)
ax.axvline(0,color="#777",lw=1,ls="--");ax.set_yticks(range(len(pairs)),[p.replace("-"," minus ").title() for p in pairs])
ax.invert_yaxis();ax.set_xlabel("Paired difference (percentage points)");ax.legend(frameon=False)
ax.set_title("Strategy comparisons  ·  stratified 95% bootstrap intervals",loc="left")
finish(fig,"ablation")
fig,ax=plt.subplots(figsize=(7,4.2))
for i,a in enumerate(names):
    v=S["main"][a]["mean"]
    ax.scatter(v["peak"]*100,100*v["f1"],s=85,color=colors[i])
    ax.annotate(a.title(),(v["peak"]*100,100*v["f1"]),xytext=[(6,-14),(-50,4),(6,5),(6,-14)][i],textcoords="offset points")
ax.margins(x=.25,y=.25);ax.set_xlabel("Standardized cost per 100 answers (CNY, peak tariff)")
ax.set_ylabel("Answer F1 (%)");ax.set_title("Cost and answer quality",loc="left")
finish(fig,"cost")
review = load(D / ("case-review.json" if new_run else "review-tags.json"))
freq=Counter(label for r in review.values() for label in r["tags"])
fig,ax=plt.subplots(figsize=(8.2,4.5))
labels=list(sorted(freq,key=freq.get))
rect=ax.barh(labels,[freq[k] for k in labels],color="#157d70")
ax.bar_label(rect,padding=4);ax.set_xlim(0,max(freq.values())+1)
ax.set_xlabel("Reviewed questions with label (multiple labels allowed)")
ax.set_title(f"Attribution in {len(review)} selected cases  ·  descriptive counts",loc="left")
finish(fig,"attribution")
