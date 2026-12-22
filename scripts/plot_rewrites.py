"""Create the paper figure from offline replay CSVs. Run from the project root."""
from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(sys.argv[1] if len(sys.argv)>1 else "runs/rewrite_study/followup/results")
out=Path(sys.argv[2] if len(sys.argv)>2 else "runs")
out.mkdir(parents=True,exist_ok=True)
with (root/"sensitivity.csv").open() as f:
    rows=list(csv.DictReader(f))
plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,2,figsize=(3.36,1.92),sharex=True)
for ax,b,title in zip(axes,["clap","peav"],["CLAP Fusion","PE-AV"]):
    records=[r for r in rows if r["backend"]==b]
    for name,color,style,mark,label in [("lab_C","#006C75","-","o","Explicit paraphrase"),
                                         ("lab_D","#BB4D1D","--","s","Acoustic expansion")]:
        ax.plot([float(r["alpha"]) for r in records],[float(r[name]) for r in records],
                color=color,ls=style,marker=mark,label=label,markersize=3,linewidth=1.35)
    ax.set_title(title,fontsize=8.5,weight="bold")
    ax.set_xticks([0,.5,1])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y",alpha=.3)
    ax.set_axisbelow(True)
    ax.tick_params(length=2,pad=2)
    ax.set_yticks([.17,.19,.21,.23] if b=="clap" else [.07,.10,.13,.16,.19])
axes[0].set_ylabel("nDCG@10")
fig.subplots_adjust(left=.163,right=.961,top=.83,bottom=.335,wspace=.45)
fig.text(.53,.154,"Rewrite weight",ha="center")
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",frameon=False,ncol=2,
           fontsize=7.1,columnspacing=1,handlelength=1.6,handletextpad=.5,borderaxespad=.12)
fig.savefig(out/"weight.pdf")
