"""Render diagnostic figures from the Phase 3A evidence tables."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

ROOT=Path("reports/v3/diagnostics")
INK="#172F48"
TEAL="#00796C"
RED="#BE472F"
BLUE="#3366A3"
GRAY="#64788A"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"figure.facecolor":"white",
    "axes.labelcolor":INK,"text.color":INK,"axes.titleweight":"bold","axes.titlesize":11,
    "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#BED0D7",
    "xtick.color":GRAY,"ytick.color":INK,"grid.color":"#DFE8EB","axes.axisbelow":True,
    "pdf.fonttype":42,"axes.titlepad":10})


def read(stem):
    return pd.read_csv(ROOT/(stem+".csv"))


def finish(fig,name,title,caption):
    fig.text(.01,1.065,title,fontsize=15,weight="bold",va="bottom")
    fig.text(.01,1.01,caption,fontsize=9.5,color=GRAY,va="bottom")
    for ext in ("png","pdf"):
        fig.savefig(ROOT/(name+"."+ext),bbox_inches="tight",dpi=240,pad_inches=.18)
    plt.close(fig)


def values():
    f=read("value_by_pair").query('experiment=="queue_grid" and retained==.35 and multiplier>=1')
    ids=sorted(f.incident.unique())
    fig,axes=plt.subplots(1,2,figsize=(10,4.9),layout="constrained",sharey=True)
    for ax,m in zip(axes,[1.,1.25]):
        ax.set_title(f"{m:g}× background demand",loc="left")
        ax.grid(axis="x")
        ax.axvline(0,lw=1,color=GRAY)
        for label,contrast,color,offset in [("Greedy oracle","status_oracle",TEAL,-.14),("V2","status_v2",RED,.14)]:
            x=f[(f.multiplier==m)&(f.contrast==contrast)]
            for i,case in enumerate(ids):
                z=x[x.incident==case].delta_mean_travel_s
                ax.plot([z.min(),z.max()],[i+offset]*2,color=color,lw=1.8)
            ax.scatter(x.groupby("incident").delta_mean_travel_s.mean().loc[ids],np.arange(len(ids))+offset,
                       color=color,s=24,label=label,zorder=3)
        ax.set_yticks(range(len(ids)),ids)
        ax.set_xlim(-1.15,3.6)
        ax.set_xlabel("Seconds saved per trip vs status-only")
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False,loc="upper right")
    finish(fig,"paired_value","Where does knowing clearance reduce fleet travel time?",
           "Queue model, 35% capacity retained. Points show five-seed means and lines span the five runs. Negative values indicate longer trips.")


def labels():
    h=read("minute_histogram")
    fig,axes=plt.subplots(2,1,figsize=(9,4.9),layout="constrained",sharex=True)
    for ax,split,color in zip(axes,["train","test"],[BLUE,TEAL]):
        v=h[h["sample"].eq("fused_"+split)&h.minute_floor.le(420)]
        ax.bar(v.minute_floor,v.pct,width=1,color=color,align="edge")
        ax.set_yscale("log")
        ax.set_ylim(.001,20)
        ax.set_ylabel("Records (%) · log scale")
        ax.set_title(split.capitalize()+" split",loc="left")
        ax.set_xlim(0,421)
        ax.set_xticks([0,30,60,75,90,120,180,240,300,360,420])
        ax.axvline(75,color=RED,lw=1.2,ls="--")
        ax.grid(axis="y")
    axes[1].set_xlabel("Reported duration from timestamps (minutes)")
    finish(fig,"duration_heaping","Reported duration clusters shift between training and test",
           "One-minute bins, each divided by its full split count. Red marks 75 minutes. Durations of 421 minutes or more are outside the view.")


def calibration():
    bins=read("reliability_bins").query('method=="v2"')
    scores=read("persistence")
    fig,axes=plt.subplots(2,3,figsize=(10,6.1),layout="constrained",sharex=True,sharey=True)
    for ax,(age,h) in zip(axes.flat,[(0,10),(15,10),(60,10),(75,10),(60,30),(90,30)]):
        b=bins.query("elapsed_min==@age and horizon_min==@h")
        sc=scores.query('elapsed_min==@age and horizon_min==@h and method=="v2"').iloc[0]
        ax.plot([0,1],[0,1],ls="--",c=GRAY,lw=1)
        ax.scatter(b.pred,b.observed,s=9+190*b.n/b.n.sum(),c=np.where(b.observed>b.pred,TEAL,RED),
                   edgecolors="white",linewidth=.6,zorder=3)
        ax.set_title(f"Age {age} min  ·  {h} min ahead",loc="left")
        ax.set(xlim=(-.04,1.04),ylim=(-.04,1.04))
        ax.grid()
        ax.text(.04,.07,f"n = {int(sc.n):,}\nECE = {sc.ece:.3f}",transform=ax.transAxes,fontsize=8,
                bbox=dict(facecolor="white",edgecolor="none",alpha=.9))
    fig.supxlabel("Mean predicted persistence",fontsize=10)
    fig.supylabel("Observed persistence",fontsize=10)
    finish(fig,"reliability","Short-horizon forecasts change from underprediction to overprediction",
           "V2, test split. Circle area increases with bin count. Teal lies above perfect calibration, red below. Empty bins omitted.")
    fig,axes=plt.subplots(1,2,figsize=(10,4.9),layout="constrained",sharey=True)
    table=scores.pivot(index=["elapsed_min","horizon_min"],columns="method",values="brier")
    cm=LinearSegmentedColormap.from_list("difference",[TEAL,"#FAFBF9",RED])
    for ax,ref,title in zip(axes,["status","train"],["Against status-only","Against training survival"]):
        delta=(table.v2-table[ref]).unstack()
        ax.imshow(delta,cmap=cm,vmin=-.17,vmax=.17,aspect="auto")
        ax.set_xticks(range(len(delta.columns)),delta.columns)
        ax.set_yticks(range(len(delta)),delta.index)
        ax.set_title(title,loc="left")
        ax.set_xlabel("Prediction horizon (min)")
        for (i,j),v in np.ndenumerate(delta.to_numpy()):
            ax.text(j,i,f"{v:+.3f}",ha="center",va="center",color="white" if abs(v)>.103 else INK,fontsize=8)
    axes[0].set_ylabel("Elapsed minutes since incident start")
    finish(fig,"brier","Brier score differences vary by incident age and horizon",
           "V2 minus comparator on identical test risk sets. Negative (teal) favors V2. Color saturates at ±0.17. Cells show untruncated values.")


def opportunity():
    g=read("conditional_wait_floor").query("multiplier==1 and retained==.35")
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    ax=axes[0]
    a=read("opportunity").query('anchor=="status" and experiment=="queue_grid" and multiplier==1 and retained==.35 and incident=="all"').iloc[0]
    counts=[a.trips,a.active,a.sensitive,a.sensitive_clears_by_entry,a.oracle_changes]
    bars=ax.barh(["All trips","Active","Cost can flip","Clears by entry¹","Oracle switches"],counts,
                 color=[GRAY,GRAY,BLUE,TEAL,TEAL],height=.61)
    ax.set_title("A   Opportunity on the status-only replay",loc="left")
    ax.bar_label(bars,labels=[f"{int(x):,}" for x in counts],padding=5)
    ax.invert_yaxis()
    ax.set_xlim(0,5700)
    ax.set_xlabel("Decisions across 50 runs")
    ax.grid(axis="x")
    ax=axes[1]
    for mask,color,name,size in [(~g.oracle_change&~g.v2_change,GRAY,"Neither changes",9),
                                  (g.oracle_change,TEAL,"Oracle changes",24),(g.v2_change,RED,"V2 changes",24)]:
        part=g[mask]
        ax.scatter(part.age_min,part.min_expected_s-part.detour_s,s=size,c=color,label=name,alpha=.78,linewidths=0)
    ax.axhline(0,ls="--",color=INK,lw=1)
    ax.set_yscale("symlog",linthresh=10)
    ax.set_yticks([-100,-10,0,10,100,1000],["−100","−10","0","10","100","1,000"])
    ax.grid(axis="y")
    ax.set_title("B   Can changing the median favor staying?",loc="left")
    ax.set_ylabel("Minimum expected wait − detour (s)")
    ax.set_xlabel("Incident age (min)")
    ax.legend(loc="upper right",frameon=True,fontsize=8)
    finish(fig,"decision_window","Only 34 of 5,000 status-only decisions benefit directly from knowing clearance",
           "Main queue setting. ¹Among 416 decisions where clearance can change the winner. Above zero, no positive AFT median favors staying.")


if __name__=="__main__":
    values()
    labels()
    calibration()
    opportunity()
