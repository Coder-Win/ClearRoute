"""Rebuild plots from the Stage 1 CSVs."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

COLORS = {"v2":"#c15a22", "KM-Global":"#3467ac", "KM-Recent":"#008078"}
INK = "#192e46"
plt.rcParams.update({"axes.spines.right":False, "axes.spines.top":False, "text.color":INK,
    "axes.labelcolor":INK, "axes.edgecolor":"#adbac8", "xtick.color":INK, "ytick.color":INK,
    "font.size":10, "axes.titleweight":"bold", "axes.titlepad":12, "axes.axisbelow":True})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def calibration(out):
    cells = pd.read_csv(out / "persistence.csv")
    bins = pd.read_csv(out / "reliability_bins.csv")
    # Pool repeated age-horizon records for visualization only.
    for k in ("predicted", "observed"):
        bins[k] *= bins.n
    pooled = bins.groupby(["method", "bin_left"], as_index=False)[["n","predicted","observed"]].sum()
    for k in ("predicted", "observed"):
        pooled[k] /= pooled.n
    pooled.to_csv(out / "pooled_bins.csv", index=False)
    route = pd.read_csv(out / "route_reliability_bins.csv").query("multiplier == 1 and retained == .35")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fig.subplots_adjust(wspace=.32, top=.78, bottom=.25)
    fig.suptitle("Persistence calibration changes with age and evaluation population",
                 x=.09, y=1, ha="left", weight="bold", size=16)
    ax = axes[0]
    t = cells.query("horizon_min == 10")
    one = t[t.method.eq("v2")]
    ax.plot(range(len(one)), one.observed, color=INK, marker="o", label="Observed", lw=2)
    for m, color in COLORS.items():
        ax.plot(range(len(one)), t[t.method.eq(m)].predicted, color=color,
                label=m.upper() if m=="v2" else m, marker=".", lw=1.6)
    ax.set(xticks=range(len(one)), xticklabels=one.elapsed_min, xlabel="Elapsed age (min)",
           ylabel="Persistence probability", ylim=(.45,1.035))
    ax.set_title("Ten minutes ahead", loc="left")
    for ax, data, label, lower in zip(axes[1:], [pooled, route],
            ["Test cohort · 63 cells pooled", "Main routes · 3,438 active"], [0,.69]):
        ax.plot([lower,1],[lower,1], "--", color="#8793a4")
        for m, color in COLORS.items():
            d = data[data.method.eq(m)]
            ax.plot(d.predicted, d.observed, color=color, lw=1.3)
            ax.scatter(d.predicted, d.observed, s=12+70*np.sqrt(d.n/d.n.max()), color=color,
                       edgecolor="white", linewidth=.6, zorder=3)
        ax.set(xlim=(lower-.01,1.02), ylim=(-.02 if not lower else .45,1.035),
               xlabel="Mean forecast in bin", ylabel="Observed fraction")
        ax.set_title(label, loc="left")
    for ax in axes:
        ax.grid(axis="y", color="#e5eaf0")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc="lower center")
    save(fig, out, "calibration")


def routing(out):
    table = pd.read_csv(out / "by_condition.csv")
    order = ["status","point","v2","KM-Global","KM-Recent","oracle","dynamic","ebksp"]
    matrix = table.pivot(index="method", columns=["retained","multiplier"],
                         values="saved_per_trip_s").sort_index(axis=1).loc[order]
    fig, ax = plt.subplots(figsize=(10.6, 4.7))
    fig.subplots_adjust(top=.76, left=.18, bottom=.13)
    fig.text(.025,.965,"Seconds saved per trip against status-only", weight="bold", size=16)
    fig.text(.025,.9,"Positive values indicate faster travel. Each cell compares the same 5,000 departures.")
    cmap = LinearSegmentedColormap.from_list("effects", ["#e99d75","#f2f5f9","#65beac"])
    ax.imshow(np.sign(matrix)*np.log1p(1000*abs(matrix)), vmin=-13, vmax=8, aspect="auto",
              cmap=LinearSegmentedColormap.from_list("effects", [(0,cmap(0.)),(13/21,cmap(.5)),(1,cmap(1.))]))
    ax.set(yticks=range(8), yticklabels=["Status-only","Point","V2",*list(COLORS)[1:],
             "Greedy oracle","Dynamic","Adapted EBKSP"], xticks=range(6),
           xticklabels=["0.75×","1×","1.25×"]*2)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7)
    ax.text(1,-1.27,"35% retained capacity",ha="center",weight="bold")
    ax.text(4,-1.27,"65% retained capacity",ha="center",weight="bold")
    for (i,j), x in np.ndenumerate(matrix.to_numpy()):
        ax.text(j,i, "0" if x==0 else (f"{x:+.6f}" if abs(x)<1 else f"{x:+.3f}"),
                va="center",ha="center", weight="bold" if i in (3,4) else "normal")
    ax.axvline(2.5,color="white",lw=4)
    ax.set_xlabel("Ambient demand multiplier   ·   Shading uses a signed logarithmic scale")
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, out, "routing_comparison")


def margins(out):
    switches = pd.read_csv(out / "oracle_switches.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10,4.4), sharey=True)
    fig.subplots_adjust(top=.76,bottom=.24)
    fig.suptitle("Expected waits stayed above the cost of the detour", x=.07, y=.99,
                 ha="left", weight="bold", size=16)
    for ax, (mult, group) in zip(axes, switches.groupby("multiplier")):
        ax.axhline(0, color=INK, lw=1)
        for name, color in {**COLORS, "oracle":INK}.items():
            x = np.sort(group[name+"_wait_s"]-group.detour_s)
            ax.plot(np.linspace(0,100,len(x)), x, lw=2, color=color,
                    label={"v2":"V2", "oracle":"Greedy oracle"}.get(name, name))
        ax.set_title(f"{mult:g}× demand  ·  {len(group)} oracle switches", loc="left")
        ax.set_xlabel("Within-method percentile")
        ax.grid(axis="y", color="#e5eaf0")
    axes[0].set_ylabel("Projected wait minus detour (s)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc="lower center")
    save(fig, out, "switch_margins")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    calibration(out)
    routing(out)
    margins(out)
