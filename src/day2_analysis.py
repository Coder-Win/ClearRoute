"""Summaries of paired differences and out-of-sample diagnostics. No fitting."""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from day2_audit import PARQUET, digest
from day2_scenarios import ROOT

TEAL = "#00766C"
RUST = "#BD4824"
INK = "#1B3147"
GREY = "#627588"
LABELS = ["Static", "Dynamic", "Status only", "Point", "EBKSP", "V2", "Oracle"]


def diagnostics(out):
    frame = pd.read_parquet(PARQUET)
    rows = []
    for t in [0, 15, 30, 60, 90]:
        for h in [5, 10, 30, 60]:
            active = frame[(frame.duration_time > t) &
                           (frame.event_observed.eq(1) | frame.time_lower.gt(t+h))]
            y = (active.duration_time > t+h).astype(float)
            for sigma in [.82, .72]:
                m = active.pred_aft_time
                p = (1+(t/m)**(1/sigma))/(1+((t+h)/m)**(1/sigma))
                rows.append(dict(elapsed_min=t, horizon_min=h, scale=sigma, n=len(y),
                                 observed=y.mean(), predicted=p.mean(), brier=((p-y)**2).mean(),
                                 status_brier=((1-y)**2).mean()))
    pd.DataFrame(rows).to_csv(out/"conditional_diagnostics.csv", index=False)


def estimates(folder, out):
    pairs = pd.read_csv(folder/"paired.csv")
    keys = ["multiplier", "retained", "scale"]
    if "nodes" in pairs:
        keys += ["ramp_min", "nodes"]
    for condition, block in pairs.groupby(keys):
        delta = block.delta_total_delay_s
        # Average over seeds first. The incident is the unit for influence checks.
        incidents = block.groupby("incident").delta_total_delay_s.mean()
        leave_out = (incidents.sum()-incidents)/(len(incidents)-1)
        yield dict(experiment=folder.name, **dict(zip(keys, condition)), pairs=len(block),
                   delta_s=delta.mean(), pct_delay=100*delta.mean()/block.status_total_delay_s.mean(),
                   delta_trip_s=block.delta_mean_travel_s.mean(),
                   pct_trip=100*block.delta_mean_travel_s.mean()/block.status_mean_travel_s.mean(),
                   wins=(delta < -1e-7).sum(), losses=(delta > 1e-7).sum(),
                   ties=(delta.abs() <= 1e-7).sum(), min_delta_s=delta.min(), max_delta_s=delta.max(),
                   leave_one_incident_out_min_s=leave_out.min(), leave_one_incident_out_max_s=leave_out.max(),
                   same_state=block.v2_same_state_diff.sum(), replay=block.v2_replay_diff.sum())
    pairs.groupby(keys+["incident"]).mean(numeric_only=True).drop(columns="seed").to_csv(
        out/(folder.name+"_by_incident.csv"))


def decorate(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E4E9EC")


def plots(study, out):
    plt.rcParams.update({"font.size":10, "text.color":INK, "axes.labelcolor":GREY,
                         "xtick.color":GREY, "ytick.color":INK, "axes.titleweight":"bold"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    for ax, name, title in zip(axes, ("bpr_expanded", "queue_grid"),
                               ("Day 1 traffic model", "Point queue with recovery")):
        x = pd.read_csv(study/name/"means.csv").query("multiplier == 1 and retained == 0.35")
        colors = [GREY, GREY, INK, GREY, GREY, TEAL, GREY]
        bars = ax.barh(LABELS, x.total_delay_s/60, color=colors, height=.60)
        ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=9)
        ax.set_xlim(0, x.total_delay_s.max()/60*1.25)
        ax.set_title(title, loc="left", pad=14)
        ax.set_xlabel("Delay per 100 trips (minutes)")
        decorate(ax)
    axes[0].invert_yaxis()
    fig.suptitle("Mean fleet delay across 50 paired scenarios", x=.12, ha="left",
                 fontsize=16, fontweight="bold")
    fig.subplots_adjust(top=.80, bottom=.16, wspace=.14)
    fig.savefig(out/"policy_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    block = pd.read_csv(study/"queue_grid/paired.csv").query("retained == 0.35")
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    ids = sorted(block.incident.unique())
    for ax, m in zip(axes, (1, 1.25)):
        df = block[block.multiplier == m]
        decorate(ax)
        ax.axvline(0, color=GREY, lw=1)
        for seed, g in df.groupby("seed"):
            y = [ids.index(k)+(seed-44)*.135 for k in g.incident]
            d = g.delta_total_delay_s
            ax.scatter(d, y, s=24, color=np.where(d < -1e-7, TEAL, np.where(d > 1e-7, RUST, "#B2C1CA")))
        ax.set_yticks(range(len(ids)), ids)
        ax.set_xlim(-100, 101)
        ax.set_xlabel("V2 minus status-only delay (seconds per 100 trips)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
        ax.set_title(f"{m:g}× background demand", loc="left", pad=12)
    axes[0].invert_yaxis()
    fig.suptitle("Most incident and seed pairs produced identical fleet delay",
                 x=.12, ha="left", fontweight="bold", fontsize=15)
    fig.text(.12, .9, "35% capacity retained. Each row shows seeds 42 to 46 from top to bottom. "
             "Green indicates less delay with V2, orange indicates more.", fontsize=9)
    fig.subplots_adjust(top=.80, bottom=.13, wspace=.13)
    fig.savefig(out/"paired_effects.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def analyze(study):
    out = study/"analysis"
    out.mkdir(exist_ok=False)
    folders = sorted(study.glob("*/paired.csv"))
    summary = pd.DataFrame([row for path in folders for row in estimates(path.parent, out)])
    summary.to_csv(out/"effects.csv", index=False)
    grid = pd.read_csv(study/"queue_grid/trips.csv.gz")
    grid.query('method == "v2" and same_state_diff == 1').to_csv(out/"changed_choices.csv", index=False)
    diagnostics(out)
    plots(study, out)
    with (out/"SHA256SUMS").open("x") as stream:
        for path in sorted(study.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                stream.write(f"{digest(path)}  {path.relative_to(study)}\n")


if __name__ == "__main__":
    analyze(ROOT/sys.argv[1])
