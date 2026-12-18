"""Verify Day 2 controls, measure matched effects, and separate the two histories."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from phase3b_prediction import FORECASTS, evaluate
from phase3b_run import DIAG, GRID, KM, METHODS, PAIR

EPS = 1e-7
COND = PAIR[:2]
KEY = PAIR + ["vehicle"]
RUN = PAIR + ["method"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def verify(trips, fixed, runs):
    original = read(GRID / "trips.csv.gz")
    original = original[original.method.ne("static")]
    controls = trips[~trips.method.isin(KM)]
    assert len(controls) == len(original) == 180000
    keys = RUN + ["vehicle"]
    a, b = (df.set_index(keys).sort_index() for df in (controls, original))
    pd.testing.assert_index_equal(a.index, b.index)
    for k in a:
        if k in ("route", "active", "bypass", "off_original", "same_state_diff",
                 "unnecessary", "missed", "replay_diff", "depart_min"):
            np.testing.assert_array_equal(a[k], b[k])
        else:
            np.testing.assert_allclose(a[k], b[k], atol=EPS, rtol=0, equal_nan=True)
    assert len(runs) == 2400 and len(trips) == 240000 and len(fixed) == 30000
    assert not fixed.duplicated(KEY).any() and not trips.duplicated(keys).any()
    assert runs.groupby(PAIR).input_sha256.nunique().eq(1).all()
    assert trips.groupby(RUN).size().eq(100).all() and trips.groupby(KEY).depart_min.nunique().eq(1).all()
    assert runs.final_queue_veh.abs().le(1e-6).all()
    assert (runs.queue_in_veh-runs.queue_out_veh).abs().le(1e-6).all()
    assert (trips.regret_s >= -EPS).all() and (trips.extra_s >= -EPS).all()
    for k in KM:
        assert (fixed[k+"_wait_s"] <= fixed.status_wait_s+EPS).all()
    floor = read(DIAG / "conditional_wait_floor.csv")
    previous = floor[floor.oracle_change].set_index(KEY).sort_index()
    current = fixed[fixed.oracle_route.ne(fixed.status_route)].set_index(KEY).sort_index()
    pd.testing.assert_index_equal(current.index, previous.index)
    np.testing.assert_allclose(current.oracle_saved_s, previous.oracle_gain_s, atol=EPS, rtol=0)
    assert len(current) == 155 and sum(current.index.get_level_values("multiplier") == 1.) == 34
    print("180,000 historical control trips agree, including exact routes and departures.")
    print("2,400 runs, 240,000 trips, 30,000 fixed states. All 155 oracle keys and gains reconciled.")
    return current.join(previous[["min_expected_s", "p_min"]]).reset_index()


def compare(trips, fixed):
    base = trips[trips.method.eq("status")][KEY+["travel_s", "route"]]
    base = base.rename(columns={"travel_s":"base_s", "route":"base_route"})
    merged = trips.merge(base, on=KEY, validate="many_to_one")
    merged["replay_saved_s"] = merged.base_s-merged.travel_s
    assert merged.replay_diff.eq(merged.route.ne(merged.base_route)).all()
    contrasts = []
    for m in METHODS:
        part = merged[merged.method.eq(m)].merge(fixed, on=KEY, suffixes=("", "_fixed"),
                                                validate="one_to_one")
        assert part.base_route.eq(part.status_route).all()
        assert part.active.eq(part.active_fixed).all()
        np.testing.assert_allclose(part.base_s, part.status_travel_s, atol=EPS, rtol=0)
        direct = part[m+"_route"].ne(part.status_route)
        oracle = part.oracle_route.ne(part.status_route)
        recovered = oracle & part[m+"_route"].eq(part.oracle_route)
        new = direct & ~oracle
        gain = part[m+"_saved_s"]
        replay = part.replay_diff.eq(1)
        part = part.assign(fixed_changes=direct, beneficial=gain.gt(EPS), harmful=gain.lt(-EPS),
                           neutral=direct & gain.abs().le(EPS), fixed_saved_s=gain,
                           oracle_changes=oracle, recovered=recovered, unrecovered=oracle & ~recovered,
                           recovered_s=gain.where(recovered, 0), new_errors=new,
                           new_error_cost_s=(-gain).where(new, 0),
                           missed_oracle_s=part.oracle_saved_s.where(oracle & ~recovered, 0),
                           replay_only=replay & ~direct, replay_only_saved_s=part.replay_saved_s.where(
                               replay & ~direct, 0), replay_better=part.replay_saved_s.gt(EPS),
                           replay_worse=part.replay_saved_s.lt(-EPS))
        contrasts.append(part)
    return pd.concat(contrasts, ignore_index=True)


SUMS = ["delay_s", "extra_s", "regret_s", "unnecessary", "missed", "bypass",
        "fixed_changes", "beneficial", "harmful", "neutral", "fixed_saved_s",
        "oracle_changes", "recovered", "unrecovered", "recovered_s", "new_errors",
        "new_error_cost_s", "missed_oracle_s", "same_state_diff", "replay_diff",
        "replay_only", "replay_only_saved_s", "replay_better", "replay_worse", "replay_saved_s"]


def aggregate(data, runs, keys):
    groups = data.groupby(keys, sort=False)
    out = groups[SUMS].sum()
    out["vehicles"] = groups.size()
    out["mean_trip_s"] = groups.travel_s.mean()
    out["mean_regret_s"] = groups.regret_s.mean()
    out["saved_per_trip_s"] = groups.replay_saved_s.mean()
    out["saved_pct"] = 100*out.replay_saved_s/groups.base_s.sum()
    out["delay_saved_pct"] = 100*out.replay_saved_s/(out.delay_s+out.replay_saved_s)
    g = runs.groupby(keys, sort=False)
    out["runs"] = g.size()
    out["mean_peak_veh"] = g.queue_peak_veh.mean()
    out["max_peak_veh"] = g.queue_peak_veh.max()
    out["mean_recovery_min"] = g.recovery_min.mean()
    out["runtime_s"] = g.runtime_s.sum()
    out["policy_ms_per_trip"] = g.policy_ms.sum()/out.vehicles
    assert out.fixed_changes.eq(out.beneficial+out.harmful+out.neutral).all()
    return out.reset_index()


def analyze(out):
    trips, fixed = [pd.concat([read(out / f"{kind}_{n}.csv.gz") for n in range(6)],
                              ignore_index=True) for kind in ("trips", "fixed")]
    runs = read(out / "runs.csv")
    switches = verify(trips, fixed, runs)
    switches.to_csv(out / "oracle_switches.csv", index=False)
    contrasts = compare(trips, fixed)
    for level, keys in [("pair", RUN), ("incident", COND+["incident", "method"]),
                        ("condition", COND+["method"])]:
        table = aggregate(contrasts, runs, keys)
        if level == "pair":
            delta = table.set_index(RUN).delay_s.sort_index()
            np.testing.assert_allclose(delta, runs.set_index(RUN).total_delay_s.sort_index(),
                                       atol=EPS, rtol=0)
            grouped = table.groupby(COND+["method"]).replay_saved_s
            pairs = grouped.agg(better=lambda x: sum(x > EPS), worse=lambda x: sum(x < -EPS),
                                tied=lambda x: sum(abs(x) <= EPS))
        if level == "condition":
            table = table.join(pairs, on=keys)
        table.to_csv(out / f"by_{level}.csv", index=False)
    print(table.query('retained == .35')[COND+["method", "mean_trip_s", "saved_per_trip_s",
          "fixed_changes", "recovered", "new_errors", "replay_diff", "replay_only"]].to_string(index=False))
    errors = contrasts[contrasts.method.isin(KM) & contrasts.new_errors]
    errors[KEY+["method","age_min","approach_min","remaining_min","detour_s","fixed_saved_s",
                "replay_saved_s","KM-Global_wait_s","KM-Recent_wait_s"]].to_csv(
                    out / "km_new_errors.csv", index=False)
    rows, bins, cost = [], [], []
    for (m, k), states in fixed[fixed.active].groupby(COND, sort=False):
        for name in FORECASTS:
            key = dict(multiplier=m, retained=k, method=name)
            rows.append(evaluate(states[name+"_p"], states.persists, bins, **key))
            subset = states[states.status_route.ne(states.oracle_route)]
            if len(subset):
                gap = subset[name+"_wait_s"]-subset.detour_s
                cost.append(dict(**key, switches=len(subset), mean_detour_s=subset.detour_s.mean(),
                    mean_p=subset[name+"_p"].mean(), mean_wait_s=subset[name+"_wait_s"].mean(),
                    min_wait_minus_detour_s=gap.min(), oracle_wait_s=subset.oracle_wait_s.mean(),
                    recoveries=gap.le(0).sum(), oracle_gain_s=subset.oracle_saved_s.sum()))
    pd.DataFrame(rows).to_csv(out / "route_persistence.csv", index=False)
    pd.DataFrame(bins).to_csv(out / "route_reliability_bins.csv", index=False)
    pd.DataFrame(cost).to_csv(out / "switch_costs.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    analyze(parser.parse_args().output)
