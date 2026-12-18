"""Compare reference artifacts and independently check FIFO thresholds. Offline only."""
import argparse
import hashlib
import json
from math import inf
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import BASE, SCENARIOS, restore, bounds

REFERENCE = Path(__file__).resolve().parent / "results"
KEY = ["condition", "incident", "seed", "vehicle"]
FLOATS = ["age_min","approach_min","break_even_remaining_min","observed_remaining_min"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_lineage(out):
    """Read-only linkage from the archived prediction products to the frozen trials."""
    reliability = Path("reports/reliability")
    phase1 = Path("reports/phase1")
    test = pd.read_parquet(reliability/"calibrated_test_predictions.parquet").set_index(
        "ID",verify_integrity=True)
    gate = pd.read_parquet(reliability/"reliability_gate_test_results.parquet").set_index(
        "ID",verify_integrity=True).loc[test.index]
    demo = read(phase1/"final_gated_predictions_85k.csv").set_index(
        "ID",verify_integrity=True).loc[test.index]
    assert len(test)==7577 and test.pred_aft_time.equals(gate.pred_aft_time)
    print("Gate counts",gate.reliability_status.value_counts().to_dict())
    rows = []
    for path in sorted(SCENARIOS.glob("A-*.json")):
        d = json.loads(path.read_text())
        incident = d["incident"]
        p = test.loc[incident]
        assert p.event_observed==1 and d["simulated_clear_min"]==p.raw_duration_mins
        for field,col in [("median_min","pred_aft_time"),("q50","pred_q50"),
                          ("lo","cal_q10"),("hi","cal_q90")]:
            assert d[field]==p[col]
        rows.append(dict(incident=incident, gate_status=gate.at[incident,"reliability_status"],
                         aft_min=d["median_min"], q50_min=d["q50"], lo_min=d["lo"],
                         hi_min=d["hi"], demo_point_min=demo.at[incident,"pred_soft_moe_aft"],
                         direction=d["direction"], simulated_clear_min=d["simulated_clear_min"]))
    assert len(rows)==10
    pd.DataFrame(rows).to_csv(out/"forecast_linkage.csv", index=False)
    for name, df in [("demo",demo),("routing",test)]:
        density = df.gate_q_semantic_density
        print(name,"density range",density.min(),density.max(),"outside [0,1]",
              (~density.between(0,1)).sum())
    for col in ("pred_aft_time","pred_q50"):
        print("Demo point differs by >1 min from",col,
              ((demo.pred_soft_moe_aft-test[col]).abs()>1).sum())
    for filename in ("moe_split_predictions.csv","unified_split_predictions.parquet"):
        df = read(phase1/filename) if filename.endswith(".csv") else pd.read_parquet(reliability/filename)
        delta = df.set_index("ID",verify_integrity=True).loc[test.index,"pred_aft_time"]-test.pred_aft_time
        print(filename,"AFT differences >1 min",delta.abs().gt(1).sum())
    path = BASE/"training_followup.csv.gz"
    delta = (read(path).follow_min-pd.read_csv(path).follow_min).abs()
    print("Training follow-up parser differences",delta.gt(0).sum(),"max min",delta.max())


def compare(out):
    files = []
    for f in ("input_hashes.json","summary.csv","per_run.csv","thresholds.csv"):
        a, b = digest(REFERENCE/f), digest(out/f)
        files.append(dict(file=f, original=a, replay=b, byte_equal=a==b))
        if f != "thresholds.csv":
            assert a==b, f
    pd.DataFrame(files).to_csv(out/"file_comparison.csv",index=False)
    inputs = json.loads((out/"input_hashes.json").read_text())
    assert len(inputs)==24 and all(digest(Path(f))==h for f,h in inputs.items())
    a,b = [read(folder/"thresholds.csv") for folder in (REFERENCE,out)]
    assert len(a)==len(b)==2585 and not a.duplicated(KEY).any()
    pd.testing.assert_frame_equal(a.drop(columns=FLOATS), b.drop(columns=FLOATS), check_exact=True)
    diffs = []
    for col in FLOATS:
        error = (a[col]-b[col]).abs()
        assert error.le(1e-12).all()
        for j in error[error>0].index:
            diffs.append(dict(**a.loc[j,KEY].to_dict(),field=col,reference=a.loc[j,col],
                              replay=b.loc[j,col],abs_min=error[j]))
        print(col, "changed",error.gt(0).sum(),"maximum absolute minutes",error.max(),
              "max local float spacings",(error/np.spacing(a[col])).max())
    delta = pd.DataFrame(diffs,columns=[*KEY,"field","reference","replay","abs_min"])
    delta.to_csv(out/"threshold_differences.csv",index=False)
    print("Distinct affected rows",len(delta.drop_duplicates(KEY)))
    print("Minimum distance of observed remaining time from break-even (min)",
          (b.observed_remaining_min-b.break_even_remaining_min).abs().min())
    return a.set_index(KEY),b.set_index(KEY)


def fifo_wait(s,v,d):
    """Independent closed-form for a single restoration step and fixed earlier arrivals."""
    assert v.rates.ramp_min == 0
    low = v.rates.normal*v.rates.retained
    high = v.rates.normal
    end = s.t+s.horizons[0]
    q, start = v.backlog,s.t
    times = [x for x in v.pending if x<=end]
    for idx,t in enumerate([*times,end]):
        reduced = max(0.,min(t,d)-start)
        normal = t-start-reduced
        # Net accumulation slope can only decrease at restoration.
        q = max(0.,q+(v.rates.background-low)*reduced+(v.rates.background-high)*normal)
        start = t
        if idx<len(times):
            q += 1.
    before = min(q,low*max(0.,d-end))
    return 60*(before/low+(q-before)/high)


def audit(out):
    ref, new = compare(out)
    check_lineage(out)
    records, detail = [], []
    for c in read(BASE/"conditions.csv").itertuples(index=False):
        trips = read(BASE/f"trips_{c.index}.csv.gz")
        fixed = read(BASE/f"fixed_{c.index}.csv.gz").set_index(KEY[1:])
        default = pd.read_csv(BASE/f"fixed_{c.index}.csv.gz").set_index(KEY[1:])
        counts = dict(condition=c.index, cleared=0, stay=0, divert=0, sensitive=0,
                      switches=0, residual_diverts=0, cleared_positive_wait=0,
                      max_wait_error_s=0., max_bracket_min=0., min_oracle_gap_s=inf)
        for (case,seed), rows in trips[trips.method.eq("status")].groupby(["incident","seed"]):
            data = json.loads((SCENARIOS/f"{case}.json").read_text())
            d = data["simulated_clear_min"]
            for j,(s,v,_,route) in enumerate(restore(data,c,seed,rows)):
                k = (case,seed,j)
                record = fixed.loc[k]
                alt = min(range(1,len(s.normal)),key=s.normal.__getitem__)
                detour = s.normal[alt]-s.normal[0]
                oracle_wait = fifo_wait(s,v,d)
                oracle = 0 if oracle_wait<=detour else alt
                assert oracle == record.oracle_route
                err = abs(oracle_wait-record.oracle_wait_s)
                counts["max_wait_error_s"] = max(counts["max_wait_error_s"],err)
                assert err<1e-7
                counts["min_oracle_gap_s"] = min(counts["min_oracle_gap_s"],abs(oracle_wait-detour))
                if not s.active:
                    counts["cleared"] += 1
                    counts["cleared_positive_wait"] += int(oracle_wait>1e-7)
                    assert bounds(s,v) == route == oracle
                    continue
                low,high = fifo_wait(s,v,s.t),fifo_wait(s,v,inf)
                assert low-1e-8<=oracle_wait<=high+1e-8
                assert abs(high-record.status_wait_s)<1e-7
                decision = bounds(s,v)
                if high<=detour:
                    counts["stay"] += 1
                    assert decision==route==oracle==0
                elif low>detour:
                    counts["divert"] += 1
                    counts["residual_diverts"] += int(detour>=0.)
                    assert decision==route==oracle==alt
                else:
                    assert decision is None and route==alt
                    counts["sensitive"] += 1
                    key = (c.index,*k)
                    a,b = ref.loc[key],new.loc[key]
                    limit = b.break_even_remaining_min
                    remaining = d-s.t
                    counts["switches"] += int(oracle==0)
                    assert (oracle==0)==b.oracle_changed==(remaining<=limit)
                    assert abs(b.approach_min-s.horizons[0])<1e-12
                    assert b.observed_remaining_min==default.loc[k,"remaining_min"]
                    assert abs(record.remaining_min-remaining)<1e-12
                    assert abs(a.observed_remaining_min-remaining)<1e-12
                    width = (s.horizons[0]+high/60+1.)/2**38
                    counts["max_bracket_min"] = max(counts["max_bracket_min"],width)
                    assert width<1e-6
                    delays = sorted([0.,max(0.,limit-1e-6),limit,limit+1e-6,s.horizons[0],
                                     remaining,inf,*[x-s.t for x in v.pending]])
                    waits = [fifo_wait(s,v,s.t+x) for x in delays]
                    assert all(x<=y+1e-8 for x,y in zip(waits,waits[1:]))
                    assert fifo_wait(s,v,s.t+max(0.,limit-1e-6))<=detour+1e-8
                    assert fifo_wait(s,v,s.t+limit+1e-6)>detour
                    detail.append(dict(condition=c.index,incident=case,seed=seed,vehicle=j,
                        original_approach=a.approach_min, saved_approach=record.approach_min,
                        replay_approach=b.approach_min, original_remaining=a.observed_remaining_min,
                        replay_remaining=b.observed_remaining_min, exact_remaining=remaining,
                        saved_remaining=record.remaining_min, limit_min=limit, width_min=width,
                        oracle_changed=oracle==0, gap_min=abs(remaining-limit)))
        assert sum(counts[k] for k in ["cleared","stay","divert","sensitive"])==5000
        records.append(counts)
    result = pd.DataFrame(records)
    states = pd.DataFrame(detail)
    assert len(states)==2585 and states.oracle_changed.sum()==155
    assert set(states.set_index(KEY).index)==set(new.index)
    result.to_csv(out/"status_audit.csv",index=False)
    states.to_csv(out/"threshold_audit.csv",index=False)
    print(result.to_string(index=False))
    for col in ("remaining","approach"):
        old,cur,saved = [states[prefix+"_"+col] for prefix in ("original","replay","saved")]
        mask = old!=cur
        print(col,"differing rows matching round-trip Stage 1 values, reference",
              (old[mask]==saved[mask]).sum(),"replay",(cur[mask]==saved[mask]).sum())
    print("All 30,000 status states and 2,585 sensitive thresholds passed independent checks.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("replay",type=Path)
    args=parser.parse_args()
    if not __debug__:
        raise ValueError("Assertions must be enabled")
    audit(args.replay)
