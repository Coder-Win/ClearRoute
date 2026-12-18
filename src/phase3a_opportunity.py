"""Aggregate paired evidence and bound the effect of changing the AFT median."""
import json
import numpy as np
import pandas as pd

from day2_queue import Rates, Timeline, at_entry
from phase3a_routes import OUT, STUDY

KEYS = ["experiment","queue","multiplier","retained","scale","ramp_min","nodes"]


def totals(frame, keys):
    rows=[]
    for key,x in frame.groupby(keys+["contrast"]):
        r=dict(zip(keys+["contrast"],key))
        f,g=r["contrast"].split("_")
        r.update(pairs=len(x),improved=(x.delta_total_delay_s>1e-7).sum(),
                 worse=(x.delta_total_delay_s< -1e-7).sum(),replay_changes=x.replay_changes.sum())
        for col in ["mean_travel_s","total_delay_s"]:
            r["delta_"+col]=x["delta_"+col].mean()
            r["pct_"+col]=100*x["delta_"+col].sum()/x["first_"+col].sum()
        for anchor,m in [("first",f),("second",g)]:
            for metric in ("changes","beneficial","harmful","neutral","saved_s","saves_ge_1s"):
                r[anchor+"_"+metric]=x[m+"_state_"+metric].sum()
        rows.append(r)
    return pd.DataFrame(rows)


def floors(grid):
    results=[]
    for (case,seed,mult,k),g in grid.groupby(["incident","seed","multiplier","retained"]):
        d=json.loads((STUDY/"scenarios"/(case+".json")).read_text())
        _,_,_,c,b=next(x for x in d["initial"] if x[:2]==d["edge"])
        rates=Rates(b*mult/60,c/60,k)
        line=Timeline(rates,d["simulated_clear_min"])
        for r in g.itertuples():
            t=r.age_min
            v=line.observe(t)
            entry=t+r.original_eta_min
            assert abs(v.backlog-r.queue_veh)<1e-6
            if r.region=="clearance_can_matter":
                # As median -> 0 the conditional quantile tends to t/(1-u)^sigma.
                # FIFO delay is monotone in D. This lower bound preserves Day 2 quadrature.
                ds=[t/(1-(i+.5)/r.nodes)**r.scale for i in range(r.nodes)]
                minimum=sum(rates.wait_s(at_entry(v,t,entry,x),entry,x) for x in ds)/r.nodes
                assert minimum<=r.expected_extra_s+1e-6
                results.append(dict(incident=case,seed=seed,multiplier=mult,retained=k,vehicle=r.vehicle,
                    age_min=t,h_min=r.original_eta_min,detour_s=r.detour_s,min_expected_s=minimum,
                    achievable_stay=minimum<r.detour_s,expected_s=r.expected_extra_s,
                    true_clearance_extra_s=r.oracle_extra_s,actual_remaining_min=r.actual_remaining_min,
                    oracle_change=r.status_route!=r.oracle_route,v2_change=r.status_route!=r.v2_route,
                    p_min=(t/entry)**(1/r.scale),p_pred=r.persistence,
                    clears_before_entry=not r.entry_active,oracle_gain_s=r.status_oracle_gain_s))
            if r.chosen==0:
                line.assign(entry,r.vehicle)
    return pd.DataFrame(results)


def aggregate(g):
    a=g[g.active]
    viable=a[a.region=="clearance_can_matter"]
    return dict(trips=len(g),active=len(a),cleared=len(g)-len(a),
        bypass_faster=(a.detour_s<0).sum(),stay_even_active=(a.region=="stay_even_if_active").sum(),
        bypass_despite_clear=(a.region=="bypass_even_if_cleared_now").sum(),
        sensitive=len(viable),sensitive_clears_by_entry=(~viable.entry_active).sum(),
        clears_by_entry=(~a.entry_active).sum(),effect_under_1s=(a.status_extra_s<1).sum(),
        persistent_wait_over_60s=(a.status_extra_s>=60).sum(),detour_over_60s=(a.detour_s>=60).sum(),
        capped_routes=(a.original_vc>=2).sum(),over_capacity=(a.load_to_discharge>1).sum(),
        oracle_changes=(a.status_route!=a.oracle_route).sum(),v2_changes=(a.status_route!=a.v2_route).sum(),
        direct_oracle_s=a.status_oracle_gain_s.sum(),direct_v2_s=a.status_v2_gain_s.sum(),
        overlap_median=a.edge_jaccard.median(),overlap_max=a.edge_jaccard.max(),
        eta_p10=a.original_eta_min.quantile(.1),eta_p50=a.original_eta_min.median(),
        eta_p90=a.original_eta_min.quantile(.9),median_age=a.age_min.median(),
        actual_remaining_median=a.actual_remaining_min.median(),
        median_detour_s=a.detour_s.median(),median_free_detour_s=a.free_detour_s.median(),
        wait_status_median=a.status_extra_s.median(),wait_v2_median=a.expected_extra_s.median(),
        wait_actual_median=a.original_realized_extra_s.median(),
        p_mean=a.persistence.mean(),observed=a.entry_active.mean(),
        brier=((a.persistence-a.entry_active.astype(int))**2).mean(),status_brier=(~a.entry_active).mean())


def execute():
    frame=pd.read_csv(OUT/"value_by_pair.csv")
    assert len(frame)==3*518 and not frame.duplicated(KEYS+["incident","seed","contrast"]).any()
    wide=frame.pivot(index=KEYS+["incident","seed"],columns="contrast",values="delta_total_delay_s")
    np.testing.assert_allclose(wide.status_oracle,wide.status_v2+wide.v2_oracle,atol=1e-7)
    for keys,name in [(KEYS,"condition"),(KEYS+["incident"],"incident")]:
        totals(frame,keys).to_csv(OUT/("value_by_"+name+".csv"),index=False)
    records=[]
    count=0
    for p in sorted(OUT.glob("*_vehicles.csv.gz")):
        x=pd.read_csv(p)
        count+=len(x)
        for key,g in x.groupby(KEYS+["anchor"]):
            meta=dict(zip(KEYS+["anchor"],key))
            records.append(dict(**meta,incident="all",**aggregate(g)))
            if meta["anchor"] in ["status","v2","oracle"]:
                for case,j in g.groupby("incident"):
                    records.append(dict(**meta,incident=case,**aggregate(j)))
        if p.name=="queue_grid_vehicles.csv.gz":
            status=x[x.anchor=="status"]
            floors(status).to_csv(OUT/"conditional_wait_floor.csv",index=False)
            active=status[status.active].copy()
            active["horizon_bin"]=pd.cut(active.original_eta_min,[-1,5,8,10,15,1000])
            durations={d.stem:json.loads(d.read_text())["simulated_clear_min"]
                       for d in (STUDY/"scenarios").glob("A-*.json")}
            active["duration_bin"]=pd.cut(active.incident.map(durations),[0,60,75,90,120,1000])
            active["overlap_bin"]=pd.cut(active.edge_jaccard,[-1,.1,.25,.5,1])
            active["background_over_discharge"]=active.load_to_discharge>1
            active["max_vc_capped"]=active.original_vc>=2
            bins=[]
            for feature in ["horizon_bin","duration_bin","overlap_bin","region","background_over_discharge","max_vc_capped"]:
                for (m,k,b),z in active.groupby(["multiplier","retained",feature],observed=True):
                    bins.append(dict(multiplier=m,retained=k,feature=feature,group=str(b),**aggregate(z)))
            pd.DataFrame(bins).to_csv(OUT/"opportunity_by_group.csv",index=False)
    assert count==362600
    pd.DataFrame(records).to_csv(OUT/"opportunity.csv",index=False)
    print(count,"vehicle rows and",len(wide),"incident-seed-condition records verified")


if __name__=="__main__":
    execute()
