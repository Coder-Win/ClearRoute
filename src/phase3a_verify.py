"""Read-only consistency checks for the diagnostic tables and archived inputs."""
import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd

BASE = Path("reports/v3/diagnostics")
STUDY = Path("reports/v2/day2/study01")


def verify():
    if not __debug__:
        raise RuntimeError("Do not use -O")
    lines=[]
    inventory=pd.read_csv(BASE/"input_inventory.csv")
    for row in inventory.itertuples():
        assert hashlib.sha256(Path(row.file).read_bytes()).hexdigest()==row.sha256
    archived=(STUDY/"analysis/SHA256SUMS").read_text().splitlines()
    for line in archived:
        expected,name=line.split("  ",1)
        assert hashlib.sha256((STUDY/name).read_bytes()).hexdigest()==expected
    lines.append(f"Verified {len(inventory)} input artifacts and {len(archived)} Day 2 inventory hashes.")
    count=0
    for source in sorted(STUDY.glob("*/trips.csv.gz")):
        name=source.parent.name
        orig=pd.read_csv(source)
        diagnostic=pd.read_csv(BASE/(name+"_vehicles.csv.gz"))
        for col in ["incident","seed","vehicle","active","multiplier","retained","scale","ramp_min","nodes",
                    "method","route","travel_s","extra_s","depart_min"]:
            if col not in orig:
                continue
            key=dict(method="anchor",route="chosen",travel_s="chosen_realized_s",
                     extra_s="chosen_extra_s",depart_min="age_min").get(col,col)
            if col in ("travel_s","extra_s","depart_min"):
                np.testing.assert_allclose(orig[col],diagnostic[key],rtol=1e-10,atol=1e-7)
            else:
                np.testing.assert_array_equal(orig[col],diagnostic[key])
        count+=len(orig)
    assert count==362600
    lines.append(f"Reconciled all {count:,} assignments and realized times across five folders.")
    value=pd.read_csv(BASE/"value_by_pair.csv")
    direct=pd.read_csv(BASE/"direct_by_state.csv")
    assert len(value)==1554 and len(direct)==3626*3
    assert (direct.changes==direct.beneficial+direct.harmful+direct.neutral).all()
    for col in ["mean_travel_s","total_delay_s"]:
        delta=value["first_"+col]-value["second_"+col]
        np.testing.assert_allclose(delta,value["delta_"+col],atol=1e-8)
        np.testing.assert_allclose(100*delta/value["first_"+col],value["pct_"+col],atol=1e-8)
    lines.append("Checked all 1,554 paired contrasts and 10,878 direct comparisons.")
    s=pd.read_csv(BASE/"persistence.csv")
    assert len(s)==504 and s.n.min()>0
    groups=["elapsed_min","horizon_min","method"]
    b=pd.read_csv(BASE/"reliability_bins.csv")
    b["error"]=b.n*abs(b.pred-b.observed)
    a=b.groupby(groups).agg({"n":"sum","error":"sum"})
    score=s.set_index(groups).loc[a.index]
    np.testing.assert_array_equal(a.n,score.n)
    np.testing.assert_allclose(a.error/a.n,score.ece,atol=1e-12)
    lines.append("Reconciled risk sets and expected calibration error for 504 estimates.")
    f=pd.read_csv(BASE/"conditional_wait_floor.csv")
    assert (f.min_expected_s<=f.expected_s+1e-6).all()
    assert len(f[f.oracle_change])==155 and not f[f.oracle_change].achievable_stay.any()
    main=pd.read_csv(BASE/"opportunity.csv").query(
        'incident=="all" and experiment=="queue_grid" and anchor=="status" and multiplier==1 and retained==.35')
    assert main[["active","sensitive","oracle_changes","v2_changes"]].values.tolist()==[[3438,416,34,12]]
    lines.append("Checked main decision counts and 155 oracle switches against the median limit.")
    for md in BASE.glob("*.md"):
        for link in re.findall(r'\]\(([^)]+)\)',md.read_text()):
            if not link.startswith("https://") and link != "phase3a_checks.txt":
                assert (md.parent/link).exists(),(md,link)
    lines.append("Verified local links in the diagnostic reports.")
    print("\n".join(lines))
    (BASE/"phase3a_checks.txt").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    verify()
