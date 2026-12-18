"""Full local cohort diagnostics. No model fitting or dataset writes."""
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.neighbors import BallTree

from day2_audit import BASE, PARQUET, digest

OUT = Path("reports/v3/diagnostics")
DATA = Path("data/processed")
STUDY = Path("reports/v2/day2/study01")


def save(records, name):
    pd.DataFrame(records).to_csv(OUT/(name+".csv"), index=False)


def inventory(fused, test):
    rows = []
    for path in sorted([p for folder in ("data", "reports", "models") for p in Path(folder).rglob("*.parquet")]
                       +list(Path("reports").rglob("*pred*.csv"))):
        x = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path,low_memory=False)
        r = dict(file=str(path),sha256=digest(path),rows=len(x),columns=len(x.columns),missing_cells=x.isna().sum().sum())
        if "ID" in x:
            r.update(unique=x.ID.nunique(),duplicate_id_rows=x.ID.duplicated().sum(),
                     fused_overlap=x.ID.isin(fused.ID).sum(),test_overlap=x.ID.isin(test.ID).sum())
            ref = x[x.ID.isin(test.ID)].set_index("ID")
            for col in ("pred_aft_time","pred_q50","raw_duration_mins","censor_flag"):
                if col in x:
                    diff = (ref[col]-test.set_index("ID").loc[ref.index,col]).abs()
                    r[col+"_different"] = (diff>1e-6).sum()
            if "chrono_split" in x:
                r["split_disagree"] = (ref.chrono_split!="test").sum()
        rows.append(r)
    save(rows,"input_inventory")


def duration_audit(s, f, test):
    stats, modes, hist, years, overlap, dup, checks = [], [], [], [], [], [], []
    cases = json.loads((STUDY/"scenarios/plan.json").read_text())["expanded"]
    for level, table in [("structural",s), ("fused",f), ("routed",test[test.ID.isin(cases)])]:
        for split,g in [("all",table),*table.groupby("split")]:
            if level=="routed" and split!="all":
                continue
            label = level+"_"+split
            seconds = (g.End_Time-g.Start_Time).dt.total_seconds()
            d = seconds/60
            assert np.isfinite(d).all()
            cap = d.clip(1,1440)
            stats.append(dict(sample=label,n=len(g),minimum=d.min(),p01=d.quantile(.01),
                p25=d.quantile(.25),median=d.median(),p75=d.quantile(.75),p95=d.quantile(.95),
                p99=d.quantile(.99),maximum=d.max(),mean=d.mean(),mean_capped=cap.mean(),
                exact75=(seconds==4500).sum(),near75=((seconds-4500).abs()<=60).sum(),
                integer_min=(seconds%60==0).sum(),multiple5=(seconds%300==0).sum(),
                multiple15=(seconds%900==0).sum(),whole_second=(seconds%1==0).sum(),
                sub10=(d<10).sum(),eq1440=(d==1440).sum(),gt1440=(d>1440).sum(),
                censored=g.censor_flag.sum(),censor_mismatch=((d>=1440)!=g.censor_flag).sum(),
                raw_vs_timestamp=((g.raw_duration_mins-d).abs()>1e-6).sum(),
                raw_vs_capped=((g.raw_duration_mins-cap).abs()>1e-6).sum(),
                target_vs_capped=((g.duration-cap).abs()>1e-6).sum()))
            for sec,n in seconds.value_counts().head(30).items():
                modes.append(dict(sample=label,seconds=sec,minutes=sec/60,count=n,pct=100*n/len(g)))
            for b,n in (seconds//60).value_counts().sort_index().items():
                hist.append(dict(sample=label,minute_floor=int(b),count=n,pct=100*n/len(g)))
        for year,g in table.groupby(table.Start_Time.dt.year):
            sec=(g.End_Time-g.Start_Time).dt.total_seconds()
            years.append(dict(sample=level,year=year,n=len(g),exact75=(sec==4500).sum(),
                              near75=((sec-4500).abs()<=60).sum(),exact360=(sec==21600).sum(),
                              median_min=sec.median()/60))
        if level=="routed":
            continue
        loc=s.set_index("ID").loc[table.ID].reset_index()
        coords=np.radians(loc[["Start_Lat","Start_Lng"]].to_numpy())
        tr=table.split.eq("train").to_numpy()
        te=table.split.eq("test").to_numpy()
        dist=BallTree(coords[tr], metric="haversine").query(coords[te], k=1)[0].ravel()*6371000
        train,testpart=table[tr],table[te]
        trainloc,testloc=loc[tr],loc[te]
        overlap.append(dict(sample=level,train=len(train),test=len(testpart),train_end=train.Start_Time.max(),
            test_start=testpart.Start_Time.min(),train_ends_after_test_start=(train.End_Time>=testpart.Start_Time.min()).sum(),
            train_followup_overlaps=((train.Start_Time+pd.to_timedelta(train.duration,unit='m'))>=testpart.Start_Time.min()).sum(),
            common_ids=testpart.ID.isin(train.ID).sum(),exact_location=(dist<1e-6).sum(),
            within100m=(dist<=100).sum(),within1km=(dist<=1000).sum(),median_m=np.median(dist),
            common_state=testloc.State.isin(trainloc.State).sum(),
            common_state_city=pd.MultiIndex.from_frame(testloc[["State","City"]]).isin(
                pd.MultiIndex.from_frame(trainloc[["State","City"]])).sum(),
            common_description=testpart.Description.isin(train.Description.dropna()).sum()))
        key=pd.DataFrame(dict(minute=loc.Start_Time.dt.floor("min"),lat=loc.Start_Lat.round(4),lon=loc.Start_Lng.round(4)))
        # Sorted scan of all earlier reports within 10 minutes, using exact great-circle threshold.
        seconds=loc.Start_Time.astype("int64").to_numpy()/1e9
        assert np.all(np.diff(seconds)>=0)
        i0=np.searchsorted(seconds,seconds-600)
        a=np.repeat(np.arange(len(loc)),np.arange(len(loc))-i0)
        b=np.arange(len(a))-np.repeat(np.cumsum(np.arange(len(loc))-i0)-(np.arange(len(loc))-i0)-i0,
                                     np.arange(len(loc))-i0)
        lat,lon=coords.T
        near=np.sin((lat[a]-lat[b])/2)**2+np.cos(lat[a])*np.cos(lat[b])*np.sin((lon[a]-lon[b])/2)**2
        a,b=a[near<=np.sin(50/6371000)**2],b[near<=np.sin(50/6371000)**2]
        same=loc.Description.fillna("").str.strip().str.lower().to_numpy()
        dup.append(dict(sample=level,n=len(table),id_repeats=table.ID.duplicated().sum(),
            repeated_time_location=loc.duplicated(["Start_Time","Start_Lat","Start_Lng"]).sum(),
            repeated_minute_grid=key.duplicated().sum(),near_pairs=len(a),near_later_rows=len(np.unique(a)),
            near_same_text=((same[a]==same[b])&(same[a]!="")).sum(),
            near_cross_split=(table.split.to_numpy()[a]!=table.split.to_numpy()[b]).sum(),
            near_train_test=(te[a]&tr[b]).sum()))
        for name,g in table.groupby("split"):
            checks.append(dict(sample=level,split=name,n=len(g),min_start=g.Start_Time.min(),
                max_start=g.Start_Time.max(),max_end=g.End_Time.max(),states=loc.loc[table.split.eq(name).to_numpy(),"State"].nunique(),
                resolution_words=g.Description.str.contains(r"\b(?:cleared|reopened|resolved|removed)\b",case=False,na=False).sum()))
    for name,x in [("durations",stats),("repeated_times",modes),("minute_histogram",hist),
                   ("duration_year",years),("train_test_overlap",overlap),("duplicates",dup),("split_dates",checks)]:
        save(x,name)
    boundaries=[]
    for sample,table in (("structural",s),("fused",f)):
        for split,nxt in [("train","val"),("val","cal"),("cal","test")]:
            g=table[table.split.eq(split)]
            start=table.loc[table.split.eq(nxt),"Start_Time"].min()
            boundaries.append(dict(sample=sample,split=split,next_split=nxt,cut=start,
                raw_end_overlaps=(g.End_Time>=start).sum(),
                capped_end_overlaps=((g.Start_Time+pd.to_timedelta(g.duration,unit="m"))>=start).sum()))
    save(boundaries,"split_boundaries")
    aligned=s.set_index("ID").loc[f.ID].reset_index()
    assert (aligned.Start_Time==f.Start_Time).all() and (aligned.End_Time==f.End_Time).all()
    rows=[]
    for field in ["City","County","State","Street","Weather_Condition"]:
        val=aligned[field]
        global_freq=val.map(val.value_counts(normalize=True)).fillna(0)
        train_freq=val.map(val[f.split.eq("train")].value_counts(normalize=True)).fillna(0)
        actual=f["struct_"+field]
        rows.append(dict(field=field,full_matches=np.isclose(actual,global_freq,atol=1e-12,rtol=0).sum(),
                         train_only_matches=np.isclose(actual,train_freq,atol=1e-12,rtol=0).sum(),
                         train_rows_changed=((abs(train_freq-actual)>1e-12)&f.split.eq("train")).sum()))
    save(rows,"feature_provenance")
    length=np.log1p(f.Description.fillna("").str.len())
    print("max text lengths",f.Description.str.len().groupby(f.split).max().to_dict())
    print("global text scaling matches",np.isclose((length-length.min())/(length.max()-length.min()+1e-8),f.gate_q_text_len).sum())
    print("split differences after fusion", (aligned.split!=f.split).sum())
    print("structural vs fused duration differences", (abs(aligned.duration-f.duration)>1e-6).sum())


def raw_margin(test):
    # Inference only, from the same pinned artifacts as the Day 2 audit.
    import xgboost as xgb
    def original(path):
        return subprocess.check_output(["git","show",BASE+":models/moe/"+path])
    meta=pd.read_parquet(io.BytesIO(original("meta_features.parquet"))).set_index("ID")
    config=json.loads(original("feature_manifest.json"))
    X=meta.loc[test.ID,config["meta_feature_names"]].to_numpy()
    model=xgb.Booster()
    model.load_model(bytearray(original("meta_aft.json")))
    weights=model.get_score(importance_type="weight")
    save([dict(feature=col,splits=int(weights.get("f"+str(i),0)))
          for i,col in enumerate(config["meta_feature_names"])],"archived_aft_features")
    margin=model.predict(xgb.DMatrix(X),output_margin=True).astype(float)
    scaled=np.clip(np.exp(np.clip(margin,0,np.log(5000)))*config["aft_scale"],1,1440)
    np.testing.assert_allclose(scaled,test.pred_aft_time,rtol=1e-6,atol=1e-4)
    print("raw log margins",np.percentile(margin,[0,25,50,75,100]),"outside raw bounds",sum(margin<0),sum(margin>np.log(5000)))
    return margin


def probability(log_m, sigma, t, h):
    # log S(t+h) - log S(t), without exponentiating raw AFT margins
    now = 0 if t==0 else np.logaddexp(0,(np.log(t)-log_m)/sigma)
    return np.exp(now-np.logaddexp(0,(np.log(t+h)-log_m)/sigma))


def reliability(y,p):
    idx=np.minimum((10*p).astype(int),9)
    return [(k,int(mask.sum()),p[mask].mean(),y[mask].mean())
            for k in np.unique(idx) if (mask:=idx==k).any()]


def calibration(f,test):
    train=f[f.split=="train"]
    recent=train[train.Start_Time>=train.Start_Time.max()-np.timedelta64(365,"D")]
    assert train.Start_Time.max()+np.timedelta64(1,"D")<test.Start_Time.min()
    assert (test.loc[test.event_observed.eq(0),"time_lower"]>=1440).all()
    assert (train.loc[train.censor_flag.eq(1),"duration"]>=1440).all()
    assert test.ID.is_unique and set(test.ID)==set(f.loc[f.split=="test","ID"])
    aft=test.pred_aft_time.to_numpy()
    q50=test.pred_q50.to_numpy()
    margin=raw_margin(test)
    print("AFT vs Q50",np.median(aft),np.median(q50),sum(aft<q50),sum(aft==1),sum(aft==1440),
          pd.Series(aft).corr(pd.Series(q50),method="spearman"))
    rows=[]
    for tag,idx in [("all",np.ones(len(test),bool)),("lower_clip",aft==1),
                    ("interior",(aft>1)&(aft<1440)),("upper_clip",aft==1440)]:
        y=(test.duration_time.to_numpy()[idx]>10).astype(float)
        p=probability(np.log(aft[idx]),.82,0,10)
        rows.append(dict(group=tag,n=idx.sum(),observed_10=y.mean(),predicted_10=p.mean(),
                         brier_10=np.mean((p-y)**2),share_squared_error=np.sum((p-y)**2),
                         median_q50=np.median(q50[idx]),median_aft=np.median(aft[idx]),
                         median_label=np.median(test.duration_time.to_numpy()[idx])))
    for r in rows[1:]:
        r["share_squared_error"]/=rows[0]["share_squared_error"]
    rows[0]["share_squared_error"]=1.
    save(rows,"clipping")
    metrics,bins=[],[]
    for t in (0,5,15,30,60,75,90,120,180):
        for h in (5,10,15,30,60,120,240):
            known=test.event_observed.eq(1)|(test.time_lower>t+h)
            mask=(test.duration_time.gt(t)&known).to_numpy()
            y=(test.duration_time.to_numpy()[mask]>t+h).astype(float)
            probs={"status":np.ones(len(y))}
            for name,g in [("train",train),("recent_train",recent)]:
                # No early censoring. Empirical survivor ratios equal Kaplan-Meier here.
                probs[name]=np.full(len(y),(g.duration>t+h).sum()/(g.duration>t).sum())
            for name,mu,scale in [("v2",np.log(aft),.82),("scaled72",np.log(aft),.72),
                    ("raw72",margin,.72),("scaled68",np.log(aft),.68),("q50_68",np.log(q50),.68)]:
                probs[name]=probability(mu[mask],scale,t,h)
            for method,p in probs.items():
                assert np.all((p>=0)&(p<=1))
                info=dict(elapsed_min=t,horizon_min=h,method=method)
                b=reliability(y,p)
                for k,n,pred,obs in b:
                    bins.append(dict(**info,bin_left=k/10,n=n,pred=pred,observed=obs))
                metrics.append(dict(**info,n=len(y),n_positive=int(y.sum()),known_censored=int((test.event_observed[mask]==0).sum()),
                    train_at_risk=(train.duration>t).sum(),recent_at_risk=(recent.duration>t).sum(),
                    predicted=p.mean(),observed=y.mean(),bias=p.mean()-y.mean(),brier=np.mean((y-p)**2),
                    ece=sum(n*abs(pred-obs) for k,n,pred,obs in b)/len(y)))
    save(metrics,"persistence")
    save(bins,"reliability_bins")
    old=pd.read_csv(STUDY/"analysis/conditional_diagnostics.csv")
    both=pd.DataFrame(metrics).query('method=="v2"').merge(old[old.scale.eq(.82)],on=["elapsed_min","horizon_min"])
    assert len(both)==20
    for col in ("n","observed","predicted","brier"):
        np.testing.assert_allclose(both[col+"_x"],both[col+"_y"],atol=1e-12,rtol=0)


if __name__ == "__main__":
    s=pd.read_parquet(DATA/"structural_feature_table.parquet")
    f=pd.read_parquet(DATA/"fused_multimodal_table.parquet")
    test=pd.read_parquet(PARQUET)
    OUT.mkdir(parents=True,exist_ok=True)
    inventory(f,test)
    duration_audit(s,f,test)
    calibration(f,test)
