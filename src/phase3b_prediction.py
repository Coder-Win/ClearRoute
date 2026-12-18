"""Outcome-availability audit and validation of frozen persistence probabilities."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from phase3b_run import CUTOFF, DIAG, FUSED, KM, TEST
from phase3b_survival import KaplanMeier, training_rows

AGES = (0, 5, 15, 30, 60, 75, 90, 120, 180)
HORIZONS = (5, 10, 15, 30, 60, 120, 240)
FORECASTS = ("status", "point", "v2", *KM)


def audit(out):
    # This retrospective audit has access to outcomes. Fitting ran separately.
    full = pd.read_parquet(FUSED, columns=["ID", "Start_Time", "End_Time", "split",
                                           "duration", "censor_flag"])
    assert full.ID.is_unique and full.loc[full.split.eq("val"), "Start_Time"].min() == CUTOFF
    history = pd.read_csv(out / "training_followup.csv.gz", parse_dates=["Start_Time"],
                          float_precision="round_trip")
    original = training_rows(full, CUTOFF)
    pd.testing.assert_frame_equal(original, history, check_exact=True)
    # Destroy every held-out label and replace all still-ongoing train outcomes.
    changed = full.copy()
    future = changed.split.ne("train") | changed.End_Time.ge(CUTOFF)
    changed.loc[future, "End_Time"] = pd.NaT
    changed.loc[future, ["duration", "censor_flag"]] = [1440., 1]
    changed.loc[changed.split.ne("train"), ["duration", "censor_flag"]] = np.nan
    pd.testing.assert_frame_equal(training_rows(changed, CUTOFF), history, check_exact=True)
    print("Perturbation passed: all nontraining labels removed and ongoing outcomes masked.")
    records = []
    for name, nxt in [("train", "val"), ("val", "cal"), ("cal", "test"), ("test", None)]:
        group = full[full.split.eq(name)]
        rec = dict(split=name, n=len(group), first_start=group.Start_Time.min(),
                   last_start=group.Start_Time.max(), original_censors=group.censor_flag.sum())
        if nxt:
            cutoff = full.loc[full.split.eq(nxt), "Start_Time"].min()
            assert group.Start_Time.max() < cutoff
            rec.update(cutoff=cutoff, raw_unavailable=group.End_Time.ge(cutoff).sum(),
                       capped_unavailable=group.duration.ge(
                           (cutoff-group.Start_Time).dt.total_seconds()/60).sum())
        records.append(rec)
    pd.DataFrame(records).to_csv(out / "splits.csv", index=False)
    ongoing = full[full.split.eq("train") & full.End_Time.ge(CUTOFF)]
    ledger = history.merge(ongoing[["ID", "censor_flag"]], on="ID", validate="one_to_one")
    assert len(ledger) == 25 and ledger.administrative.sum() == 7 and not ledger.event.any()
    ledger.to_csv(out / "cutoff_audit.csv", index=False)
    models = {}
    for m, rows in zip(KM, [history, history[history.recent]], strict=True):
        model = KaplanMeier(rows.follow_min, rows.event)
        saved = pd.read_csv(out / f"{m}.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(model.table(), saved, check_exact=True)
        models[m] = model
    return models, full.loc[full.split.eq("test"), "ID"]


def evaluate(p, y, bins, **key):
    p, y = np.asarray(p, float), np.asarray(y, float)
    assert len(y) and p.shape == y.shape and ((p >= 0) & (p <= 1)).all()
    groups = np.minimum((10*p).astype(int), 9)
    ece = 0.
    for i in np.unique(groups):
        mask = groups == i
        pred, obs = p[mask].mean(), y[mask].mean()
        ece += mask.mean()*abs(pred-obs)
        bins.append(dict(**key, bin_left=i/10, n=mask.sum(), predicted=pred, observed=obs))
    return dict(**key, n=len(y), positives=int(y.sum()), predicted=p.mean(), observed=y.mean(),
                bias=p.mean()-y.mean(), brier=np.mean((y-p)**2), ece=ece)


def known_labels(test, t, h):
    exact = test.event_observed.eq(1)
    follow = test.duration_time.where(exact, test.time_lower)
    if follow.isna().any() or (~exact & follow.le(t+h)).any():
        raise ValueError("Incomplete follow-up on scoring grid. Censor-adjusted scoring required.")
    active = follow.gt(t)
    return active, follow[active].gt(t+h).to_numpy(), int((~exact & active).sum())


def prediction(out):
    models, ids = audit(out)
    test = pd.read_parquet(TEST, columns=["ID", "duration_time", "event_observed",
                                          "time_lower", "pred_aft_time"])
    assert test.ID.is_unique and set(test.ID) == set(ids) and len(test) == 7577
    assert test.event_observed.isin([0, 1]).all() and test.pred_aft_time.gt(0).all()
    cells, bins = [], []
    for t in AGES:
        for h in HORIZONS:
            mask, y, censored = known_labels(test, t, h)
            m = test.pred_aft_time[mask].to_numpy()
            p = dict(status=np.ones(len(y)), point=(m > t+h),
                     v2=(1+(t/m)**(1/.82))/(1+((t+h)/m)**(1/.82)))
            for name, km in models.items():
                p[name] = np.full(len(y), km.persistence(t, h))
            for name, prob in p.items():
                row = evaluate(prob, y, bins, method=name, elapsed_min=t, horizon_min=h)
                row.update(known_censored=censored, unknown=0)
                for label, km in models.items():
                    row[label+"_risk"] = int(km.risk[km.times.searchsorted(t, side="right")])
                cells.append(row)
    scores = pd.DataFrame(cells)
    old = pd.read_csv(DIAG / "persistence.csv")
    match = scores.query('method == "v2"').merge(old.query('method == "v2"'),
                        on=["elapsed_min", "horizon_min"], validate="one_to_one")
    assert len(match) == 63
    for k in ("n", "observed", "predicted", "brier", "ece"):
        np.testing.assert_allclose(match[k+"_x"], match[k+"_y"], atol=1e-12, rtol=0)
    scores.to_csv(out / "persistence.csv", index=False)
    pd.DataFrame(bins).to_csv(out / "reliability_bins.csv", index=False)
    means = scores.groupby("method", sort=False)[["brier", "ece", "bias"]].mean()
    for metric in ("brier", "ece"):
        wide = scores.pivot(index=["elapsed_min", "horizon_min"], columns="method", values=metric)
        for ref in ("v2", "status"):
            means[metric+"_wins_vs_"+ref] = wide.lt(wide[ref]-1e-12, axis=0).sum()
    means.to_csv(out / "prediction_means.csv")
    print(means.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    prediction(parser.parse_args().output)
