"""Read-only inference from the archived heads, without importing training code."""
import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "c349906648c04d6606fd0ffbe10cc3ad2f4e9807"
PARQUET = Path("reports/reliability/calibrated_test_predictions.parquet")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    import xgboost as xgb
    import catboost as cb

    hashes = {}

    def archived(path):
        data = subprocess.check_output(["git", "show", BASE + ":" + path])
        hashes[path] = hashlib.sha256(data).hexdigest()
        return data

    frame = pd.read_parquet(PARQUET).set_index("ID", verify_integrity=True)
    split = "reports/phase1/moe_split_predictions.csv"
    fields = ["pred_aft_time", "pred_q10", "pred_q50", "pred_q90"]

    def compare(other):
        delta = (frame[fields] - other.set_index("ID", verify_integrity=True).loc[frame.index, fields]).abs()
        assert np.isfinite(delta.to_numpy()).all()
        return {"max_abs_min": delta.max().to_dict(), "over_one_min": (delta > 1).sum().to_dict()}

    report = dict(base=BASE, archived_sha256=hashes, test_count=len(frame),
                  prediction_sha256=digest(PARQUET), xgboost=xgb.__version__, catboost=cb.__version__,
                  committed=compare(pd.read_csv(io.BytesIO(archived(split)))),
                  local=compare(pd.read_csv(split)),
                  unified=compare(pd.read_parquet("reports/reliability/unified_split_predictions.parquet")))
    config = json.loads(archived("models/moe/feature_manifest.json"))
    features = pd.read_parquet(io.BytesIO(archived("models/moe/meta_features.parquet")))
    X = features.set_index("ID").loc[frame.index, config["meta_feature_names"]]
    raw = archived("models/moe/meta_aft.json")
    report["objective"] = json.loads(raw)["learner"]["objective"]
    model = xgb.Booster()
    model.load_model(bytearray(raw))
    matrix = xgb.DMatrix(X.to_numpy())
    pred = model.predict(matrix)
    report["exp_margin_relative_error"] = float(np.max(np.abs(
        np.exp(model.predict(matrix, output_margin=True)) / pred - 1)))
    mult = report["time_multiplier"] = config["aft_scale"]
    w = report["aft_weight"] = config["blend_weight_aft"]
    aft = np.clip(np.clip(pred, 1, 5000) * mult, 1, 1440)
    with tempfile.TemporaryDirectory() as folder:
        def head(name):
            path = Path(folder) / name
            path.write_bytes(archived("models/moe/" + name))
            return cb.CatBoostRegressor().load_model(str(path)).predict(X.to_numpy())

        point = np.clip(w * aft + (1-w) * head("meta_catboost_mae.cbm"), 1, 1440)
        lo = np.minimum(point, np.clip(head("meta_q10.cbm"), 1, 1440))
        hi = np.maximum(point, np.clip(head("meta_q90.cbm"), 1, 1440))
    report["replayed"] = compare(pd.DataFrame(dict(ID=frame.index, pred_aft_time=aft,
        pred_q10=lo, pred_q50=point, pred_q90=hi)))
    q = report["cqr_min"] = json.loads(Path("reports/reliability/conformal_config.json").read_text())["q_hat_minutes"]
    a, b = frame.pred_q10 - q, frame.pred_q90 + q
    low = np.maximum(1, np.minimum(a, b))
    report["cqr_max_abs_min"] = float(max(abs(frame.cal_q10 - low).max(),
        abs(frame.cal_q90 - np.maximum(low, np.maximum(a, b))).max()))
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
