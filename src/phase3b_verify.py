"""Independent full-support summation on every fixed empirical or oracle switch."""
import argparse
from math import fsum, inf
import json
from pathlib import Path

import numpy as np
import pandas as pd

from day2_queue import Rates, Timeline, at_entry
from phase3b_run import KM, SCENARIOS, sha


def verify(out):
    for line in (out / "input_sha256.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert sha(Path(name)) == digest, name
    laws = {m: pd.read_csv(out / f"{m}.csv", float_precision="round_trip") for m in KM}
    for law in laws.values():
        # Recompute survival by direct products and take finite differences.
        s = np.cumprod(1.-law.events/law.risk)
        np.testing.assert_allclose(s, law.survival, atol=1e-12, rtol=0)
        assert s.iloc[-1] > 0 and (s.diff().dropna() <= 0).all()
        law["weight"] = -np.diff(np.r_[1., s])
    count, worst, max_end = 0, 0., 0.
    summaries = []
    for option in pd.read_csv(out / "conditions.csv").itertuples(index=False):
        history = pd.read_csv(out / f"fixed_{option.index}.csv.gz", float_precision="round_trip")
        trips = pd.read_csv(out / f"trips_{option.index}.csv.gz", float_precision="round_trip")
        cols = ["route", "travel_s", "regret_s", "observed_queue_veh", "depart_min"]
        a, b = [trips[trips.method.eq(m)][cols].reset_index(drop=True) for m in KM]
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        for (incident, seed), states in history.groupby(["incident", "seed"]):
            data = json.loads((SCENARIOS / f"{incident}.json").read_text())
            edge = next(x for x in data["initial"] if x[:2] == data["edge"])
            rates = Rates(edge[4]*option.multiplier/60, edge[3]/60, option.retained)
            clock = Timeline(rates, data["simulated_clear_min"])
            for row in states.to_dict("records"):
                age = row["age_min"]
                entry = age + row["approach_min"]
                v = clock.observe(age)
                assert abs(v.backlog-row["queue_veh"]) < 1e-7
                if row["active"]:
                    max_end = max(max_end, entry+row["status_wait_s"]/60)
                if any(row[m+"_route"] != row["status_route"] for m in (*KM, "oracle")):
                    count += 1
                    assert row["active"]
                    for m, law in laws.items():
                        later = law[law.minute > age]
                        points = [*later.minute, inf]
                        weights = [*later.weight, law.survival.iloc[-1]]
                        def wait(d):
                            return rates.wait_s(at_entry(v, age, entry, d), entry, d)
                        full = fsum(w*wait(d) for w,d in zip(weights, points, strict=True))/fsum(weights)
                        worst = max(worst, abs(full-row[m+"_wait_s"]))
                        assert (full <= row["detour_s"]) == (row[m+"_route"] == 0)
                        summaries.append(dict(incident=incident, seed=seed, vehicle=row["vehicle"],
                            multiplier=option.multiplier, retained=option.retained, method=m,
                            full_wait_s=full, optimized_wait_s=row[m+"_wait_s"],
                            wait_minus_detour_s=full-row["detour_s"]))
                if row["status_route"] == 0:
                    clock.assign(entry, row["vehicle"])
    assert count == 156 and worst < 1e-7 and max_end < 1440
    pd.DataFrame(summaries).to_csv(out / "full_sum_check.csv", index=False)
    print("Input hashes match. KM choices and realized outcomes agree exactly across the grid.")
    print("Maximum active status-state service endpoint (minutes)", max_end)
    print("Full summation on", count, "states x 2 models. Maximum wait error (seconds)", worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output)
