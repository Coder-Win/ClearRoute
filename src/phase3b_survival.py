"""Training-only product limits and conditional clearance distributions (minutes)."""
from dataclasses import dataclass
from math import fsum, inf, isfinite
from typing import Iterable, Protocol

import numpy as np
import pandas as pd

from day2_queue import at_entry, conditional_draws, projected_costs
from routing_v2 import Forecast, conditional_survival

FIELDS = ["ID", "split", "Start_Time", "duration", "censor_flag"]


def training_rows(frame, cutoff):
    """Construct an as-of view. Never expose eventual flags/durations in the result."""
    train = frame.loc[frame.split.eq("train") & frame.Start_Time.lt(cutoff), FIELDS].copy()
    if (train.empty or train.isna().any().any() or not train.ID.is_unique
            or not train.censor_flag.isin([0, 1]).all()
            or not (np.isfinite(train.duration) & train.duration.gt(0)).all()):
        raise ValueError("Invalid training records")
    available = (cutoff - train.Start_Time).dt.total_seconds() / 60
    admin = train.duration.ge(available)
    return train[["ID", "Start_Time"]].assign(
        follow_min=np.minimum(train.duration, available),
        event=~admin & train.censor_flag.eq(0), administrative=admin,
        recent=train.Start_Time.ge(train.Start_Time.max() - np.timedelta64(365, "D"))
    ).reset_index(drop=True)


def load_training(path, cutoff):
    rows = pd.read_parquet(path, columns=FIELDS, filters=[("split", "=", "train")])
    return training_rows(rows, cutoff)


class Distribution(Protocol):
    def survival(self, age: float) -> float: ...
    def persistence(self, age: float, horizon: float) -> float: ...
    def clearance_atoms(self, age: float, until: float = inf) -> Iterable[tuple[float, float]]:
        """Absolute conditional clearance times and weights. May pool after until."""
        ...


@dataclass(frozen=True)
class AFT:
    forecast: Forecast
    nodes: int = 32

    def survival(self, age):
        return self.persistence(0., age)

    def persistence(self, age, horizon):
        return conditional_survival(age, horizon, self.forecast, True)

    def clearance_atoms(self, age, until=inf):
        if self.nodes < 1 or not isfinite(age) or age < 0:
            raise ValueError("Invalid quadrature")
        for d in conditional_draws(age, self.forecast, self.nodes):
            yield d, 1 / self.nodes


class KaplanMeier:
    """Right-continuous P(D > t). Tail beyond follow-up is unidentified."""
    def __init__(self, durations, events):
        x, y = np.asarray(durations, float), np.asarray(events)
        if (x.ndim != 1 or not x.size or x.shape != y.shape or not np.isfinite(x).all()
                or (x <= 0).any() or not np.isin(y, [0, 1]).all()):
            raise ValueError("Expected positive finite follow-up and binary event indicators")
        self.times, group, counts = np.unique(x, return_inverse=True, return_counts=True)
        self.risk = len(x) - np.cumsum(counts) + counts
        self.events = np.bincount(group[y.astype(bool)], minlength=len(counts))
        self.censors = counts - self.events
        # Events precede removals for censoring at tied times.
        with np.errstate(divide="ignore"):
            log_s = np.cumsum(np.log1p(-self.events / self.risk))
        self.s = np.r_[1., np.exp(log_s)]
        self.mass = self.s[:-1] * self.events / self.risk

    def table(self):
        return pd.DataFrame(dict(minute=self.times, risk=self.risk, events=self.events,
                                 censored=self.censors, survival=self.s[1:], mass=self.mass))

    def _index(self, t):
        if not isfinite(t) or t < 0:
            raise ValueError("Invalid elapsed time")
        return int(self.times.searchsorted(t, side="right"))

    def survival(self, age):
        i = self._index(age)
        if age > self.times[-1] and self.s[-1] > 0:
            raise ValueError("Beyond follow-up with unresolved tail")
        return float(self.s[i])

    def _active(self, age):
        i = self._index(age)
        if i == len(self.times) or not self.s[i]:
            raise ValueError("No risk set remaining")
        return i

    def persistence(self, age, horizon):
        if not isfinite(horizon) or horizon < 0:
            raise ValueError("Invalid horizon")
        i = self._active(age)
        return float(self.survival(age + horizon) / self.s[i])

    def clearance_atoms(self, age, until=inf):
        """Exact discrete quadrature. Infinity denotes persistent/unresolved mass."""
        i = self._active(age)
        if not until >= age:
            raise ValueError("Invalid integration limit")
        end = int(self.times.searchsorted(until, side="right"))
        denom = float(self.s[i])
        for j in range(i, end):
            if self.mass[j]:
                yield float(self.times[j]), float(self.mass[j]) / denom
        if self.s[end]:
            yield inf, float(self.s[end]) / denom

    def remaining_atoms(self, age):
        return ((d - age, weight) for d, weight in self.clearance_atoms(age))


def forecast_costs(s, view, model: Distribution):
    """Integrate the existing FIFO cost, including recovery and pending arrivals."""
    if not s.active:
        return projected_costs(s, view, (view.observed_clear,))
    costs = list(s.normal)
    for i, h in enumerate(s.horizons):
        if h is None:
            continue
        entry = s.t + h

        def wait(clear):
            q = at_entry(view, s.t, entry, clear)
            return view.rates.wait_s(q, entry, clear)

        upper = wait(inf)
        # Later restoration cannot affect service of the vehicles ahead.
        until = entry + upper / 60
        if upper == wait(s.t):
            costs[i] += upper
        else:
            costs[i] += fsum(w * (upper if d == inf else wait(d))
                             for d, w in model.clearance_atoms(s.t, until))
    return costs
