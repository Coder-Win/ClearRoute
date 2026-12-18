"""Single FIFO bottleneck. Time in minutes, backlog in vehicles, rates in veh/min."""
from bisect import insort
from dataclasses import dataclass
from math import inf, isfinite


@dataclass(frozen=True)
class Rates:
    background: float
    normal: float
    retained: float
    ramp_min: float = 0.

    def __post_init__(self):
        if not (0 <= self.background < self.normal and 0 < self.retained <= 1
                and self.ramp_min >= 0 and isfinite(self.normal) and isfinite(self.ramp_min)):
            raise ValueError("Require eventual recovery and valid capacity")

    def phases(self, start, end, clear):
        """Piecewise constant discharge capacity. Infinite clearance means still active."""
        if end < start:
            raise ValueError("Time reversal")
        if start < clear:
            yield min(end, clear)-start, self.normal*self.retained
            start = min(end, clear)
        if start < end and start < clear+self.ramp_min:
            stop = min(end, clear+self.ramp_min)
            yield stop-start, self.normal*(1+self.retained)/2
            start = stop
        if start < end:
            yield end-start, self.normal

    def advance(self, q, start, end, clear):
        for dt, rate in self.phases(start, end, clear):
            q = max(0., q + (self.background-rate)*dt)
        return q

    def wait_s(self, q, entry, clear):
        # Only service of vehicles ahead matters for FIFO waiting.
        wait = 0.
        for dt, rate in self.phases(entry, inf, clear):
            if q <= dt*rate:
                return 60*(wait+q/rate)
            q -= dt*rate
            wait += dt
        raise ArithmeticError("Unserved backlog")


@dataclass(frozen=True)
class View:
    rates: Rates
    backlog: float
    pending: tuple  # entry times of earlier assignments, sorted
    observed_clear: float | None


def at_entry(view, t, entry, clear):
    q = view.backlog
    for when in view.pending:
        if when > entry:
            break
        q = view.rates.advance(q, t, when, clear) + 1.
        t = when
    return view.rates.advance(q, t, entry, clear)


def conditional_draws(t, forecast, n):
    """Equal-mass midpoints of T | T > t. No truncation at the study window."""
    m, sigma = forecast.median_min, forecast.scale
    factor = (t/m)**(1/sigma)
    return tuple(m*((factor+u)/(1-u))**sigma for u in ((j+.5)/n for j in range(n)))


def projected_costs(s, view, clearances):
    costs = []
    for base, h in zip(s.normal, s.horizons):
        if h is None:
            costs.append(base)
            continue
        entry = s.t+h
        waits = (view.rates.wait_s(at_entry(view, s.t, entry, c), entry, c) for c in clearances)
        costs.append(base+sum(waits)/len(clearances))
    return costs


def queue_costs(method, s, view, pred, nodes):
    if not s.active:
        clearances = (view.observed_clear,)
    elif method == "status":
        clearances = (inf,)
    elif method == "point":
        clearances = (max(s.t, pred.aft.median_min),)
    elif method == "v2":
        clearances = conditional_draws(s.t, pred.aft, nodes)
    else:
        raise ValueError(method)
    return projected_costs(s, view, clearances)


class Timeline:
    """Simulator-owned clock. Only View objects cross into routing."""
    def __init__(self, rates, clear):
        self.rates = rates
        self.clear = clear
        self.now = self.q = self.peak = self.served = 0.
        self.at_clear = self.recovery = None
        self.pending = []
        self.entries = []

    def move(self, end):
        for dt, rate in self.rates.phases(self.now, end, self.clear):
            net = rate-self.rates.background
            if self.now >= self.clear and self.recovery is None:
                if not self.q:
                    self.recovery = self.now-self.clear
                elif net > 0 and self.q <= net*dt:
                    self.recovery = self.now-self.clear+self.q/net
            out = min(self.q+self.rates.background*dt, rate*dt)
            self.served += out
            self.q = max(0., self.q-net*dt)
            self.peak = max(self.peak, self.q)
            self.now += dt
            if abs(self.now-self.clear) < 1e-10 and self.at_clear is None:
                self.now = self.clear
                self.at_clear = self.q
        self.now = end

    def observe(self, t):
        while self.pending and self.pending[0] <= t:
            self.move(self.pending.pop(0))
            self.q += 1
            self.peak = max(self.peak, self.q)
        self.move(t)
        return View(self.rates, self.q, tuple(self.pending), self.clear if t >= self.clear else None)

    def assign(self, t, vehicle):
        insort(self.pending, t)
        self.entries.append((t, vehicle))

    def finish(self):
        self.observe(max(self.now, self.clear+self.rates.ramp_min, max(self.pending, default=0)))
        self.move(self.now + self.q/(self.rates.normal-self.rates.background)+1e-8)
        arrivals = self.rates.background*self.now+len(self.entries)
        if abs(arrivals-self.served-self.q) > 1e-6 or self.q > 1e-6:
            raise ArithmeticError("Queue accounting failure")
        return dict(queue_peak_veh=self.peak, queue_clear_veh=self.at_clear or 0.,
                    recovery_min=self.recovery or 0., queue_in_veh=arrivals,
                    queue_out_veh=self.served, final_queue_veh=self.q, end_min=self.now)


def hindsight(s, view, clear, entries, vehicle):
    """Freeze other assignments. Include later departures that reach the edge first."""
    result = []
    for base, h in zip(s.normal, s.horizons):
        if h is None:
            result.append(base)
            continue
        entry = s.t+h
        passing = [when for when, j in entries if j > vehicle and when < entry]
        actual = View(view.rates, view.backlog, tuple(sorted((*view.pending, *passing))), None)
        q = at_entry(actual, s.t, entry, clear)
        result.append(base + view.rates.wait_s(q, entry, clear))
    return result
