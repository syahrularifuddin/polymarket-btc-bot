"""Resolution model for Polymarket BTC 5-minute up/down markets.

THE RULE (from Polymarket docs, and the market description):
    A market covers a fixed 5-minute window [T0, T1].
    "Up" resolves if the Chainlink BTC/USD TWAP value at T1 is >= the value at T0.
    Both are point-in-time samples of a *smoothed* (time-weighted average) price feed.

THE MODEL.
    Let V(t) be the feed value, W its averaging window, and A = V(T0) ("price to beat").
    We want P(V(T1) >= A | information at time t), with r = T1 - t seconds remaining.

    Because V is an average over the trailing W seconds:

        V(T1) - V(t) = (1/W) * [ INT_t^{T1} S  -  INT_{t-W}^{T1-W} S ]

    The second integral covers the past and is therefore KNOWN at time t. That is
    the whole edge: part of the final average has already been printed. Writing
    the exit interval's average price as V(t - W + r):

        E[V(T1)] = V(t) + (r/W) * (V(t) - V(t - W + r))          <- deterministic drift

    The unknown part is the price path over the next r seconds. For a driftless
    random walk with per-second volatility sigma_s, the integral over r seconds
    has variance sigma_s^2 * r^3 / 3, so

        Var[V(T1)] = sigma_s^2 * r^3 / (3 W^2)

    Relating sigma_s to the *observed* per-second volatility of the feed,
    sigma_dV^2 = 2 sigma_s^2 / W  (variance of a moving average's increments):

        Var[V(T1)] = sigma_dV^2 * r^3 / (6 W)                    <- closing variance

    Hence P(Up) = Phi( (E[V(T1)] - A) / sd ).

    Sanity checks built in:
      * r = 0        -> sd = 0, drift = 0, we simply compare V(t) to A. Correct:
                        at the deadline the outcome is decided.
      * r -> W       -> sd grows to sigma_dV * W / sqrt(6), i.e. the model is
                        appropriately uncertain early in the final minute.
      * Trend term scales with r/W, so it matters most right before the close.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    """Standard normal CDF (Abramowitz-Stegun 7.1.26 style erfc via math.erf)."""
    return 0.5 * (1.0 + math.erf(x / SQRT_2))


class Series:
    """Second-resolution time series of the resolution feed, with O(log n) lookup."""

    def __init__(self, maxlen: int = 600) -> None:
        self._ts: list[int] = []
        self._v: list[float] = []
        self.maxlen = maxlen

    def add(self, ts_ms: int, value: float) -> None:
        """Add a sample. `ts_ms` is epoch milliseconds (as published by the feed)."""
        if not math.isfinite(value) or value <= 0:
            return
        if ts_ms < 100_000_000_000:  # not a millisecond epoch: reject loudly
            raise ValueError(f"timestamp must be epoch milliseconds, got {ts_ms}")
        sec = ts_ms // 1000
        if self._ts and sec <= self._ts[-1]:
            # Keep the last write for a given second; feeds can repeat a timestamp.
            if sec == self._ts[-1]:
                self._v[-1] = value
            return
        self._ts.append(sec)
        self._v.append(value)
        if len(self._ts) > self.maxlen:
            drop = len(self._ts) - self.maxlen
            del self._ts[:drop]
            del self._v[:drop]

    def add_many(self, rows: list[tuple[int, float]]) -> None:
        for ts, v in rows:
            self.add(ts, v)

    def __len__(self) -> int:
        return len(self._ts)

    @property
    def latest(self) -> tuple[int, float] | None:
        if not self._ts:
            return None
        return self._ts[-1], self._v[-1]

    def at(self, sec: int, tolerance: int = 3) -> float | None:
        """Value at `sec`, or the nearest sample within `tolerance` seconds."""
        if not self._ts:
            return None
        i = bisect.bisect_left(self._ts, sec)
        for j in (i, i - 1):
            if 0 <= j < len(self._ts) and abs(self._ts[j] - sec) <= tolerance:
                return self._v[j]
        return None

    def mean_over(self, start_sec: int, end_sec: int) -> tuple[float, float] | None:
        """Trapezoidal mean of the series over [start_sec, end_sec] and its coverage.

        Returns (mean, covered_seconds). Coverage tells the caller how much of the
        requested interval was actually observed.
        """
        if end_sec <= start_sec or len(self._ts) < 2:
            return None
        i0 = bisect.bisect_left(self._ts, start_sec)
        i1 = bisect.bisect_right(self._ts, end_sec)
        if i1 - i0 < 2:
            return None
        ts = self._ts[i0:i1]
        vs = self._v[i0:i1]
        area = 0.0
        for k in range(1, len(ts)):
            area += 0.5 * (vs[k] + vs[k - 1]) * (ts[k] - ts[k - 1])
        span = ts[-1] - ts[0]
        if span <= 0:
            return None
        return area / span, float(span)

    def vol_per_sec(self, lookback: int = 120) -> float | None:
        """Per-second volatility of the feed, in USD per sqrt(second).

        This is a *standard deviation*, not a median absolute deviation. The
        feed updates in discrete jumps (it holds, then moves), so the median
        second-change is near zero and underestimates the diffusion by ~5-7x.
        That single mistake makes the model far too confident and is exactly
        what `calibrate` catches. Estimates are winsorised at the 99th
        percentile so one news spike does not dominate.
        """
        n = min(lookback, len(self._ts) - 1)
        if n < 5:
            return None
        diffs = []
        for i in range(len(self._ts) - n, len(self._ts)):
            dt = self._ts[i] - self._ts[i - 1]
            if dt <= 0:
                continue
            diffs.append(abs(self._v[i] - self._v[i - 1]) / math.sqrt(dt))
        if len(diffs) < 5:
            return None
        ordered = sorted(diffs)
        cap = ordered[int(0.99 * (len(ordered) - 1))]
        clipped = [min(d, cap) for d in diffs]
        mean = sum(clipped) / len(clipped)
        # Mean absolute deviation with the Gaussian relation sigma = E|X| * sqrt(pi/2)
        # is more robust than the sample variance and unbiased for a normal.
        return mean * math.sqrt(math.pi / 2.0)


@dataclass
class Forecast:
    fair_prob_up: float
    prob_sd: float           # uncertainty of the probability estimate itself
    seconds_left: float
    price_to_beat: float
    expected_final: float
    threshold_sd: float      # sd of the final feed value around its expectation
    feed_value: float
    drift: float

    def fair_prob(self, up: bool) -> float:
        return self.fair_prob_up if up else 1.0 - self.fair_prob_up


def forecast(
    series: Series,
    price_to_beat: float,
    window_end: float,
    now: float,
    twap_window: float = 60.0,
    vol_lookback: int = 120,
    vol_floor: float = 0.3,
    prob_floor: float = 0.005,
    prob_cap: float = 0.995,
    mode: str = "point",
    window_start: float | None = None,
) -> Forecast | None:
    """Probability that the window resolves Up.

    mode="point"   : compare the TWAP feed value AT the deadline with the value
                     at the open (the reading in Polymarket's resolution docs).
    mode="average"  : compare the average price OVER the window with the value at
                     the open (the reading in the market description text).

    They differ mainly in how early the outcome locks in, so calibration on
    recorded outcomes decides which one the venue actually uses.
    """
    if mode == "average":
        return _forecast_average(
            series, price_to_beat, window_end, now, twap_window,
            vol_lookback, vol_floor, prob_floor, prob_cap, window_start,
        )
    latest = series.latest
    if latest is None:
        return None
    t_now, v_now = latest
    seconds_left = window_end - now
    if seconds_left < 0:
        seconds_left = 0.0

    sigma_dv = series.vol_per_sec(vol_lookback)
    if sigma_dv is None:
        return None
    sigma_dv = max(sigma_dv, vol_floor)

    w = max(twap_window, 1.0)
    r = min(seconds_left, w)

    # Deterministic part: the slice of the average that rolls off during [t, T1].
    v_exit = series.at(int(round(t_now - w + r)), tolerance=3)
    if v_exit is None:
        v_exit = v_now
    drift = (r / w) * (v_now - v_exit)

    expected = v_now + drift
    var = sigma_dv * sigma_dv * (r ** 3) / (6.0 * w)
    sd = math.sqrt(max(var, 0.0))

    if sd <= 1e-9:
        p_up = 1.0 if expected >= price_to_beat else 0.0
        prob_sd = 0.0
    else:
        z = (expected - price_to_beat) / sd
        p_up = norm_cdf(z)
        # Uncertainty of the probability itself, used to refuse marginal trades.
        # dPhi/dz = phi(z); a 1-sigma move in the estimate moves p by phi(z).
        prob_sd = math.exp(-0.5 * z * z) / SQRT_2PI

    p_up = min(max(p_up, prob_floor), prob_cap)
    return Forecast(
        fair_prob_up=p_up,
        prob_sd=prob_sd,
        seconds_left=seconds_left,
        price_to_beat=price_to_beat,
        expected_final=expected,
        threshold_sd=sd,
        feed_value=v_now,
        drift=drift,
    )


def _forecast_average(
    series: Series,
    price_to_beat: float,
    window_end: float,
    now: float,
    twap_window: float,
    vol_lookback: int,
    vol_floor: float,
    prob_floor: float,
    prob_cap: float,
    window_start: float | None,
) -> Forecast | None:
    """Outcome = mean price over the whole window vs the price at the open."""
    latest = series.latest
    if latest is None or window_start is None:
        return None
    v_now = latest[1]
    duration = window_end - window_start
    if duration <= 0:
        return None
    seconds_left = max(0.0, window_end - now)
    elapsed = max(0.0, min(duration, now - window_start))

    sigma_dv = series.vol_per_sec(vol_lookback)
    if sigma_dv is None:
        return None
    sigma_dv = max(sigma_dv, vol_floor)
    # Invert the moving-average relation: var(dV) = 2 sigma_s^2 / W.
    sigma_s = sigma_dv * math.sqrt(max(twap_window, 1.0) / 2.0)

    known_area = 0.0
    if elapsed > 1.0:
        got = series.mean_over(int(round(window_start)), int(round(now)))
        if got is not None:
            known_area = got[0] * elapsed

    total_area = known_area + v_now * seconds_left
    expected = total_area / duration
    var = (sigma_s * sigma_s) * (seconds_left ** 3) / (3.0 * duration * duration)
    sd = math.sqrt(max(var, 0.0))

    if sd <= 1e-9:
        p_up = 1.0 if expected >= price_to_beat else 0.0
        prob_sd = 0.0
    else:
        z = (expected - price_to_beat) / sd
        p_up = norm_cdf(z)
        prob_sd = math.exp(-0.5 * z * z) / SQRT_2PI

    return Forecast(
        fair_prob_up=min(max(p_up, prob_floor), prob_cap),
        prob_sd=prob_sd,
        seconds_left=seconds_left,
        price_to_beat=price_to_beat,
        expected_final=expected,
        threshold_sd=sd,
        feed_value=v_now,
        drift=expected - v_now,
    )


# ---------------------------------------------------------------------------
# Economics
# ---------------------------------------------------------------------------

def taker_fee(price: float, rate: float = 0.05) -> float:
    """Fee in USDC per share for taking at `price`.

    Polymarket's published BTC 5m/15m up-down schedule is 0.05 and is symmetric
    around 50%, which the fee tables confirm is 0.05 * p * (1 - p) per share:
    at p=0.50, 100 shares cost 0.05*0.25*100 = $1.25. Makers pay 0.
    """
    return rate * price * (1.0 - price)


def edge_per_share(prob: float, price: float, fee_rate: float = 0.05) -> float:
    """Expected USDC profit per share for buying one side at `price`."""
    return prob - price - taker_fee(price, fee_rate)


def kelly_fraction(prob: float, price: float) -> float:
    """Kelly stake fraction of bankroll for a binary contract at `price`.

    Win  -> +(1-price)/price per dollar staked.  Lose -> -1.
    f* = p - (1-p) * price / (1-price)
    """
    if not (0.0 < price < 1.0):
        return 0.0
    return prob - (1.0 - prob) * price / (1.0 - price)
