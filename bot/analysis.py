"""Backtesting and calibration over recorded tick data.

The recorder writes one JSON object per second per window to data/ticks.jsonl:
feed value, price to beat, fair probability, both books, plus a `result` record
per window. That is enough to replay any parameter set offline.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace

from .broker import PaperBroker, Portfolio
from .config import Config
from .feeds import Book
from .model import Series, forecast, norm_cdf
from .strategy import decide


@dataclass
class WindowData:
    window: int
    ticks: list[dict] = field(default_factory=list)
    winner: str | None = None
    feed_open: float | None = None
    feed_close: float | None = None


def load_ticks(path: str) -> list[WindowData]:
    """Parse a ticks.jsonl file into windows in chronological order."""
    windows: dict[int, WindowData] = {}
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("kind") == "result":
                w = windows.setdefault(rec["window"], WindowData(rec["window"]))
                w.winner = rec.get("winner")
                w.feed_open = rec.get("feed_open")
                w.feed_close = rec.get("feed_close")
                continue
            win = rec.get("window")
            if win is None:
                continue
            w = windows.setdefault(win, WindowData(win))
            w.ticks.append(rec)
    out = [w for w in windows.values() if w.ticks]
    for w in out:
        w.ticks.sort(key=lambda t: t["ts"])
    out.sort(key=lambda w: w.window)
    return out


def _book_from_tick(token: str, ask, depth, bid) -> Book:
    asks = [(ask, depth)] if ask else []
    bids = [(bid, 1e9)] if bid else []
    return Book(token_id=token, asks=asks, bids=bids)


@dataclass
class ReplayResult:
    trades: list[dict] = field(default_factory=list)
    windows: int = 0
    settled: list[dict] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    bankroll: float = 0.0

    @property
    def final_equity(self) -> float:
        return self.equity_curve[-1] if self.equity_curve else self.bankroll

    def summary(self) -> dict:
        n = len(self.trades)
        wins = sum(1 for t in self.settled if t["payout"] > 0)
        pnl = sum(t["pnl"] for t in self.settled)
        rets = self._window_returns()
        mean = sum(rets) / len(rets) if rets else 0.0
        sd = (sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)) ** 0.5 if len(rets) > 1 else 0.0
        return {
            "windows": self.windows,
            "trades": n,
            "win_rate": wins / len(self.settled) if self.settled else 0.0,
            "pnl": pnl,
            "return_pct": 100.0 * pnl / self.bankroll if self.bankroll else 0.0,
            "avg_pnl_per_trade": pnl / len(self.settled) if self.settled else 0.0,
            "sharpe_annualised": (mean / sd) * math.sqrt(288 * 365) if sd > 0 else 0.0,
            "max_drawdown_pct": 100.0 * self._max_dd(),
            "final_equity": self.final_equity,
        }

    def _window_returns(self) -> list[float]:
        return [t["pnl"] / self.bankroll for t in self.settled] if self.bankroll else []

    def _max_dd(self) -> float:
        peak = -1e18
        worst = 0.0
        for eq in self.equity_curve:
            peak = max(peak, eq)
            if peak > 0:
                worst = max(worst, (peak - eq) / peak)
        return worst


def replay(windows: list[WindowData], cfg: Config, **overrides) -> ReplayResult:
    """Run the strategy over recorded windows. `overrides` patch config fields,
    e.g. replay(ws, cfg, model__twap_window=45)."""
    cfg = _patch(cfg, overrides)
    res = ReplayResult(bankroll=cfg.risk.bankroll)
    pf = Portfolio(start_cash=cfg.risk.bankroll)
    broker = PaperBroker(pf, fee_rate=cfg.fees.taker_rate)
    series = Series(maxlen=1200)
    up_token, down_token = "UP", "DOWN"

    for w in windows:
        if w.winner is None:
            continue
        res.windows += 1
        traded = 0
        ptb = w.feed_open
        for tick in w.ticks:
            if tick.get("feed") is None:
                continue
            series.add(int(tick["ts"] * 1000), float(tick["feed"]))
            if ptb is None:
                ptb = tick.get("price_to_beat")
            if ptb is None:
                continue
            now = float(tick["ts"])
            fc = forecast(
                series, float(ptb), w.window + 300, now,
                twap_window=cfg.model.twap_window,
                vol_lookback=cfg.model.vol_lookback,
                vol_floor=cfg.model.vol_floor,
                prob_floor=cfg.model.prob_floor,
                prob_cap=cfg.model.prob_cap,
                mode=cfg.model.resolution_mode,
                window_start=w.window,
            )
            if fc is None:
                continue
            book_up = _book_from_tick(up_token, tick.get("up_ask"), tick.get("up_ask_depth") or 0,
                                      tick.get("up_bid"))
            book_down = _book_from_tick(down_token, tick.get("down_ask"),
                                        tick.get("down_ask_depth") or 0, tick.get("down_bid"))
            d = decide(
                fc, book_up, book_down, cfg.strategy, cfg.risk,
                bankroll=pf.cash, fee_rate=cfg.fees.taker_rate,
                open_notional=pf.open_notional, trades_this_window=traded,
            )
            if d.action != "buy" or d.opp is None:
                continue
            book = book_up if d.opp.side == "Up" else book_down
            book.token_id = d.opp.token
            fill = broker.buy(book, d.opp.side, d.shares, w.window, d.opp.fair_prob, d.opp.edge)
            if fill:
                traded += 1
                res.trades.append({
                    "window": w.window, "side": d.opp.side, "price": fill.price,
                    "shares": fill.shares, "stake": fill.stake, "fee": fill.fee,
                    "fair_prob": d.opp.fair_prob, "edge": d.opp.edge,
                    "seconds_left": round(fc.seconds_left, 1),
                })
        settled = pf.settle(w.window, w.winner, "replay")
        res.settled.extend(settled)
        res.equity_curve.append(round(pf.equity, 4))
    return res


def calibrate(windows: list[WindowData], windows_to_try: tuple[int, ...] = (10, 20, 30, 40, 50, 60, 75, 90, 120),
              cfg: Config | None = None, band: tuple[float, float] = (3.0, 45.0),
              modes: tuple[str, ...] = ("point", "average")) -> list[dict]:
    """Score the model against what actually happened, per (mode, twap window).

    Reports Brier score and log loss for each candidate, plus the market's own
    Brier score over the same samples as a benchmark: if the model cannot beat
    the market's price, there is no edge and no reason to trade.
    """
    cfg = cfg or Config()
    usable = [w for w in windows if w.winner and w.feed_open is not None]
    if not usable:
        return []

    out = []
    for mode in modes:
        for W in windows_to_try:
            series = Series(maxlen=1200)
            briers, market_briers, logs = [], [], []
            hits = total = 0
            for w in usable:
                target = 1.0 if w.winner.lower() == "up" else 0.0
                ptb = w.feed_open
                for tick in w.ticks:
                    if tick.get("feed") is None:
                        continue
                    series.add(int(tick["ts"] * 1000), float(tick["feed"]))
                    left = w.window + 300 - float(tick["ts"])
                    if not (band[0] <= left <= band[1]):
                        continue
                    fc = forecast(series, ptb, w.window + 300, float(tick["ts"]),
                                  twap_window=W, vol_lookback=cfg.model.vol_lookback,
                                  vol_floor=cfg.model.vol_floor,
                                  prob_floor=cfg.model.prob_floor,
                                  prob_cap=cfg.model.prob_cap,
                                  mode=mode, window_start=w.window)
                    if fc is None:
                        continue
                    p = fc.fair_prob_up
                    briers.append((p - target) ** 2)
                    p_clip = min(max(p, 1e-6), 1 - 1e-6)
                    logs.append(-(target * math.log(p_clip) + (1 - target) * math.log(1 - p_clip)))
                    total += 1
                    if (p >= 0.5) == (target >= 0.5):
                        hits += 1
                    up_ask = tick.get("up_ask")
                    if up_ask:
                        market_briers.append((up_ask - target) ** 2)
            if total:
                out.append({
                    "mode": mode,
                    "twap_window": W,
                    "samples": total,
                    "brier": sum(briers) / len(briers),
                    "log_loss": sum(logs) / len(logs),
                    "accuracy": hits / total,
                    "market_brier": (sum(market_briers) / len(market_briers)) if market_briers else None,
                })
    out.sort(key=lambda r: r["brier"])
    return out


def outcome_predictiveness(windows: list[WindowData]) -> list[dict]:
    """How decided is the outcome, second by second? The core edge measurement.

    For each second-to-close bucket, report the accuracy of simply comparing the
    current feed value to the price to beat. Higher accuracy = more lock-in.
    """
    buckets: dict[int, list[int]] = {}
    for w in windows:
        if not w.winner or w.feed_open is None:
            continue
        target_up = w.winner.lower() == "up"
        for tick in w.ticks:
            if tick.get("feed") is None:
                continue
            left = int(w.window + 300 - float(tick["ts"]))
            if not (0 <= left <= 90):
                continue
            pred = tick["feed"] >= w.feed_open
            buckets.setdefault(left, []).append(int(pred == target_up))
    rows = []
    for left in sorted(buckets, reverse=True):
        vals = buckets[left]
        rows.append({"seconds_left": left, "accuracy": sum(vals) / len(vals), "n": len(vals)})
    return rows


def _patch(cfg: Config, overrides: dict) -> Config:
    """Apply {'model__twap_window': 45} style overrides to a Config copy."""
    import copy

    cfg = copy.deepcopy(cfg)
    for path, value in overrides.items():
        target = cfg
        parts = path.split("__")
        for p in parts[:-1]:
            target = getattr(target, p)
        setattr(target, parts[-1], value)
    return cfg
