"""CLI entry point.

    python main.py record    --minutes 60            # collect data, trade nothing
    python main.py run       --windows 12            # paper trade
    python main.py predict                           # one-shot model read-out
    python main.py backtest  --file data/ticks.jsonl [--grid]
    python main.py calibrate --file data/ticks.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from bot import analysis, markets
from bot.config import Config, load
from bot.feeds import RtdsFeed
from bot.model import forecast

REPO = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TICKS = os.path.join(REPO, "data", "ticks.jsonl")


def cmd_record(args: argparse.Namespace) -> int:
    from bot.session import Session

    cfg = load()
    cfg.data_dir = args.data_dir
    s = Session(cfg, trading=False)
    s.run(minutes=args.minutes, max_windows=args.windows)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from bot.session import Session

    cfg = load()
    cfg.data_dir = args.data_dir
    if args.live:
        if os.environ.get("I_UNDERSTAND_REAL_MONEY") != "1":
            print("refusing --live: set I_UNDERSTAND_REAL_MONEY=1 to confirm you are "
                  "risking real funds. Test with paper mode first.")
            return 2
        if not cfg.exec.private_key:
            print("refusing --live: PRIVATE_KEY is not set")
            return 2
        cfg.exec.paper = False
        print("!!! LIVE TRADING — real money is at risk !!!")
    s = Session(cfg, trading=True)
    s.run(minutes=args.minutes, max_windows=args.windows)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    cfg = load()
    start, end = markets.window_bounds()
    market = markets.discover(start)
    if market is None:
        print("no market for the current window")
        return 1
    feed = RtdsFeed().start()
    deadline = time.time() + 20
    while len(feed.series) < 5 and time.time() < deadline:
        time.sleep(0.2)
    ptb = feed.series.at(market.start, tolerance=2)
    now = time.time()
    if ptb is None:
        print(f"joined mid-window: the feed snapshot does not reach the window start "
              f"({now - market.start:.0f}s ago). Run `run`/`record` from before a "
              f"window opens to get a price to beat.")
        feed.stop()
        return 1
    fc = forecast(feed.series, ptb, market.end, now,
                  twap_window=cfg.model.twap_window)
    print(f"market     : {market.question}")
    print(f"window     : {start} -> {end} ({end - now:.0f}s left)")
    print(f"price/beat : {ptb}")
    if fc:
        print(f"feed now   : {fc.feed_value:.2f}")
        print(f"expected   : {fc.expected_final:.2f} (drift {fc.drift:+.2f})")
        print(f"threshold σ: ${fc.threshold_sd:.2f}")
        print(f"P(Up)      : {fc.fair_prob_up:.3f}  (+/- {fc.prob_sd:.3f})")
    feed.stop()
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    windows = analysis.load_ticks(args.file)
    if not windows:
        print(f"no usable windows in {args.file} — run `record` first")
        return 1
    resolved = [w for w in windows if w.winner]
    print(f"loaded {len(windows)} windows ({len(resolved)} resolved)")
    cfg = load()
    if args.grid:
        rows = []
        for edge in (0.01, 0.02, 0.03, 0.05, 0.08):
            for left in (60, 45, 30, 20, 15):
                for right in (3, 5, 10):
                    r = analysis.replay(
                        windows, cfg,
                        **{"strategy__min_edge": edge,
                           "strategy__max_seconds_left": float(left),
                           "strategy__min_seconds_left": float(right)},
                    )
                    s = r.summary()
                    rows.append((s["pnl"], edge, left, right, s))
        rows.sort(key=lambda x: -x[0])
        print(f"{'pnl':>8} {'edge':>5} {'maxL':>5} {'minL':>5} {'trades':>6} "
              f"{'win%':>6} {'dd%':>6} {'sharpe':>8}")
        for pnl, edge, left, right, s in rows[:15]:
            print(f"{pnl:8.2f} {edge:5.2f} {left:5d} {right:5d} {s['trades']:6d} "
                  f"{100*s['win_rate']:6.1f} {s['max_drawdown_pct']:6.1f} "
                  f"{s['sharpe_annualised']:8.1f}")
        return 0

    r = analysis.replay(windows, cfg)
    s = r.summary()
    print("\n--- backtest ---")
    for k, v in s.items():
        print(f"{k:20s}: {v:.4f}" if isinstance(v, float) else f"{k:20s}: {v}")
    if r.trades:
        print("\nlast 10 trades:")
        for t in r.trades[-10:]:
            print(f"  w={t['window']} {t['side']:4s} {t['shares']:6.2f} @ {t['price']:.3f} "
                  f"p={t['fair_prob']:.3f} edge={t['edge']:.3f} {t['seconds_left']:5.1f}s")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    windows = analysis.load_ticks(args.file)
    if not windows:
        print(f"no usable windows in {args.file} — run `record` first")
        return 1
    print(f"loaded {len(windows)} windows, {sum(1 for w in windows if w.winner)} resolved\n")
    rows = analysis.calibrate(windows)
    if not rows:
        print("not enough resolved windows to calibrate yet")
        return 1
    print(f"{'mode':>8} {'twap_W':>7} {'samples':>8} {'brier':>8} {'logloss':>9} "
          f"{'acc':>7} {'mkt_brier':>10}")
    for r in rows[:12]:
        mb = f"{r['market_brier']:.5f}" if r["market_brier"] is not None else "n/a"
        print(f"{r['mode']:>8} {r['twap_window']:7d} {r['samples']:8d} {r['brier']:8.5f} "
              f"{r['log_loss']:9.5f} {r['accuracy']:7.3f} {mb:>10}")
    best = rows[0]
    print(f"\nbest: mode={best['mode']} TWAP_W={best['twap_window']} "
          f"(brier {best['brier']:.5f})")
    if best["market_brier"] is not None:
        delta = best["market_brier"] - best["brier"]
        verdict = "BEATS the market" if delta > 0 else "LOSES to the market price"
        print(f"market brier {best['market_brier']:.5f} -> model {verdict} by {abs(delta):.5f}")
        if delta <= 0:
            print("  No measurable edge. Do not trade this until that changes.")
    print(f"Set RESOLUTION_MODE={best['mode']} and TWAP_WINDOW={best['twap_window']} "
          f"in .env, then re-run backtest.\n")

    print("--- how decided is the outcome, second by second ---")
    print(f"{'secs_left':>9} {'accuracy':>9} {'n':>6}")
    for row in analysis.outcome_predictiveness(windows):
        if row["seconds_left"] % 5 == 0:
            print(f"{row['seconds_left']:9d} {row['accuracy']:9.3f} {row['n']:6d}")
    return 0


def cmd_backfill(args: argparse.Namespace) -> int:
    """Attach ground-truth outcomes to recorded windows that never settled."""
    windows = analysis.load_ticks(args.file)
    missing = [w for w in windows if not w.winner]
    print(f"{len(windows)} windows, {len(missing)} without an outcome")
    fixed = 0
    for w in missing:
        winner, _ = markets.fetch_resolution(f"{args.series}-{w.window}")
        w.winner = winner
        if winner:
            fixed += 1
        print(f"  {w.window}: {winner}")
    if fixed:
        with open(args.file, "a") as fh:
            for w in missing:
                if not w.winner:
                    continue
                fh.write(json.dumps({
                    "kind": "result",
                    "window": w.window,
                    "winner": w.winner,
                    "note": "backfill",
                    "feed_open": w.feed_open or (w.ticks[0].get("price_to_beat") if w.ticks else None),
                    "feed_close": w.feed_close,
                }) + "\n")
    print(f"backfilled {fixed}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Polymarket BTC 5-minute up/down bot")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("record", help="record market + feed data without trading")
    r.add_argument("--minutes", type=float, default=60)
    r.add_argument("--windows", type=int, default=None)
    r.add_argument("--data-dir", default="data")
    r.set_defaults(func=cmd_record)

    run = sub.add_parser("run", help="trade (paper by default)")
    run.add_argument("--minutes", type=float, default=None)
    run.add_argument("--windows", type=int, default=None)
    run.add_argument("--data-dir", default="data")
    run.add_argument("--live", action="store_true", help="place real orders")
    run.set_defaults(func=cmd_run)

    pred = sub.add_parser("predict", help="print the model's current view")
    pred.set_defaults(func=cmd_predict)

    bt = sub.add_parser("backtest", help="replay recorded ticks")
    bt.add_argument("--file", default=DEFAULT_TICKS)
    bt.add_argument("--grid", action="store_true", help="search strategy parameters")
    bt.set_defaults(func=cmd_backtest)

    cal = sub.add_parser("calibrate", help="fit the TWAP window and score the model")
    cal.add_argument("--file", default=DEFAULT_TICKS)
    cal.set_defaults(func=cmd_calibrate)

    bf = sub.add_parser("backfill", help="fetch outcomes for recorded but unsettled windows")
    bf.add_argument("--file", default=DEFAULT_TICKS)
    bf.add_argument("--series", default="btc-updown-5m")
    bf.set_defaults(func=cmd_backfill)

    args = p.parse_args(argv)
    try:
        from dotenv import load as load_env

        load_env(os.path.join(REPO, ".env"))
    except ImportError:
        pass
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
