"""The trading session: one 5-minute window at a time, forever."""
from __future__ import annotations

import json
import os
import time
import traceback

from . import markets
from .broker import PaperBroker, Portfolio, TradeLog
from .config import Config
from .feeds import BookFeed, RtdsFeed
from .model import forecast
from .strategy import decide


class Session:
    def __init__(self, cfg: Config, trading: bool = True) -> None:
        self.cfg = cfg
        self.trading = trading
        self.feed = RtdsFeed()
        self.pf = Portfolio(start_cash=cfg.risk.bankroll)
        self.live = None
        if cfg.exec.paper:
            self.broker = PaperBroker(self.pf, fee_rate=cfg.fees.taker_rate)
        else:
            from .broker import LiveBroker

            self.broker = None
            self.live = LiveBroker(
                private_key=cfg.exec.private_key,
                host=cfg.exec.host,
                chain_id=cfg.exec.chain_id,
                signature_type=cfg.exec.signature_type,
                funder=cfg.exec.funder,
                fee_rate=cfg.fees.taker_rate,
            )
        self.log = TradeLog(os.path.join(cfg.data_dir, "trades.jsonl"))
        self.ticks_path = os.path.join(cfg.data_dir, "ticks.jsonl")
        os.makedirs(cfg.data_dir, exist_ok=True)
        self._ticks = open(self.ticks_path, "a")
        self.day_start_equity = cfg.risk.bankroll
        self.halted = False
        self.windows_played = 0
        self.market: markets.Market | None = None
        self.book_feed: BookFeed | None = None
        self.price_to_beat: float | None = None
        self.trades_this_window = 0
        self.pending: list[markets.Market] = []
        self._pending_try: dict[int, float] = {}

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        if self.book_feed:
            self.book_feed.stop()
        self.feed.stop()
        self._ticks.close()

    def run(self, max_windows: int | None = None, minutes: float | None = None) -> None:
        self.feed.start()
        deadline = time.time() + minutes * 60 if minutes else None
        print(f"[session] feed warming up (paper={self.cfg.exec.paper}, trading={self.trading})")
        start = time.time()
        warned = False
        while not self.feed.connected or len(self.feed.series) < 5:
            if not warned and time.time() - start > 20:
                print("[session] warning: RTDS not delivering chainlink data yet")
                warned = True
            time.sleep(0.25)
        try:
            while True:
                if deadline and time.time() > deadline:
                    print("[session] time limit reached")
                    break
                if max_windows and self.windows_played >= max_windows:
                    print(f"[session] played {self.windows_played} windows")
                    break
                self._play_window()
        except KeyboardInterrupt:
            print("\n[session] stopped")
        finally:
            deadline = time.time() + 200
            while self.pending and time.time() < deadline:
                self._process_pending(time.time())
                time.sleep(2.0)
            for market in list(self.pending):
                self._finalize(market, self._feed_winner(market), "feed-at-exit")
            self.close()
            self._report()

    # -- one window --------------------------------------------------------
    def _play_window(self) -> None:
        start, end = markets.window_bounds()
        market = markets.discover(start)
        if market is None:
            # Window not listed yet (or rolled over); retry briefly.
            time.sleep(1.0)
            return

        self.market = market
        self.price_to_beat = None
        self.trades_this_window = 0
        if self.book_feed:
            self.book_feed.stop()
        self.book_feed = BookFeed(market.up_token, market.down_token, hz=4.0).start()

        print(f"\n[session] window {start} {market.question}")
        print(f"          tokens up={market.up_token[:12]}.. down={market.down_token[:12]}..")

        last_tick = 0.0
        while time.time() < end:
            now = time.time()
            self._process_pending(now)
            self._maybe_trade(now, market)
            if now - last_tick >= 1.0:
                self._record_tick(now, market)
                last_tick = now
            time.sleep(0.1)

        # Queue settlement: waiting here would delay the next window's start.
        self.pending.append(market)
        if self.book_feed:
            self.book_feed.stop()
            self.book_feed = None
        self.windows_played += 1

    def _price_to_beat(self, market: markets.Market) -> float | None:
        if self.price_to_beat is not None:
            return self.price_to_beat
        v = self.feed.series.at(market.start, tolerance=2)
        if v is not None:
            self.price_to_beat = v
        return self.price_to_beat

    def _maybe_trade(self, now: float, market: markets.Market) -> None:
        if not self.trading:
            return
        if self.halted or self.book_feed is None:
            return
        ptb = self._price_to_beat(market)
        if ptb is None:
            return
        fc = forecast(
            self.feed.series,
            ptb,
            market.end,
            now,
            twap_window=self.cfg.model.twap_window,
            vol_lookback=self.cfg.model.vol_lookback,
            vol_floor=self.cfg.model.vol_floor,
            prob_floor=self.cfg.model.prob_floor,
            prob_cap=self.cfg.model.prob_cap,
            mode=self.cfg.model.resolution_mode,
            window_start=market.start,
        )
        if fc is None:
            return

        book_up = self.book_feed.get(market.up_token)
        book_down = self.book_feed.get(market.down_token)
        decision = decide(
            fc, book_up, book_down,
            self.cfg.strategy, self.cfg.risk,
            bankroll=self.pf.cash,
            fee_rate=self.cfg.fees.taker_rate,
            open_notional=self.pf.open_notional,
            trades_this_window=self.trades_this_window,
        )
        if decision.action != "buy" or decision.opp is None:
            return
        opp = decision.opp
        book = book_up if opp.side == "Up" else book_down
        if self.live is not None:
            self._live_buy(opp, decision, book, market, fc)
            return
        fill = self.broker.buy(
            book, opp.side, decision.shares, market.start, opp.fair_prob, opp.edge
        )
        if fill:
            self.trades_this_window += 1
            self.log.write("fill", fill)
            print(
                f"  BUY {opp.side:4s} {fill.shares:7.2f} @ {fill.price:.3f} "
                f"stake ${fill.stake:6.2f} fee ${fill.fee:.3f} "
                f"p={opp.fair_prob:.3f} edge={opp.edge:.3f} "
                f"({fc.seconds_left:.0f}s left, V={fc.feed_value:.1f} ptb={ptb:.1f})"
            )
        self._check_loss_limit()

    def _live_buy(self, opp, decision, book, market, fc) -> None:
        """Place a real FOK order and mirror it locally so P&L still reconciles."""
        from .broker import Fill, Position

        limit = round(min(0.99, opp.ask + market.tick_size), 3)
        try:
            resp = self.live.buy(
                token=opp.token, side=opp.side, shares=decision.shares,
                stake=decision.stake, limit=limit, window=market.start,
                fair_prob=opp.fair_prob, edge=opp.edge,
            )
        except Exception as exc:  # noqa: BLE001 - network/venue errors must not kill the loop
            print(f"  [live] order failed: {exc}")
            traceback.print_exc(limit=1)
            return
        ok = str(resp.get("response", {}).get("status", "")).lower() in ("matched", "live")
        print(f"  [live] BUY {opp.side} {decision.shares:.2f} @ {limit} -> {ok} "
              f"p={opp.fair_prob:.3f} edge={opp.edge:.3f}")
        self.log.write("live_order", resp)
        if not ok:
            return
        vwap = limit
        fee = self.cfg.fees.taker_rate * vwap * (1 - vwap) * decision.shares
        cost = vwap * decision.shares
        self.pf.cash -= cost + fee
        fill = Fill(ts=time.time(), window=market.start, side=opp.side, token=opp.token,
                    shares=decision.shares, price=vwap, fee=fee, stake=cost,
                    fair_prob=opp.fair_prob, model_edge=opp.edge, venue="live")
        self.pf.fills.append(fill)
        self.pf.positions[opp.token] = Position(opp.token, opp.side, decision.shares,
                                                cost, market.start, fill)
        self.trades_this_window += 1
        self._check_loss_limit()

    def _record_tick(self, now: float, market: markets.Market) -> None:
        if self.book_feed is None:
            return
        ptb = self._price_to_beat(market)
        latest = self.feed.series.latest
        up = self.book_feed.get(market.up_token)
        down = self.book_feed.get(market.down_token)
        fc = None
        if ptb is not None and latest is not None:
            fc = forecast(
                self.feed.series, ptb, market.end, now,
                twap_window=self.cfg.model.twap_window,
                vol_lookback=self.cfg.model.vol_lookback,
                vol_floor=self.cfg.model.vol_floor,
                prob_floor=self.cfg.model.prob_floor,
                prob_cap=self.cfg.model.prob_cap,
                mode=self.cfg.model.resolution_mode,
                window_start=market.start,
            )
        rec = {
            "ts": round(now, 3),
            "window": market.start,
            "seconds_left": round(market.end - now, 2),
            "feed": latest[1] if latest else None,
            "spot": self.feed.spot,
            "price_to_beat": ptb,
            "fair_up": round(fc.fair_prob_up, 5) if fc else None,
            "prob_sd": round(fc.prob_sd, 5) if fc else None,
            "up_bid": up.best_bid,
            "up_ask": up.best_ask,
            "down_bid": down.best_bid,
            "down_ask": down.best_ask,
            "up_ask_depth": up.ask_depth(up.best_ask) if up.best_ask else 0,
            "down_ask_depth": down.ask_depth(down.best_ask) if down.best_ask else 0,
        }
        self._ticks.write(json.dumps(rec) + "\n")
        self._ticks.flush()

    def _process_pending(self, now: float) -> None:
        """Settle finished windows without blocking the live loop."""
        for market in list(self.pending):
            if now < market.end + 20:
                continue
            # Poll at most every 5s per window; the API lags by minutes anyway.
            if now - self._pending_try.get(market.start, 0.0) < 5.0:
                continue
            self._pending_try[market.start] = now
            winner, _ = markets.fetch_resolution(market.slug)
            note = "api"
            if winner is None:
                # The API lags. After 3 minutes, fall back to the resolution rule
                # we model, computed from the feed we recorded ourselves.
                if now < market.end + 180:
                    continue
                winner = self._feed_winner(market)
                note = "feed"
            self.pending.remove(market)
            self._pending_try.pop(market.start, None)
            self._finalize(market, winner, note)

    def _feed_winner(self, market: markets.Market) -> str | None:
        ptb = self.price_to_beat
        if ptb is None:
            return None
        if self.cfg.model.resolution_mode == "average":
            got = self.feed.series.mean_over(market.start, market.end)
            if got is None:
                return None
            return "Up" if got[0] >= ptb else "Down"
        final = self.feed.series.at(market.end, tolerance=4)
        if final is None:
            return None
        return "Up" if final >= ptb else "Down"

    def _finalize(self, market: markets.Market, winner: str | None, note: str) -> None:
        results = self.pf.settle(market.start, winner, note)
        rec = {
            "window": market.start,
            "winner": winner,
            "note": note,
            "feed_open": self.price_to_beat,
            "feed_close": self.feed.series.at(market.end, tolerance=4),
            "pnl": sum(r["pnl"] for r in results),
            "equity": round(self.pf.equity, 4),
            "cash": round(self.pf.cash, 4),
            "settled": results,
        }
        self.log.write("window", rec)
        self._ticks.write(json.dumps({"kind": "result", **rec}) + "\n")
        self._ticks.flush()
        print(f"  result: {winner or 'unknown'} ({note}) pnl ${rec['pnl']:+.2f} "
              f"equity ${rec['equity']:.2f}")

    def _check_loss_limit(self) -> None:
        floor = self.day_start_equity * (1 - self.cfg.risk.daily_loss_limit_frac)
        if self.pf.equity <= floor and not self.halted:
            self.halted = True
            print(f"  [risk] daily loss limit hit (equity ${self.pf.equity:.2f}); halting")

    def _report(self) -> None:
        settled = self.pf.settled
        wins = sum(1 for r in settled if r["payout"] > 0)
        n = len(settled)
        print("\n=== session summary ===")
        print(f"windows settled : {n}")
        print(f"win rate        : {wins}/{n}" + (f" = {wins/n:.1%}" if n else ""))
        print(f"realized pnl    : ${self.pf.realized:+.2f}")
        print(f"equity          : ${self.pf.equity:.2f} (start ${self.pf.start_cash:.2f})")
        print(f"ticks written   : {self.ticks_path}")
