"""Order execution: paper simulator and live CLOB broker.

Paper mode walks the real order book so fills and slippage are realistic, and
charges the real taker fee. Use it to measure whether the edge survives costs
before touching real money.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field

from .feeds import Book
from .model import taker_fee


@dataclass
class Fill:
    ts: float
    window: int
    side: str
    token: str
    shares: float
    price: float
    fee: float
    stake: float
    fair_prob: float
    model_edge: float
    venue: str = "paper"


@dataclass
class Position:
    token: str
    side: str
    shares: float
    cost: float
    window: int
    fill: Fill


@dataclass
class Portfolio:
    start_cash: float
    cash: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)
    settled: list[dict] = field(default_factory=list)
    realized: float = 0.0

    def __post_init__(self) -> None:
        if self.cash == 0.0:
            self.cash = self.start_cash

    @property
    def open_notional(self) -> float:
        return sum(p.cost for p in self.positions.values())

    @property
    def equity(self) -> float:
        return self.cash + self.open_notional

    def settle(self, window: int, winner: str | None, note: str = "") -> list[dict]:
        """Pay out $1/share to the winning side, $0 to the loser."""
        out = []
        for token, pos in list(self.positions.items()):
            if pos.window != window:
                continue
            payout = pos.shares if (winner and pos.side.lower() == winner.lower()) else 0.0
            pnl = payout - pos.cost
            self.cash += payout
            self.realized += pnl
            rec = {
                "window": window,
                "side": pos.side,
                "shares": pos.shares,
                "cost": pos.cost,
                "payout": payout,
                "pnl": pnl,
                "winner": winner,
                "note": note,
            }
            self.settled.append(rec)
            out.append(rec)
            del self.positions[token]
        return out


class PaperBroker:
    def __init__(self, portfolio: Portfolio, fee_rate: float = 0.05, slippage: float = 0.0) -> None:
        self.pf = portfolio
        self.fee_rate = fee_rate
        self.slippage = slippage

    def buy(
        self,
        book: Book,
        side: str,
        shares: float,
        window: int,
        fair_prob: float,
        edge: float,
        limit: float | None = None,
    ) -> Fill | None:
        limit = None if limit is None else limit + self.slippage
        cost, filled = book.cost_to_buy(shares, limit)
        if filled <= 0:
            return None
        vwap = cost / filled
        fee = taker_fee(vwap, self.fee_rate) * filled
        if cost + fee > self.pf.cash:
            # Clip the order to what the cash balance can actually pay for.
            per_share = vwap + taker_fee(vwap, self.fee_rate)
            filled = min(filled, max(0.0, self.pf.cash / per_share)) if per_share > 0 else 0.0
            if filled <= 0:
                return None
            cost = vwap * filled
            fee = taker_fee(vwap, self.fee_rate) * filled

        self.pf.cash -= cost + fee
        fill = Fill(
            ts=time.time(),
            window=window,
            side=side,
            token=book.token_id,
            shares=filled,
            price=vwap,
            fee=fee,
            stake=cost,
            fair_prob=fair_prob,
            model_edge=edge,
        )
        self.pf.fills.append(fill)
        prev = self.pf.positions.get(book.token_id)
        if prev:
            total = prev.shares + filled
            prev.cost += cost
            prev.shares = total
        else:
            self.pf.positions[book.token_id] = Position(
                token=book.token_id,
                side=side,
                shares=filled,
                cost=cost,
                window=window,
                fill=fill,
            )
        return fill


class LiveBroker:
    """Real orders via py-clob-client. Requires PRIVATE_KEY and a funded wallet."""

    def __init__(self, private_key: str, host: str, chain_id: int,
                 signature_type: int = 0, funder: str = "",
                 fee_rate: float = 0.05) -> None:
        from py_clob_client.client import ClobClient

        self.fee_rate = fee_rate
        kwargs = {"key": private_key, "chain_id": chain_id, "host": host,
                  "signature_type": signature_type}
        if funder:
            kwargs["funder"] = funder
        self.client = ClobClient(**kwargs)
        self.client.set_api_creds(self.client.create_or_derive_api_creds())

    def buy(self, token: str, side: str, shares: float, stake: float,
            limit: float, window: int, fair_prob: float, edge: float) -> dict:
        from py_clob_client.clob_types import MarketOrderArgs, OrderType

        # FOK: fill the whole size immediately or not at all. Never leave a
        # resting order on a market that expires in seconds.
        args = MarketOrderArgs(token_id=token, amount=stake, side="BUY", price=limit)
        signed = self.client.create_market_order(args)
        resp = self.client.post_order(signed, OrderType.FOK)
        return {"ts": time.time(), "window": window, "side": side, "token": token,
                "shares": shares, "price": limit, "stake": stake,
                "fair_prob": fair_prob, "model_edge": edge,
                "venue": "live", "response": resp}


class TradeLog:
    """Append-only JSONL log of fills and settlements."""

    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def write(self, kind: str, obj) -> None:
        rec = {"kind": kind, "logged_at": time.time()}
        rec.update(obj if isinstance(obj, dict) else asdict(obj))
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
