"""Live data feeds.

Two background threads:

  RtdsFeed  - Polymarket's real-time data socket. Publishes the Chainlink
              BTC/USD value, which is *the* variable these markets resolve on,
              plus a 60-120s history snapshot on connect so we can compute the
              "price to beat" without waiting.

  BookFeed  - polls the CLOB order book for the current window's two tokens.

Both are thread-based so the trading loop stays plain synchronous code.
"""
from __future__ import annotations

import asyncio
import json
import ssl
import threading
import time
from dataclasses import dataclass, field

import certifi
import requests
import websockets

from .model import Series

RTDS_URL = "wss://ws-live-data.polymarket.com"


def subscription(symbol: str) -> dict:
    """RTDS subscription payload for the Chainlink TWAP stream.

    The `filters` value must be COMPACT JSON. If it contains a space (which is
    what json.dumps produces by default) the server accepts the subscription,
    sends the history snapshot, and then never streams another update. That
    failure is completely silent and looks like a frozen price feed.
    """
    return {
        "action": "subscribe",
        "subscriptions": [
            {
                "topic": "crypto_prices_chainlink",
                "type": "update",
                "filters": json.dumps({"symbol": symbol}, separators=(",", ":")),
            }
        ],
    }
CLOB = "https://clob.polymarket.com"
_SSL = ssl.create_default_context(cafile=certifi.where())


class RtdsFeed:
    """Chainlink TWAP feed over Polymarket's real-time data socket."""

    def __init__(self, symbol: str = "btc/usd", maxlen: int = 900) -> None:
        self.symbol = symbol
        self.series = Series(maxlen=maxlen)
        self.spot: float | None = None
        self.connected = False
        self.last_msg = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "RtdsFeed":
        self._thread = threading.Thread(target=self._run, name="rtds", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                asyncio.run(self._loop())
            except Exception:
                pass
            if self._stop.is_set():
                break
            self.connected = False
            time.sleep(1.0)

    async def _loop(self) -> None:
        sub = subscription(self.symbol)
        async with websockets.connect(
            RTDS_URL, ssl=_SSL, open_timeout=10, ping_interval=20, max_size=2**22
        ) as ws:
            await ws.send(json.dumps(sub))
            self.connected = True
            while not self._stop.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=8)
                except asyncio.TimeoutError:
                    # Watchdog: the socket can stay open while delivering nothing.
                    # Reconnect rather than serve a frozen price to the model.
                    if time.time() - self.last_msg > 10:
                        raise ConnectionError("RTDS silent for 10s")
                    continue
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                self._handle(msg)

    def _handle(self, msg: dict) -> None:
        topic = msg.get("topic")
        payload = msg.get("payload") or {}
        symbol = payload.get("symbol")

        # Both topics carry several instruments (btc/usd, btcusdt, ethusdt, ...).
        # The resolution series must ONLY ever receive the Chainlink btc/usd
        # stream: mixing in a Binance spot snapshot silently corrupts the model.
        if topic == "crypto_prices_chainlink":
            if symbol != self.symbol:
                return
            rows = payload.get("data")
            if isinstance(rows, list):
                # History snapshot on connect: seeds the price to beat, and on
                # a reconnect covers the gap.
                self.series.add_many([(int(x["timestamp"]), float(x["value"])) for x in rows])
                self.last_msg = time.time()
                return
            ts, val = payload.get("timestamp"), payload.get("value")
            if ts and val:
                self.series.add(int(ts), float(val))
                self.last_msg = time.time()
            return

        if topic != "crypto_prices":
            return

        rows = payload.get("data")
        if isinstance(rows, list):
            if symbol == self.symbol:
                # Chainlink history snapshot: seeds the price to beat on connect.
                self.series.add_many([(int(x["timestamp"]), float(x["value"])) for x in rows])
                self.last_msg = time.time()
            elif symbol and symbol.lower() == "btcusdt":
                self.spot = float(rows[-1]["value"])
            return

        if symbol and symbol.lower() == "btcusdt" and payload.get("value"):
            self.spot = float(payload["value"])

    def sanity(self, max_step_frac: float = 0.01) -> str | None:
        """Detect a corrupted series: a >1% move in one second is not BTC."""
        n = len(self.series)
        if n < 30:
            return None
        vals = self.series._v[-120:]
        bad = sum(
            1
            for a, b in zip(vals, vals[1:])
            if a > 0 and abs(b - a) / a > max_step_frac
        )
        return f"{bad} implausible 1s jumps" if bad > 2 else None

    @property
    def stale(self) -> bool:
        return time.time() - self.last_msg > 15.0


@dataclass
class Book:
    token_id: str
    bids: list[tuple[float, float]] = field(default_factory=list)  # (price, size) desc
    asks: list[tuple[float, float]] = field(default_factory=list)  # (price, size) asc
    ts: float = 0.0

    @property
    def best_bid(self) -> float | None:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0][0] if self.asks else None

    def ask_depth(self, max_price: float) -> float:
        return sum(s for p, s in self.asks if p <= max_price + 1e-9)

    def cost_to_buy(self, shares: float, limit: float | None = None) -> tuple[float, float]:
        """(total_cost, shares_filled) walking the asks, stopping at `limit` or `shares`."""
        remaining = shares
        cost = 0.0
        filled = 0.0
        for price, size in self.asks:
            if limit is not None and price > limit + 1e-9:
                break
            take = min(remaining, size)
            cost += take * price
            filled += take
            remaining -= take
            if remaining <= 1e-9:
                break
        return cost, filled


class BookFeed:
    """Polls both outcome books for the current window."""

    def __init__(self, up_token: str, down_token: str, hz: float = 4.0) -> None:
        self.up_token = up_token
        self.down_token = down_token
        self.books: dict[str, Book] = {
            up_token: Book(up_token),
            down_token: Book(down_token),
        }
        self._hz = hz
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._s = requests.Session()
        self._s.headers["User-Agent"] = "polymarket-btc-bot/1.0"
        self.last_error: str | None = None

    def start(self) -> "BookFeed":
        self._thread = threading.Thread(target=self._run, name="book", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        period = 1.0 / max(self._hz, 0.5)
        while not self._stop.is_set():
            t0 = time.time()
            for token in (self.up_token, self.down_token):
                try:
                    r = self._s.get(f"{CLOB}/book", params={"token_id": token}, timeout=4)
                    r.raise_for_status()
                    data = r.json()
                except (requests.RequestException, ValueError) as exc:
                    self.last_error = str(exc)[:120]
                    continue
                self.books[token] = _parse_book(token, data)
            elapsed = time.time() - t0
            time.sleep(max(0.0, period - elapsed))

    def get(self, token: str) -> Book:
        return self.books[token]


def _parse_book(token: str, data: dict) -> Book:
    bids = []
    asks = []
    for side, target, reverse in (
        ("bids", bids, True),
        ("asks", asks, False),
    ):
        for level in data.get(side) or []:
            try:
                target.append((float(level["price"]), float(level["size"])))
            except (KeyError, TypeError, ValueError):
                continue
    bids.sort(key=lambda x: x[0], reverse=True)
    asks.sort(key=lambda x: x[0])
    return Book(token_id=token, bids=bids, asks=asks, ts=time.time())
