"""Window arithmetic and Polymarket market discovery.

Markets are listed as `btc-updown-5m-<unix_start>`, one per 300-second window,
aligned to the epoch. We compute the current/next window ourselves rather than
scanning the API, which keeps latency low and avoids pagination.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import requests

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"

_session = requests.Session()
_session.headers["User-Agent"] = "polymarket-btc-bot/1.0"

WINDOW = 300


def window_start(ts: float | None = None) -> int:
    """Unix second at which the 5-minute window containing `ts` began."""
    ts = time.time() if ts is None else ts
    return int(ts) // WINDOW * WINDOW


def window_bounds(ts: float | None = None) -> tuple[int, int]:
    start = window_start(ts)
    return start, start + WINDOW


@dataclass
class Market:
    condition_id: str
    slug: str
    question: str
    start: int
    end: int
    up_token: str
    down_token: str
    tick_size: float = 0.01
    min_order_size: float = 5.0
    fee_rate_bps: int = 0
    accepting_orders: bool = True

    @property
    def tokens(self) -> tuple[str, str]:
        return self.up_token, self.down_token


def discover(start: int) -> Market | None:
    """Fetch the market for the window beginning at `start`."""
    slug = f"btc-updown-5m-{start}"
    try:
        r = _session.get(f"{GAMMA}/markets", params={"slug": slug}, timeout=10)
        r.raise_for_status()
        rows = r.json()
    except (requests.RequestException, ValueError):
        return None
    if not rows:
        return None
    # Never trust a search filter blindly: confirm we got the market we asked for.
    match = next((r for r in rows if r.get("slug") == slug), None)
    if match is None:
        return None
    return _parse(match, start)


def _parse(m: dict, start: int) -> Market | None:
    import json

    tokens = m.get("clobTokenIds") or "[]"
    outcomes = m.get("outcomes") or "[]"
    try:
        tokens = json.loads(tokens) if isinstance(tokens, str) else tokens
        outcomes = json.loads(outcomes) if isinstance(outcomes, str) else outcomes
    except ValueError:
        return None
    if len(tokens) < 2 or len(outcomes) < 2:
        return None

    by_name = {str(o).strip().lower(): t for o, t in zip(outcomes, tokens)}
    up = by_name.get("up")
    down = by_name.get("down")
    if not up or not down:
        return None

    return Market(
        condition_id=m.get("conditionId", ""),
        slug=m.get("slug", ""),
        question=m.get("question", ""),
        start=start,
        end=start + WINDOW,
        up_token=up,
        down_token=down,
        tick_size=float(m.get("orderPriceMinTickSize") or 0.01),
        min_order_size=float(m.get("orderMinSize") or 5.0),
        fee_rate_bps=int(m.get("takerBaseFee") or 0),
        accepting_orders=bool(m.get("acceptingOrders", True)),
    )


def fetch_resolution(slug: str) -> tuple[str | None, list[float]]:
    """Return ("Up"/"Down"/None) and the final outcome prices for a resolved market.

    Queried by slug, because `condition_id` is silently ignored as a filter by
    the Gamma API (it returns arbitrary unrelated markets instead). Closed
    5-minute markets are only returned when `closed=true` is passed.
    """
    import json

    for params in ({"slug": slug, "closed": "true"}, {"slug": slug}):
        try:
            r = _session.get(f"{GAMMA}/markets", params=params, timeout=10)
            r.raise_for_status()
            rows = r.json()
        except (requests.RequestException, ValueError):
            continue
        row = next((m for m in rows if m.get("slug") == slug), None)
        if row is None:
            continue
        outcomes = row.get("outcomes") or "[]"
        prices = row.get("outcomePrices") or "[]"
        try:
            outcomes = json.loads(outcomes) if isinstance(outcomes, str) else outcomes
            prices = json.loads(prices) if isinstance(prices, str) else prices
            prices = [float(p) for p in prices]
        except (ValueError, TypeError):
            return None, []
        # A resolved market prints the winner at ~1.0 and the loser at ~0.0.
        # The `closed` flag lags by minutes on these 5-minute markets, so settle
        # on price convergence instead; we only ever query windows that ended.
        if prices and max(prices) >= 0.99:
            idx = prices.index(max(prices))
            return str(outcomes[idx]).strip().capitalize(), prices
        return None, prices
    return None, []
    # A closed market shows the winner at ~1.0.
    if prices and max(prices) >= 0.99:
        idx = prices.index(max(prices))
        return str(outcomes[idx]).strip().capitalize(), prices
    return None, prices
