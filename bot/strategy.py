"""Signal generation: turn a forecast + order books into a concrete order."""
from __future__ import annotations

from dataclasses import dataclass

from .config import RiskConfig, StrategyConfig
from .feeds import Book
from .model import Forecast, edge_per_share, kelly_fraction, taker_fee


@dataclass
class Opportunity:
    side: str            # "Up" | "Down"
    token: str
    ask: float
    fair_prob: float
    edge: float          # USDC per share, net of taker fee
    edge_ratio: float    # edge / probability uncertainty
    depth: float         # shares available at the ask

    @property
    def return_on_stake(self) -> float:
        return self.edge / self.ask if self.ask > 0 else 0.0


@dataclass
class Decision:
    action: str                  # "buy" | "hold" | "skip"
    opp: Opportunity | None = None
    stake: float = 0.0
    shares: float = 0.0
    reason: str = ""


def evaluate(
    fc: Forecast,
    book_up: Book,
    book_down: Book,
    cfg: StrategyConfig,
    fee_rate: float = 0.05,
) -> list[Opportunity]:
    """Rank the two sides by net edge per share."""
    out: list[Opportunity] = []
    for side, book, prob in (
        ("Up", book_up, fc.fair_prob_up),
        ("Down", book_down, 1.0 - fc.fair_prob_up),
    ):
        ask = book.best_ask
        if ask is None or not (0.0 < ask < 1.0):
            continue
        depth = book.ask_depth(ask)
        if depth <= 0:
            continue
        edge = edge_per_share(prob, ask, fee_rate)
        if edge <= 0:
            continue
        ratio = edge / fc.prob_sd if fc.prob_sd > 1e-9 else float("inf")
        out.append(
            Opportunity(
                side=side,
                token=book.token_id,
                ask=ask,
                fair_prob=prob,
                edge=edge,
                edge_ratio=ratio,
                depth=depth,
            )
        )
    out.sort(key=lambda o: o.edge, reverse=True)
    return out


def decide(
    fc: Forecast,
    book_up: Book,
    book_down: Book,
    strategy: StrategyConfig,
    risk: RiskConfig,
    bankroll: float,
    fee_rate: float = 0.05,
    open_notional: float = 0.0,
    trades_this_window: int = 0,
) -> Decision:
    if trades_this_window >= risk.max_trades_per_window:
        return Decision("hold", reason="window trade limit reached")
    if not (strategy.min_seconds_left <= fc.seconds_left <= strategy.max_seconds_left):
        return Decision(
            "hold",
            reason=f"outside entry band ({fc.seconds_left:.0f}s left)",
        )

    opps = evaluate(fc, book_up, book_down, strategy, fee_rate)
    if not opps:
        return Decision("hold", reason="no positive edge")
    best = opps[0]
    if best.edge < strategy.min_edge:
        return Decision("hold", reason=f"edge {best.edge:.3f} below threshold")
    if best.edge_ratio < strategy.min_edge_to_uncertainty:
        return Decision("hold", reason=f"edge/uncertainty {best.edge_ratio:.2f} too low")

    k = kelly_fraction(best.fair_prob, best.ask)
    if k <= 0:
        return Decision("hold", reason="kelly says no")

    stake = bankroll * risk.kelly_fraction * k
    stake = min(stake, bankroll * risk.max_stake_frac, risk.max_stake_usd)
    room = max(0.0, bankroll * risk.max_open_notional_frac - open_notional)
    stake = min(stake, room, bankroll)

    if stake < risk.min_stake_usd:
        return Decision("skip", opp=best, reason=f"stake {stake:.2f} below minimum")

    # Never ask for more shares than the visible depth can fill.
    shares = min(stake / best.ask, best.depth)
    stake = shares * best.ask
    if stake < risk.min_stake_usd:
        return Decision("skip", opp=best, reason="insufficient book depth")

    return Decision("buy", opp=best, stake=stake, shares=shares, reason="edge")


def fee_for(price: float, shares: float, rate: float = 0.05) -> float:
    return taker_fee(price, rate) * shares
