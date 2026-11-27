"""Configuration, loaded from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _i(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class ModelConfig:
    # Effective averaging window of the Chainlink TWAP feed, in seconds.
    # The resolution rule compares the feed value at window end vs window start.
    # Calibrate this with `python main.py calibrate` on recorded data.
    twap_window: float = _f("TWAP_WINDOW", 60.0)
    # Seconds of feed history used to estimate the per-second volatility of the feed.
    vol_lookback: int = _i("VOL_LOOKBACK", 120)
    # Floor on the volatility estimate (USD/sec) so a quiet market cannot
    # produce absurdly confident probabilities.
    vol_floor: float = _f("VOL_FLOOR", 0.3)
    # Probability is never allowed past these bounds: the model is an
    # approximation and the feed can gap.
    prob_floor: float = _f("PROB_FLOOR", 0.005)
    prob_cap: float = _f("PROB_CAP", 0.995)
    # "point"  = TWAP value at the deadline vs at the open
    # "average" = average price over the window vs at the open
    # Calibrate this against recorded outcomes before trusting it.
    resolution_mode: str = os.environ.get("RESOLUTION_MODE", "point")


@dataclass
class StrategyConfig:
    # Only consider entering when this many seconds remain in the window.
    min_seconds_left: float = _f("MIN_SECONDS_LEFT", 3.0)
    max_seconds_left: float = _f("MAX_SECONDS_LEFT", 45.0)
    # Require edge = fair_prob - price - fees to exceed this, in probability units.
    min_edge: float = _f("MIN_EDGE", 0.03)
    # Skip if the model's own uncertainty is large relative to the edge.
    # (edge / sigma_of_prob). Higher = fewer, safer trades.
    min_edge_to_uncertainty: float = _f("MIN_EDGE_TO_UNCERTAINTY", 0.5)


@dataclass
class RiskConfig:
    bankroll: float = _f("BANKROLL", 100.0)
    # Fraction of Kelly to bet. Full Kelly is far too aggressive for a model
    # this approximate; quarter Kelly is the sane default.
    kelly_fraction: float = _f("KELLY_FRACTION", 0.25)
    # Hard cap per trade as a fraction of bankroll.
    max_stake_frac: float = _f("MAX_STAKE_FRAC", 0.05)
    max_stake_usd: float = _f("MAX_STAKE_USD", 25.0)
    min_stake_usd: float = _f("MIN_STAKE_USD", 5.0)  # Polymarket min order is 5
    # Stop trading for the rest of the day if equity drops this fraction.
    daily_loss_limit_frac: float = _f("DAILY_LOSS_LIMIT_FRAC", 0.10)
    # Never hold more than this much notional across open positions.
    max_open_notional_frac: float = _f("MAX_OPEN_NOTIONAL_FRAC", 0.30)
    max_trades_per_window: int = _i("MAX_TRADES_PER_WINDOW", 1)


@dataclass
class FeeConfig:
    # Polymarket taker fee for BTC 5m up/down: 0.05 * p * (1 - p) per share.
    # Makers pay nothing. Verified against the published fee tables.
    taker_rate: float = _f("TAKER_FEE_RATE", 0.05)
    maker_rate: float = _f("MAKER_FEE_RATE", 0.0)
    # Fallback fee rate if the API does not report one.
    default_bps: int = _i("DEFAULT_FEE_BPS", 1000)


@dataclass
class ExecutionConfig:
    paper: bool = os.environ.get("PAPER", "1") not in ("0", "false", "False")
    # Signature type for py-clob-client: 0 = EOA, 1 = email/magic, 2 = browser proxy.
    signature_type: int = _i("SIGNATURE_TYPE", 0)
    funder: str = os.environ.get("FUNDER_ADDRESS", "")
    private_key: str = os.environ.get("PRIVATE_KEY", "")
    host: str = os.environ.get("CLOB_HOST", "https://clob.polymarket.com")
    chain_id: int = _i("CHAIN_ID", 137)
    # Paper fills: walk this many cents of slippage on top of the touch.
    paper_slippage: float = _f("PAPER_SLIPPAGE", 0.0)


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    fees: FeeConfig = field(default_factory=FeeConfig)
    exec: ExecutionConfig = field(default_factory=ExecutionConfig)
    data_dir: str = os.environ.get("DATA_DIR", "data")
    window_seconds: int = 300
    # Series slug prefix for BTC 5-minute up/down markets.
    series_prefix: str = "btc-updown-5m"
    log_level: str = os.environ.get("LOG_LEVEL", "INFO")


def load() -> Config:
    return Config()
