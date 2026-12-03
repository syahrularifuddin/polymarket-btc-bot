# Polymarket BTC 5-Minute Up/Down Bot

A trading bot for Polymarket's **"Bitcoin Up or Down" 5-minute markets**
(series `btc-up-or-down-5m`), built around the actual resolution rule rather
than chart patterns or ML guesses.

---

## Read this first

**No algorithm guarantees profit.** A 5-minute BTC up/down market is a
near-coin-flip against a 1-cent spread and a real taker fee. Anyone telling you
otherwise is selling something.

What this bot actually does is exploit one concrete, mechanical feature of these
markets: **the outcome is decided by a smoothed (time-weighted average) price
feed, not the spot price.** In the final minute, part of the deciding average has
already been printed. When the market's price has not caught up with that, there
is a quantifiable edge. Whether the edge survives fees and competition is an
empirical question, and this repo ships the tools to answer it:

- `record` collects live data,
- `calibrate` scores the model against real outcomes (and against the market itself),
- `backtest` replays everything with any parameters,
- paper mode trades it with no money at stake.

**Do all four before going live. The default configuration is deliberately
conservative, not profitable.**

---

## The resolution rule (this is the whole edge)

From Polymarket's docs and the market description:

> "Up" resolves if the **Chainlink BTC/USD TWAP** at the window's end is `>=`
> the value at the window's start.

The feed is a **60-second time-weighted average price**, published every second.
So, with `V(t)` the feed value, `A = V(T0)` the "price to beat", `r = T1 - t` the
seconds remaining and `W` the averaging window:

```
V(T1) - V(t) = (1/W) * [ ∫_t^{T1} S  −  ∫_{t−W}^{T1−W} S ]
```

The **second integral covers the past**. It is already known. That is the edge.
Writing the exit slice's average price as `V(t − W + r)`:

```
E[V(T1)] = V(t) + (r/W) · (V(t) − V(t − W + r))          deterministic drift
Var[V(T1)] = σ²_dV · r³ / (6W)                             closing variance
P(Up)       = Φ( (E[V(T1)] − A) / sd )
```

(`σ_dV` is the feed's observed per-second volatility, estimated robustly from a
median absolute deviation.)

Consequences the bot relies on:

| Situation | Behaviour |
| --- | --- |
| `r = 0` | `sd = 0` → the outcome is fully decided; model is deterministic |
| `r → W` | uncertainty grows, probability pulled toward 50% |
| `r > W` | the deciding average is *entirely* in the future — no edge exists |

That last row is why the entry band defaults to **the final 45 seconds**.

`bot/model.py` implements this; `tests/test_model.py` checks the derivation,
including that the standard deviation scales as `r^1.5`.

---

## The fee is the real opponent

Polymarket charges takers **`0.05 × p × (1−p)` per share** on BTC 5m/15m
up/down markets (makers pay zero). At 50/50 that is **2.5% of your stake**.

Verified against the published fee table (`TestFee.test_table`):

| Price | Fee per 100 shares |
| --- | --- |
| 0.10 | $0.45 |
| 0.30 | $1.05 |
| 0.50 | $1.25 |
| 0.70 | $1.05 |

So a 2-cent edge at 50c is *not* a 2-cent edge. The bot computes
`edge = p − ask − fee` and refuses anything under `MIN_EDGE` (default 3c).

---

## Architecture

```
main.py                 CLI: record | run | predict | backtest | calibrate
bot/config.py           all tunables, from environment variables
bot/model.py            resolution model, fees, Kelly  <- the core
bot/markets.py          window maths, market discovery, settlement lookup
bot/feeds.py            RTDS Chainlink feed + CLOB order books
bot/strategy.py         edge detection and order sizing
bot/broker.py           paper fills (book-walking) and live CLOB orders
bot/session.py          the 5-minute window loop
bot/analysis.py         backtest replay, calibration, predictiveness
tests/                  40 unit tests
```

### Data flow

```
Polymarket RTDS (wss)  ── Chainlink BTC/USD TWAP, 1/sec ─┐
                                                          ├─► model ─► edge ─► risk ─► order
Polymarket CLOB (REST, 4Hz) ── best bid/ask + depth ─────┘                        │
                                                                                   ▼
                                                                         paper fill / FOK
```

---

## Quickstart

```bash
cd polymarket-btc-bot
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env

# 1. See what the model thinks, right now
.venv/bin/python main.py predict

# 2. Collect data (needed for steps 3 and 4)
.venv/bin/python main.py record --minutes 120

# 3. Which reading of the rule fits the data? Which W? Is there any edge?
.venv/bin/python main.py calibrate --file data/ticks.jsonl

# 4. Replay the strategy, optionally over a parameter grid
.venv/bin/python main.py backtest --file data/ticks.jsonl
.venv/bin/python main.py backtest --file data/ticks.jsonl --grid

# 5. Paper trade it live
.venv/bin/python main.py run --windows 12
```

### Going live (only after the numbers say so)

Requires `py-clob-client`, a funded Polygon wallet and USDC allowance:

```bash
export PAPER=0              # simulation off
export PRIVATE_KEY=0x...
export I_UNDERSTAND_REAL_MONEY=1     # explicit confirmation, checked in code
.venv/bin/python main.py run --live --windows 5
```

Live orders are **FOK** — fill immediately or not at all — because leaving a
resting order on a market that dies in seconds is how you get filled exactly
when you are wrong.

---

## Configuration

Everything is env-driven; see `.env.example`. The ones that matter:

| Variable | Default | Meaning |
| --- | --- | --- |
| `MIN_EDGE` | `0.03` | minimum net edge per share after fees |
| `MIN_EDGE_TO_UNCERTAINTY` | `0.5` | edge ÷ model uncertainty; higher = safer |
| `MAX_SECONDS_LEFT` | `45` | never enter earlier than the final 45s |
| `KELLY_FRACTION` | `0.25` | quarter-Kelly (full Kelly is suicide here) |
| `MAX_STAKE_FRAC` | `0.05` | hard cap: 5% of bankroll per trade |
| `DAILY_LOSS_LIMIT_FRAC` | `0.10` | halt for the day at −10% |
| `TWAP_WINDOW` | `60` | feed averaging window — **calibrate this** |
| `RESOLUTION_MODE` | `point` | `point` or `average` — **see below** |

---

## Open question: `point` vs `average`

Polymarket's docs and the market description are read in two defensible ways:

- **`point`** — compare the TWAP *at* the deadline with the TWAP at the open.
  The outcome locks in during the final ~60 seconds.
- **`average`** — compare the average price *over* the whole 5-minute window with
  the price at the open. The outcome starts locking in immediately, so a much
  earlier edge exists.

Both are implemented. `main.py calibrate` scores both against real outcomes and
tells you which one fits, plus whether either beats the market's own price. **Do
not trade until that comparison favours the model.**

---

## Risk controls (all enforced in code)

- Quarter-Kelly sizing, capped at 5% of bankroll and an absolute `MAX_STAKE_USD`
- Max 1 trade per window; max 30% of bankroll deployed at once
- Daily loss limit halts the session
- Orders clipped to visible book depth, never more
- Probability capped at [0.5%, 99.5%]: the model is an approximation
- Refuses to trade if the feed is stale (>10s) or the series looks corrupted

## Real-time data gotchas (learned the hard way)

Polymarket's RTDS socket fails **silently** in two ways, both of which look
exactly like "the price stopped moving". Both are handled, and both are covered
by tests, but they are worth knowing if you touch `bot/feeds.py`:

1. **The `filters` JSON must be compact.** `{"symbol":"btc/usd"}` streams fine;
   `{"symbol": "btc/usd"}` (what `json.dumps` produces by default, with a space)
   is accepted, returns the 60-second history snapshot, and then never sends
   another update. See `feeds.subscription()` and `TestSubscription`.
2. **Subscribe to exactly one topic.** Adding a second subscription — even a
   filtered `crypto_prices` one for spot — breaks the Chainlink stream the same way.

Because of this the feed carries a **watchdog**: if no update arrives for 10
seconds it reconnects, and `Session` logs the series as corrupt if it sees
implausible 1-second jumps.

## Known limitations

- **The spot price from `crypto_prices` is no longer subscribed** (see above), so
  `spot` in the tick log is usually `null`. The model does not need it: it works
  off the resolution feed only.
- **Book data is polled at 4Hz over REST**, not streamed. Fine for the paper
  path; if you go live, move to the CLOB websocket for lower latency.
- **`σ_dV` is estimated from the last ~2 minutes**, so a regime change in
  volatility hits the model before it adapts.
- **The reward is small and fragile.** Other bots are watching the same feed.
- **Not battle-tested at size.** Treat position limits as real.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

40 tests covering the model derivation, the fee table, Kelly, book walking,
feed routing and settlement lookups. Three real bugs were caught by these tests
during development: an API filter that silently returned the wrong market, a
feed that interleaved two instruments, and a socket that froze without erroring.

## Disclaimer

Prediction markets are gambling. This software can lose money quickly and is
provided with no warranty. You are responsible for your own funds, for complying
with Polymarket's terms and the laws where you live, and for any tax owed. If you
cannot afford to lose the money, do not run it live.

## License

MIT. See [LICENSE](LICENSE).
