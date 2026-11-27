"""Unit tests for the resolution model and its economics.

Run: .venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import math
import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot import markets
from bot.feeds import Book
from bot.model import (
    Series,
    edge_per_share,
    forecast,
    kelly_fraction,
    norm_cdf,
    taker_fee,
)


BASE = 1_795_713_000  # epoch seconds, realistic for these markets


def build_series(values: list[float], start: int = BASE) -> Series:
    s = Series()
    for i, v in enumerate(values):
        s.add((start + i) * 1000, v)
    return s


class TestWindowMath(unittest.TestCase):
    def test_alignment(self):
        self.assertEqual(markets.window_start(1795713000), 1795713000)
        self.assertEqual(markets.window_start(1795713001), 1795713000)
        self.assertEqual(markets.window_start(1795713299), 1795713000)
        self.assertEqual(markets.window_start(1795713300), 1795713300)
        start, end = markets.window_bounds(1795713299)
        self.assertEqual(end - start, 300)


class TestNormCdf(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(norm_cdf(0.0), 0.5, places=9)
        self.assertAlmostEqual(norm_cdf(1.96), 0.9750, places=4)
        self.assertAlmostEqual(norm_cdf(-1.96), 0.0250, places=4)
        self.assertAlmostEqual(norm_cdf(3.0), 0.99865, places=5)

    def test_symmetry(self):
        for x in (0.1, 0.7, 2.5):
            self.assertAlmostEqual(norm_cdf(x) + norm_cdf(-x), 1.0, places=9)


class TestFee(unittest.TestCase):
    """Match Polymarket's published BTC 5m fee table (100 shares)."""

    def test_table(self):
        cases = {
            0.01: 0.05,
            0.10: 0.45,
            0.20: 0.80,
            0.30: 1.05,
            0.40: 1.20,
            0.50: 1.25,
            0.60: 1.20,
            0.70: 1.05,
            0.65: 1.14,
            0.75: 0.94,
        }
        for price, expected in cases.items():
            fee = taker_fee(price, 0.05) * 100
            self.assertAlmostEqual(fee, expected, delta=0.006, msg=f"price={price}")

    def test_symmetric(self):
        for p in (0.05, 0.25, 0.45):
            self.assertAlmostEqual(taker_fee(p), taker_fee(1 - p), places=12)

    def test_zero_for_makers(self):
        self.assertEqual(taker_fee(0.5, 0.0), 0.0)


class TestKelly(unittest.TestCase):
    def test_fair_price_is_zero(self):
        for p in (0.2, 0.5, 0.8):
            self.assertAlmostEqual(kelly_fraction(p, p), 0.0, places=12)

    def test_certainty(self):
        self.assertAlmostEqual(kelly_fraction(1.0, 0.5), 1.0, places=9)

    def test_positive_edge(self):
        self.assertGreater(kelly_fraction(0.6, 0.5), 0.0)
        self.assertLess(kelly_fraction(0.4, 0.5), 0.0)

    def test_edge_after_fee(self):
        # 60% true prob at 50c is +10c gross, but the 1.25c taker fee bites.
        self.assertAlmostEqual(edge_per_share(0.60, 0.50), 0.10 - 0.0125, places=9)
        self.assertLess(edge_per_share(0.51, 0.50), 0.0)  # <1.25c edge is eaten by fees


class TestSeries(unittest.TestCase):
    def test_add_dedupe_and_lookup(self):
        s = build_series([100.0, 101.0, 102.0])
        self.assertEqual(len(s), 3)
        self.assertAlmostEqual(s.at(BASE + 1), 101.0)
        self.assertIsNone(s.at(BASE + 10_000))

    def test_repeated_timestamp_keeps_latest(self):
        s = Series()
        s.add(BASE * 1000, 100.0)
        s.add(BASE * 1000 + 500, 100.5)   # same second, later print
        s.add((BASE + 1) * 1000, 101.0)
        self.assertEqual(len(s), 2)
        self.assertAlmostEqual(s.at(BASE), 100.5)

    def test_vol_positive(self):
        vals = [100 + 0.5 * (i % 5) for i in range(60)]
        s = build_series(vals)
        self.assertGreater(s.vol_per_sec(60), 0.0)


class TestForecast(unittest.TestCase):
    def test_at_deadline_is_decided(self):
        # Feed 50 USD above the price to beat, zero seconds left: certain Up.
        s = build_series([100.0] * 70 + [150.0])
        end = BASE + 70
        fc = forecast(s, 100.0, end, end, twap_window=60)
        self.assertIsNotNone(fc)
        self.assertAlmostEqual(fc.seconds_left, 0.0)
        self.assertGreater(fc.fair_prob_up, 0.99)

    def test_deadline_down(self):
        s = build_series([100.0] * 70 + [50.0])
        end = BASE + 70
        fc = forecast(s, 100.0, end, end, twap_window=60)
        self.assertLess(fc.fair_prob_up, 0.01)

    def test_monotone_in_feed(self):
        base = [100.0] * 70
        end = BASE + 70
        probs = []
        for bump in (-20, -5, 0, 5, 20):
            s = build_series(base + [100.0 + bump])
            fc = forecast(s, 100.0, end, end, twap_window=60)
            probs.append(fc.fair_prob_up)
        self.assertEqual(probs, sorted(probs))

    def test_uncertainty_grows_as_time_remains(self):
        # Same feed, more time left => probability pulled toward the middle.
        # Feed is above the price to beat, so P(Up) > 0.5 either way; with more
        # time left the model must be less certain (closer to 0.5).
        s = build_series([100.0] * 60 + [104.0] * 10)
        now = BASE + 69
        fc_far = forecast(s, 100.0, now + 30, now, twap_window=60)
        fc_near = forecast(s, 100.0, now + 1, now, twap_window=60)
        self.assertGreater(fc_near.fair_prob_up, fc_far.fair_prob_up)
        self.assertGreater(fc_far.threshold_sd, 0.0)
        self.assertLess(fc_far.fair_prob_up, 0.99)

    def test_variance_scales_with_r_cubed(self):
        s = build_series([100.0 + (i % 3) for i in range(80)])
        now = BASE + 79
        sds = []
        for r in (10, 20, 40):
            fc = forecast(s, 100.0, now + r, now, twap_window=60)
            sds.append(fc.threshold_sd)
        # sd ~ r^1.5
        self.assertAlmostEqual(sds[1] / sds[0], 2 ** 1.5, places=1)
        self.assertAlmostEqual(sds[2] / sds[0], 4 ** 1.5, places=1)

    def test_probability_bounds(self):
        s = build_series([100.0] * 70 + [10_000.0])
        fc = forecast(s, 100.0, BASE + 70, BASE + 70, twap_window=60)
        self.assertLessEqual(fc.fair_prob_up, 0.995)
        self.assertGreaterEqual(fc.fair_prob_up, 0.005)

    def test_needs_history(self):
        s = Series()
        s.add(BASE * 1000, 100.0)
        self.assertIsNone(forecast(s, 100.0, BASE + 300, BASE))


class TestBook(unittest.TestCase):
    def test_cost_walk(self):
        b = Book(token_id="t", asks=[(0.50, 10), (0.51, 20), (0.60, 100)])
        cost, filled = b.cost_to_buy(25)
        self.assertAlmostEqual(filled, 25)
        self.assertAlmostEqual(cost, 10 * 0.50 + 15 * 0.51)

    def test_limit_respected(self):
        b = Book(token_id="t", asks=[(0.50, 10), (0.55, 20)])
        cost, filled = b.cost_to_buy(100, limit=0.50)
        self.assertAlmostEqual(filled, 10)
        self.assertAlmostEqual(cost, 5.0)

    def test_empty_book(self):
        self.assertEqual(Book(token_id="t").cost_to_buy(10), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
