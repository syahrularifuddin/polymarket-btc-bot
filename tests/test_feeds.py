"""Tests for feed message routing.

The resolution series must contain the Chainlink btc/usd stream and nothing else.
Both RTDS topics multiplex several instruments, so this is the highest-risk bug
class in the whole bot: a stray Binance print silently corrupts every forecast.
"""
from __future__ import annotations

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot.feeds import RtdsFeed, _parse_book, subscription


class TestFeedRouting(unittest.TestCase):
    def setUp(self):
        self.f = RtdsFeed(symbol="btc/usd")
        self.now = int(time.time()) * 1000

    def snap(self, symbol, value, ts=None):
        ts = ts or self.now - 2000
        self.f._handle({"topic": "crypto_prices", "payload": {
            "symbol": symbol, "data": [{"timestamp": ts, "value": value}]}})

    def live(self, topic, symbol, value, ts=None):
        ts = ts or self.now - 1000
        self.f._handle({"topic": topic, "payload": {
            "symbol": symbol, "timestamp": ts, "value": value}})

    def test_only_chainlink_btc_enters_series(self):
        self.snap("btcusdt", 60000.0)
        self.snap("btc/usd", 60100.0)
        self.live("crypto_prices_chainlink", "btc/usd", 60101.0)
        self.live("crypto_prices_chainlink", "eth/usd", 3000.0)
        self.live("crypto_prices", "btcusdt", 60500.0)
        self.assertEqual(self.f.series._v, [60100.0, 60101.0])

    def test_spot_tracked_separately(self):
        self.live("crypto_prices", "btcusdt", 60500.0)
        self.assertEqual(self.f.spot, 60500.0)
        self.assertEqual(len(self.f.series), 0)

    def test_spot_snapshot_seeds_spot_only(self):
        self.snap("btcusdt", 59999.0)
        self.assertEqual(self.f.spot, 59999.0)
        self.assertEqual(len(self.f.series), 0)

    def test_out_of_order_ignored(self):
        self.live("crypto_prices_chainlink", "btc/usd", 100.0, ts=self.now)
        self.live("crypto_prices_chainlink", "btc/usd", 90.0, ts=self.now - 5000)
        self.assertEqual(self.f.series._v, [100.0])

    def test_sanity_flags_interleaved_series(self):
        f = RtdsFeed()
        base = self.now
        for i in range(60):
            # alternating 60000/61000 is what a mixed feed looked like
            f.series.add(base + i * 1000, 60000.0 if i % 2 else 61000.0)
        self.assertIsNotNone(f.sanity())

    def test_sanity_clean_series(self):
        f = RtdsFeed()
        for i in range(60):
            f.series.add(self.now + i * 1000, 60000.0 + i)
        self.assertIsNone(f.sanity())


class TestSubscription(unittest.TestCase):
    def test_filter_json_is_compact(self):
        # A space in the filter JSON makes the server silently stop streaming.
        sub = subscription("btc/usd")
        filters = sub["subscriptions"][0]["filters"]
        self.assertEqual(filters, '{"symbol":"btc/usd"}')
        self.assertNotIn(" ", filters)

    def test_single_topic_only(self):
        # More than one subscription also results in a silent stream.
        self.assertEqual(len(subscription("btc/usd")["subscriptions"]), 1)
        self.assertEqual(subscription("btc/usd")["action"], "subscribe")


class TestBookParsing(unittest.TestCase):
    def test_sorted_and_floats(self):
        book = _parse_book("t", {
            "bids": [{"price": "0.4", "size": "5"}, {"price": "0.45", "size": "2"}],
            "asks": [{"price": "0.6", "size": "3"}, {"price": "0.55", "size": "9"}],
        })
        self.assertEqual(book.best_bid, 0.45)
        self.assertEqual(book.best_ask, 0.55)
        self.assertEqual(book.ask_depth(0.55), 9.0)

    def test_bad_levels_skipped(self):
        book = _parse_book("t", {"bids": [{"price": None}], "asks": []})
        self.assertEqual(book.bids, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
