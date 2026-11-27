"""Tests for market discovery and settlement lookups.

These guard against the most expensive bug class in the bot: settling positions
against the wrong market. The Gamma API silently ignores unknown filters and
returns arbitrary rows, so every lookup must verify the slug it got back.
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from unittest.mock import patch

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot import markets

SLUG = "btc-updown-5m-1795713300"


class FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class TestDiscover(unittest.TestCase):
    def _market_row(self, slug=SLUG, closed=False):
        return {
            "slug": slug,
            "conditionId": "0xabc",
            "question": "Bitcoin Up or Down",
            "outcomes": json.dumps(["Up", "Down"]),
            "clobTokenIds": json.dumps(["111", "222"]),
            "closed": closed,
            "acceptingOrders": True,
            "orderPriceMinTickSize": 0.01,
            "orderMinSize": 5,
            "takerBaseFee": 1000,
        }

    def test_outcome_to_token_mapping(self):
        with patch.object(markets._session, "get", return_value=FakeResp([self._market_row()])):
            m = markets.discover(1795713300)
        self.assertIsNotNone(m)
        self.assertEqual(m.up_token, "111")
        self.assertEqual(m.down_token, "222")
        self.assertEqual(m.slug, SLUG)

    def test_rejects_unrelated_market(self):
        # What the API actually does when a filter is not supported.
        rows = [self._market_row(slug="xi-jinping-out-before-2027")]
        with patch.object(markets._session, "get", return_value=FakeResp(rows)):
            self.assertIsNone(markets.discover(1795713300))

    def test_missing_outcomes_returns_none(self):
        row = self._market_row()
        row["outcomes"] = json.dumps(["Yes", "No"])
        with patch.object(markets._session, "get", return_value=FakeResp([row])):
            self.assertIsNone(markets.discover(1795713300))

    def test_network_failure_returns_none(self):
        with patch.object(markets._session, "get", side_effect=requests.ConnectionError("boom")):
            self.assertIsNone(markets.discover(1795713300))


class TestResolution(unittest.TestCase):
    def closed_row(self, slug=SLUG, prices=("0", "1"), closed=True):
        return {
            "slug": slug,
            "closed": closed,
            "outcomes": json.dumps(["Up", "Down"]),
            "outcomePrices": json.dumps(list(prices)),
        }

    def test_down_winner(self):
        with patch.object(markets._session, "get", return_value=FakeResp([self.closed_row()])):
            winner, prices = markets.fetch_resolution(SLUG)
        self.assertEqual(winner, "Down")
        self.assertEqual(prices, [0.0, 1.0])

    def test_up_winner(self):
        row = self.closed_row(prices=("1", "0"))
        with patch.object(markets._session, "get", return_value=FakeResp([row])):
            winner, _ = markets.fetch_resolution(SLUG)
        self.assertEqual(winner, "Up")

    def test_still_open_returns_none(self):
        row = self.closed_row(prices=("0.52", "0.48"), closed=False)
        with patch.object(markets._session, "get", return_value=FakeResp([row])):
            winner, prices = markets.fetch_resolution(SLUG)
        self.assertIsNone(winner)
        self.assertEqual(prices, [0.52, 0.48])

    def test_ignores_row_with_wrong_slug(self):
        row = self.closed_row(slug="some-other-market")
        with patch.object(markets._session, "get", return_value=FakeResp([row])):
            winner, _ = markets.fetch_resolution(SLUG)
        self.assertIsNone(winner)

    def test_no_rows(self):
        with patch.object(markets._session, "get", return_value=FakeResp([])):
            winner, prices = markets.fetch_resolution(SLUG)
        self.assertIsNone(winner)
        self.assertEqual(prices, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
