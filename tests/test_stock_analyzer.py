"""
Unit tests for stock_analyzer.py

Uses unittest.mock to avoid real network calls to yfinance.
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import stock_analyzer as sa


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_info(**kwargs) -> dict:
    """Build a minimal yfinance info dict with sensible defaults."""
    defaults = {
        "longName": "Acme Corp",
        "shortName": "Acme",
        "sector": "Technology",
        "currentPrice": 150.0,
        "marketCap": 2_000_000_000,
        "revenueGrowth": 0.25,
        "earningsGrowth": 0.18,
        "totalRevenue": 500_000_000,
        "grossMargins": 0.55,
        "operatingMargins": 0.20,
        "profitMargins": 0.15,
        "trailingPE": 30.0,
        "forwardPE": 25.0,
        "priceToBook": 4.5,
        "enterpriseToEbitda": 20.0,
        "enterpriseToRevenue": 6.0,
        "priceToSalesTrailing12Months": 5.5,
        "dividendYield": 0.01,
        "beta": 1.3,
        "fiftyTwoWeekHigh": 200.0,
        "fiftyTwoWeekLow": 100.0,
        "researchAndDevelopmentExpense": 75_000_000,
    }
    defaults.update(kwargs)
    return defaults


def _mock_ticker(info: dict) -> MagicMock:
    """Return a mock yf.Ticker whose .info is the given dict."""
    mock = MagicMock()
    mock.info = info
    return mock


# ---------------------------------------------------------------------------
# resolve_tickers
# ---------------------------------------------------------------------------

class TestResolveTickers(unittest.TestCase):

    def test_known_industry_expands(self):
        tickers = sa.resolve_tickers("technology")
        self.assertIn("AAPL", tickers)
        self.assertIn("MSFT", tickers)

    def test_direct_ticker_passes_through(self):
        tickers = sa.resolve_tickers("TSLA")
        self.assertEqual(tickers, ["TSLA"])

    def test_mixed_input(self):
        tickers = sa.resolve_tickers("AAPL, semiconductor")
        self.assertIn("AAPL", tickers)
        self.assertIn("NVDA", tickers)

    def test_deduplication(self):
        # "technology" includes AAPL, providing AAPL again should not duplicate
        tickers = sa.resolve_tickers("technology, AAPL")
        self.assertEqual(tickers.count("AAPL"), 1)

    def test_empty_input_returns_empty(self):
        tickers = sa.resolve_tickers("")
        self.assertEqual(tickers, [])

    def test_case_insensitive_industry(self):
        # Industry lookup is case-insensitive, so both should resolve the same tickers
        tickers_lower = sa.resolve_tickers("biotech")
        tickers_upper = sa.resolve_tickers("BIOTECH")
        self.assertEqual(tickers_lower, tickers_upper)
        self.assertIn("AMGN", tickers_lower)

    def test_unknown_token_becomes_ticker(self):
        tickers = sa.resolve_tickers("XYZ123")
        self.assertEqual(tickers, ["XYZ123"])


# ---------------------------------------------------------------------------
# _fmt helpers
# ---------------------------------------------------------------------------

class TestFormatHelpers(unittest.TestCase):

    def test_pct_none(self):
        self.assertEqual(sa._pct(None), "N/A")

    def test_pct_value(self):
        self.assertEqual(sa._pct(0.25), "25.00%")

    def test_fmt_none(self):
        self.assertEqual(sa._fmt(None), "N/A")

    def test_fmt_value(self):
        self.assertEqual(sa._fmt(3.14159, 2), "3.14")

    def test_fmt_large_trillion(self):
        result = sa._fmt_large(2_500_000_000_000)
        self.assertIn("T", result)

    def test_fmt_large_billion(self):
        result = sa._fmt_large(3_200_000_000)
        self.assertIn("B", result)

    def test_fmt_large_million(self):
        result = sa._fmt_large(450_000_000)
        self.assertIn("M", result)

    def test_fmt_large_none(self):
        self.assertEqual(sa._fmt_large(None), "N/A")


# ---------------------------------------------------------------------------
# _disruption_label
# ---------------------------------------------------------------------------

class TestDisruptionLabel(unittest.TestCase):

    def test_very_high(self):
        self.assertEqual(sa._disruption_label(80), "Very High")

    def test_high(self):
        self.assertEqual(sa._disruption_label(60), "High")

    def test_moderate(self):
        self.assertEqual(sa._disruption_label(40), "Moderate")

    def test_low(self):
        self.assertEqual(sa._disruption_label(20), "Low")

    def test_very_low(self):
        self.assertEqual(sa._disruption_label(5), "Very Low")

    def test_boundary_75(self):
        self.assertEqual(sa._disruption_label(75), "Very High")

    def test_boundary_55(self):
        self.assertEqual(sa._disruption_label(55), "High")


# ---------------------------------------------------------------------------
# _compute_disruption_score
# ---------------------------------------------------------------------------

class TestComputeDisruptionScore(unittest.TestCase):

    def _run(self, info_extra=None, rg_extra=None):
        info = _make_info(**(info_extra or {}))
        rg = {
            "revenue_growth_yoy": info.get("revenueGrowth"),
            "total_revenue": info.get("totalRevenue"),
            "gross_margin": info.get("grossMargins"),
        }
        if rg_extra:
            rg.update(rg_extra)
        return sa._compute_disruption_score(info, rg)

    def test_score_in_range(self):
        result = self._run()
        self.assertGreaterEqual(result["score"], 0)
        self.assertLessEqual(result["score"], 100)

    def test_high_growth_gives_high_score(self):
        result = self._run({"revenueGrowth": 0.60})
        self.assertGreaterEqual(result["score"], 40)

    def test_negative_growth_penalizes(self):
        result_pos = self._run({"revenueGrowth": 0.40})
        result_neg = self._run({"revenueGrowth": -0.10})
        self.assertGreater(result_pos["score"], result_neg["score"])

    def test_tech_sector_boost(self):
        result_tech = self._run({"sector": "Technology"})
        result_other = self._run({"sector": "Utilities"})
        self.assertGreater(result_tech["score"], result_other["score"])

    def test_high_rd_intensity_adds_points(self):
        # R&D = 40% of revenue → max R&D score
        result = self._run({
            "totalRevenue": 100_000_000,
            "researchAndDevelopmentExpense": 40_000_000,
        })
        self.assertGreaterEqual(result["score"], 20)  # at least 20 pts from R&D

    def test_no_rd_data_tech_partial(self):
        """Technology sector without R&D data gets partial credit."""
        info = _make_info(sector="Technology")
        info.pop("researchAndDevelopmentExpense", None)
        rg = {"revenue_growth_yoy": 0.20, "total_revenue": None, "gross_margin": 0.55}
        result = sa._compute_disruption_score(info, rg)
        reasoning = " ".join(result["reasoning"])
        self.assertIn("R&D data unavailable but sector is R&D-intensive", reasoning)

    def test_label_present(self):
        result = self._run()
        self.assertIn(result["label"], ["Very High", "High", "Moderate", "Low", "Very Low"])

    def test_reasoning_list_not_empty(self):
        result = self._run()
        self.assertTrue(len(result["reasoning"]) > 0)


# ---------------------------------------------------------------------------
# analyze_ticker (mocked yfinance)
# ---------------------------------------------------------------------------

class TestAnalyzeTicker(unittest.TestCase):

    @patch("stock_analyzer.yf.Ticker")
    def test_successful_analysis(self, mock_ticker_cls):
        mock_ticker_cls.return_value = _mock_ticker(_make_info())
        result = sa.analyze_ticker("ACME")
        self.assertIsNone(result["error"])
        self.assertEqual(result["ticker"], "ACME")
        self.assertEqual(result["name"], "Acme Corp")
        self.assertIn("revenue_growth_yoy", result["revenue_growth"])
        self.assertIn("market_cap", result["valuation"])
        self.assertIn("score", result["disruption"])

    @patch("stock_analyzer.yf.Ticker")
    def test_empty_info_triggers_error(self, mock_ticker_cls):
        mock_ticker_cls.return_value = _mock_ticker({})
        result = sa.analyze_ticker("INVALID")
        self.assertIsNotNone(result["error"])

    @patch("stock_analyzer.yf.Ticker")
    def test_exception_captured(self, mock_ticker_cls):
        mock_ticker_cls.side_effect = RuntimeError("network error")
        result = sa.analyze_ticker("ERR")
        self.assertIsNotNone(result["error"])
        self.assertIn("network error", result["error"])

    @patch("stock_analyzer.yf.Ticker")
    def test_valuation_fields_populated(self, mock_ticker_cls):
        mock_ticker_cls.return_value = _mock_ticker(_make_info())
        result = sa.analyze_ticker("ACME")
        val = result["valuation"]
        self.assertEqual(val["market_cap"], 2_000_000_000)
        self.assertEqual(val["pe_ratio"], 30.0)
        self.assertEqual(val["forward_pe"], 25.0)

    @patch("stock_analyzer.yf.Ticker")
    def test_revenue_growth_fields_populated(self, mock_ticker_cls):
        mock_ticker_cls.return_value = _mock_ticker(_make_info())
        result = sa.analyze_ticker("ACME")
        rg = result["revenue_growth"]
        self.assertEqual(rg["revenue_growth_yoy"], 0.25)
        self.assertEqual(rg["gross_margin"], 0.55)


# ---------------------------------------------------------------------------
# generate_report
# ---------------------------------------------------------------------------

class TestGenerateReport(unittest.TestCase):

    def _make_result(self, ticker="ACME", error=None):
        return {
            "ticker": ticker,
            "name": "Acme Corp",
            "sector": "Technology",
            "error": error,
            "revenue_growth": {
                "revenue_growth_yoy": 0.25,
                "earnings_growth_yoy": 0.18,
                "total_revenue": 500_000_000,
                "gross_margin": 0.55,
                "operating_margin": 0.20,
                "net_margin": 0.15,
            },
            "valuation": {
                "market_cap": 2_000_000_000,
                "current_price": 150.0,
                "pe_ratio": 30.0,
                "forward_pe": 25.0,
                "pb_ratio": 4.5,
                "ev_to_ebitda": 20.0,
                "ev_to_revenue": 6.0,
                "price_to_sales": 5.5,
                "dividend_yield": 0.01,
                "beta": 1.3,
                "52w_high": 200.0,
                "52w_low": 100.0,
            },
            "disruption": {
                "score": 72,
                "label": "High",
                "reasoning": ["Revenue growth 25.00% → 24/40 pts"],
            },
        }

    def test_report_contains_ticker(self):
        report = sa.generate_report([self._make_result()], "Test analysis")
        self.assertIn("ACME", report)

    def test_report_contains_description(self):
        report = sa.generate_report([self._make_result()], "Looking for tech disruptors")
        self.assertIn("Looking for tech disruptors", report)

    def test_report_contains_sections(self):
        report = sa.generate_report([self._make_result()], "")
        self.assertIn("Revenue Growth", report)
        self.assertIn("Valuation", report)
        self.assertIn("Market Disruption", report)

    def test_error_result_shown_in_report(self):
        report = sa.generate_report([self._make_result(error="No data found")], "")
        self.assertIn("No data found", report)

    def test_empty_description_no_crash(self):
        report = sa.generate_report([self._make_result()], "")
        self.assertIsInstance(report, str)

    def test_multiple_companies(self):
        results = [self._make_result("ACME"), self._make_result("BETA")]
        report = sa.generate_report(results, "multi-company test")
        self.assertIn("ACME", report)
        self.assertIn("BETA", report)


if __name__ == "__main__":
    unittest.main()
