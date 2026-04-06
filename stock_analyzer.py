"""
Stock Analyzer - Collect and analyze stock data for given industries or companies.

Prompts the user for industries or company names, then analyzes each company based on:
  - Revenue Growth
  - Valuation (P/E, P/B, EV/EBITDA, Market Cap)
  - Market Disruption Capabilities (R&D spending, growth rate, margins, sector)
"""

from __future__ import annotations

import sys
from typing import Optional

try:
    import yfinance as yf
    from tabulate import tabulate
except ImportError as exc:  # pragma: no cover
    sys.exit(
        f"Missing dependency: {exc}. "
        "Install required packages with: pip install -r requirements.txt"
    )

# ---------------------------------------------------------------------------
# Industry → representative ticker mapping
# Users can type an industry name and the app resolves well-known tickers.
# ---------------------------------------------------------------------------
INDUSTRY_TICKERS: dict[str, list[str]] = {
    "technology": ["AAPL", "MSFT", "GOOGL", "META", "NVDA"],
    "tech": ["AAPL", "MSFT", "GOOGL", "META", "NVDA"],
    "software": ["MSFT", "ORCL", "CRM", "ADBE", "NOW"],
    "semiconductor": ["NVDA", "AMD", "INTC", "QCOM", "AVGO"],
    "chips": ["NVDA", "AMD", "INTC", "QCOM", "AVGO"],
    "electric vehicles": ["TSLA", "RIVN", "NIO", "LCID", "GM"],
    "ev": ["TSLA", "RIVN", "NIO", "LCID", "GM"],
    "healthcare": ["JNJ", "UNH", "PFE", "MRK", "ABT"],
    "pharma": ["PFE", "MRK", "LLY", "ABBV", "BMY"],
    "biotech": ["AMGN", "GILD", "BIIB", "REGN", "VRTX"],
    "finance": ["JPM", "BAC", "GS", "MS", "WFC"],
    "fintech": ["SQ", "PYPL", "SOFI", "NU", "AFRM"],
    "energy": ["XOM", "CVX", "COP", "SLB", "EOG"],
    "renewable energy": ["ENPH", "FSLR", "NEE", "SEDG", "RUN"],
    "retail": ["AMZN", "WMT", "TGT", "COST", "HD"],
    "e-commerce": ["AMZN", "SHOP", "ETSY", "EBAY", "BABA"],
    "streaming": ["NFLX", "DIS", "PARA", "WBD", "ROKU"],
    "cloud": ["AMZN", "MSFT", "GOOGL", "CRM", "SNOW"],
    "ai": ["NVDA", "MSFT", "GOOGL", "META", "IBM"],
    "artificial intelligence": ["NVDA", "MSFT", "GOOGL", "META", "IBM"],
    "aerospace": ["BA", "LMT", "NOC", "RTX", "GD"],
    "space": ["SPCE", "RKT", "ASTR", "BA", "LMT"],
    "consumer": ["PG", "KO", "PEP", "MDLZ", "CL"],
    "food": ["MCD", "SBUX", "YUM", "CMG", "DPZ"],
    "telecom": ["T", "VZ", "TMUS", "DISH", "LUMN"],
    "real estate": ["AMT", "PLD", "EQIX", "SPG", "CCI"],
    "gaming": ["ATVI", "EA", "TTWO", "RBLX", "U"],
    "social media": ["META", "SNAP", "PINS", "TWTR", "RDDT"],
    "cybersecurity": ["CRWD", "ZS", "PANW", "FTNT", "S"],
    "transportation": ["UPS", "FDX", "UBER", "LYFT", "DASH"],
}

# Sectors considered inherently high-disruption
HIGH_DISRUPTION_SECTORS = {
    "Technology",
    "Healthcare",
    "Consumer Cyclical",
    "Communication Services",
    "Energy",  # renewables sub-sector
}


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def _safe_get(info: dict, key: str, default=None):
    """Return info[key] if it exists and is not None, else default."""
    val = info.get(key)
    return val if val is not None else default


def _pct(value: Optional[float]) -> str:
    """Format a float ratio as a percentage string."""
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _fmt(value: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    """Format a float with optional suffix."""
    if value is None:
        return "N/A"
    return f"{value:,.{decimals}f}{suffix}"


def _fmt_large(value: Optional[float]) -> str:
    """Format large numbers (billions / millions)."""
    if value is None:
        return "N/A"
    if abs(value) >= 1e12:
        return f"${value / 1e12:.2f}T"
    if abs(value) >= 1e9:
        return f"${value / 1e9:.2f}B"
    if abs(value) >= 1e6:
        return f"${value / 1e6:.2f}M"
    return f"${value:,.0f}"


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------


def analyze_ticker(ticker_symbol: str) -> dict:
    """
    Fetch and analyze a single ticker.

    Returns a dictionary with:
      - ticker
      - name
      - sector
      - revenue_growth  (dict with metrics)
      - valuation       (dict with metrics)
      - disruption      (dict with score and reasoning)
      - error           (str or None)
    """
    result: dict = {
        "ticker": ticker_symbol.upper(),
        "name": ticker_symbol.upper(),
        "sector": "N/A",
        "revenue_growth": {},
        "valuation": {},
        "disruption": {},
        "error": None,
    }

    try:
        stock = yf.Ticker(ticker_symbol)
        info = stock.info or {}

        if not info or info.get("regularMarketPrice") is None and info.get("currentPrice") is None:
            # Try to detect completely invalid ticker
            if not info.get("longName") and not info.get("shortName"):
                result["error"] = f"No data found for ticker '{ticker_symbol}'"
                return result

        result["name"] = _safe_get(info, "longName") or _safe_get(info, "shortName") or ticker_symbol.upper()
        result["sector"] = _safe_get(info, "sector", "N/A")

        # ---- Revenue Growth ------------------------------------------------
        revenue_growth = _safe_get(info, "revenueGrowth")
        quarterly_revenue_growth = _safe_get(info, "revenueGrowth")  # annual YoY from info
        total_revenue = _safe_get(info, "totalRevenue")
        gross_margins = _safe_get(info, "grossMargins")
        operating_margins = _safe_get(info, "operatingMargins")
        profit_margins = _safe_get(info, "profitMargins")
        earnings_growth = _safe_get(info, "earningsGrowth")

        result["revenue_growth"] = {
            "revenue_growth_yoy": revenue_growth,
            "earnings_growth_yoy": earnings_growth,
            "total_revenue": total_revenue,
            "gross_margin": gross_margins,
            "operating_margin": operating_margins,
            "net_margin": profit_margins,
        }

        # ---- Valuation -----------------------------------------------------
        market_cap = _safe_get(info, "marketCap")
        pe_ratio = _safe_get(info, "trailingPE")
        forward_pe = _safe_get(info, "forwardPE")
        pb_ratio = _safe_get(info, "priceToBook")
        ev_to_ebitda = _safe_get(info, "enterpriseToEbitda")
        ev_to_revenue = _safe_get(info, "enterpriseToRevenue")
        price_to_sales = _safe_get(info, "priceToSalesTrailing12Months")
        dividend_yield = _safe_get(info, "dividendYield")
        beta = _safe_get(info, "beta")
        fifty_two_week_high = _safe_get(info, "fiftyTwoWeekHigh")
        fifty_two_week_low = _safe_get(info, "fiftyTwoWeekLow")
        current_price = _safe_get(info, "currentPrice") or _safe_get(info, "regularMarketPrice")

        result["valuation"] = {
            "market_cap": market_cap,
            "current_price": current_price,
            "pe_ratio": pe_ratio,
            "forward_pe": forward_pe,
            "pb_ratio": pb_ratio,
            "ev_to_ebitda": ev_to_ebitda,
            "ev_to_revenue": ev_to_revenue,
            "price_to_sales": price_to_sales,
            "dividend_yield": dividend_yield,
            "beta": beta,
            "52w_high": fifty_two_week_high,
            "52w_low": fifty_two_week_low,
        }

        # ---- Market Disruption Capabilities --------------------------------
        result["disruption"] = _compute_disruption_score(info, result["revenue_growth"])

    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)

    return result


def _compute_disruption_score(info: dict, revenue_data: dict) -> dict:
    """
    Compute a market disruption score (0–100) and provide reasoning.

    Factors:
      1. Revenue growth (40 pts): higher growth → more disruptive
      2. R&D intensity (20 pts): higher R&D as % of revenue → more innovative
      3. Gross margin (20 pts): high margin indicates pricing power / moat
      4. Sector classification (10 pts): tech/healthcare/etc. get a boost
      5. Beta / volatility (10 pts): high-beta companies often disrupt markets
    """
    score = 0
    reasoning: list[str] = []

    # 1. Revenue growth (up to 40 pts)
    rg = revenue_data.get("revenue_growth_yoy")
    if rg is not None:
        if rg >= 0.50:
            pts = 40
        elif rg >= 0.30:
            pts = 32
        elif rg >= 0.20:
            pts = 24
        elif rg >= 0.10:
            pts = 16
        elif rg >= 0.0:
            pts = 8
        else:
            pts = 0
        score += pts
        reasoning.append(f"Revenue growth YoY {_pct(rg)} → {pts}/40 pts")
    else:
        reasoning.append("Revenue growth data unavailable → 0/40 pts")

    # 2. R&D intensity (up to 20 pts)
    rd_exp = _safe_get(info, "researchAndDevelopmentExpense") or _safe_get(
        info, "researchDevelopment"
    )
    total_revenue = revenue_data.get("total_revenue")
    if rd_exp and total_revenue and total_revenue > 0:
        rd_ratio = rd_exp / total_revenue
        if rd_ratio >= 0.20:
            pts = 20
        elif rd_ratio >= 0.10:
            pts = 14
        elif rd_ratio >= 0.05:
            pts = 8
        else:
            pts = 4
        score += pts
        reasoning.append(f"R&D intensity {_pct(rd_ratio)} → {pts}/20 pts")
    else:
        # No R&D data; give partial credit if sector is R&D heavy
        sector = _safe_get(info, "sector", "")
        if sector in ("Technology", "Healthcare"):
            score += 10
            reasoning.append("R&D data unavailable but sector is R&D-intensive → 10/20 pts")
        else:
            reasoning.append("R&D data unavailable → 0/20 pts")

    # 3. Gross margin (up to 20 pts)
    gm = revenue_data.get("gross_margin")
    if gm is not None:
        if gm >= 0.60:
            pts = 20
        elif gm >= 0.40:
            pts = 14
        elif gm >= 0.20:
            pts = 8
        else:
            pts = 4
        score += pts
        reasoning.append(f"Gross margin {_pct(gm)} → {pts}/20 pts")
    else:
        reasoning.append("Gross margin data unavailable → 0/20 pts")

    # 4. Sector boost (up to 10 pts)
    sector = _safe_get(info, "sector", "")
    if sector in HIGH_DISRUPTION_SECTORS:
        score += 10
        reasoning.append(f"High-disruption sector ({sector}) → 10/10 pts")
    else:
        reasoning.append(f"Sector ({sector or 'N/A'}) → 0/10 pts")

    # 5. Beta / volatility (up to 10 pts)
    beta = _safe_get(info, "beta")
    if beta is not None:
        if beta >= 1.5:
            pts = 10
        elif beta >= 1.2:
            pts = 7
        elif beta >= 1.0:
            pts = 4
        else:
            pts = 2
        score += pts
        reasoning.append(f"Beta {_fmt(beta)} → {pts}/10 pts")
    else:
        reasoning.append("Beta data unavailable → 0/10 pts")

    label = _disruption_label(score)
    return {"score": score, "label": label, "reasoning": reasoning}


def _disruption_label(score: int) -> str:
    if score >= 75:
        return "Very High"
    if score >= 55:
        return "High"
    if score >= 35:
        return "Moderate"
    if score >= 15:
        return "Low"
    return "Very Low"


# ---------------------------------------------------------------------------
# User input & ticker resolution
# ---------------------------------------------------------------------------


def resolve_tickers(user_input: str) -> list[str]:
    """
    Given a comma-separated string of industries or company names / tickers,
    return a deduplicated list of ticker symbols to analyze.
    """
    tickers: list[str] = []
    tokens = [t.strip() for t in user_input.split(",") if t.strip()]

    for token in tokens:
        key = token.lower()
        if key in INDUSTRY_TICKERS:
            tickers.extend(INDUSTRY_TICKERS[key])
        else:
            # Treat as a direct ticker or company name abbreviation
            tickers.append(token.upper())

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for t in tickers:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


def prompt_user() -> tuple[list[str], str]:
    """
    Interactively prompt the user for companies/industries and a description.
    Returns (tickers, description).
    """
    print("\n" + "=" * 60)
    print("  Stock Analyzer – Revenue Growth, Valuation & Disruption")
    print("=" * 60)
    print(
        "\nEnter the industries or company names / ticker symbols you want to analyze."
    )
    print("Examples:")
    print("  • Apple, Microsoft, NVDA")
    print("  • technology, semiconductor")
    print("  • TSLA, EV, fintech\n")

    raw_input = input("Industries / Companies: ").strip()
    if not raw_input:
        print("No input provided. Exiting.")
        sys.exit(0)

    print(
        "\nOptionally, provide a short description of what you are looking for"
        " (press Enter to skip):"
    )
    description = input("Description: ").strip()

    tickers = resolve_tickers(raw_input)
    if not tickers:
        print("Could not resolve any tickers from the input. Exiting.")
        sys.exit(1)

    print(f"\nResolved {len(tickers)} ticker(s): {', '.join(tickers)}")
    return tickers, description


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def _section(title: str) -> str:
    return f"\n{'─' * 60}\n  {title}\n{'─' * 60}"


def generate_report(results: list[dict], description: str) -> str:
    """Generate a human-readable detailed report from a list of analysis dicts."""
    lines: list[str] = []
    lines.append("\n" + "=" * 60)
    lines.append("  STOCK ANALYSIS REPORT")
    lines.append("=" * 60)
    if description:
        lines.append(f"\nAnalysis focus: {description}")

    # ---- Summary table ------------------------------------------------
    summary_rows = []
    for r in results:
        if r["error"]:
            summary_rows.append([r["ticker"], "ERROR", "–", "–", "–", r["error"]])
            continue
        rg = r["revenue_growth"]
        val = r["valuation"]
        dis = r["disruption"]
        summary_rows.append([
            r["ticker"],
            r["name"],
            _pct(rg.get("revenue_growth_yoy")),
            _fmt_large(val.get("market_cap")),
            _fmt(val.get("pe_ratio")),
            f"{dis.get('score', 'N/A')}/100 ({dis.get('label', 'N/A')})",
        ])

    headers = ["Ticker", "Company", "Rev Growth", "Market Cap", "P/E", "Disruption Score"]
    lines.append("\n" + tabulate(summary_rows, headers=headers, tablefmt="rounded_outline"))

    # ---- Detailed section per company ---------------------------------
    for r in results:
        lines.append(_section(f"{r['ticker']} – {r['name']}"))

        if r["error"]:
            lines.append(f"  ⚠ Error: {r['error']}")
            continue

        lines.append(f"  Sector: {r['sector']}")

        # Revenue Growth
        rg = r["revenue_growth"]
        lines.append("\n  [ Revenue Growth ]")
        rg_rows = [
            ["Revenue Growth (YoY)", _pct(rg.get("revenue_growth_yoy"))],
            ["Earnings Growth (YoY)", _pct(rg.get("earnings_growth_yoy"))],
            ["Total Revenue (TTM)", _fmt_large(rg.get("total_revenue"))],
            ["Gross Margin", _pct(rg.get("gross_margin"))],
            ["Operating Margin", _pct(rg.get("operating_margin"))],
            ["Net Profit Margin", _pct(rg.get("net_margin"))],
        ]
        lines.append(tabulate(rg_rows, tablefmt="simple"))

        # Valuation
        val = r["valuation"]
        lines.append("\n  [ Valuation ]")
        val_rows = [
            ["Market Cap", _fmt_large(val.get("market_cap"))],
            ["Current Price", _fmt(val.get("current_price"), suffix=" USD")],
            ["Trailing P/E", _fmt(val.get("pe_ratio"))],
            ["Forward P/E", _fmt(val.get("forward_pe"))],
            ["Price / Book", _fmt(val.get("pb_ratio"))],
            ["EV / EBITDA", _fmt(val.get("ev_to_ebitda"))],
            ["EV / Revenue", _fmt(val.get("ev_to_revenue"))],
            ["Price / Sales", _fmt(val.get("price_to_sales"))],
            ["Dividend Yield", _pct(val.get("dividend_yield"))],
            ["Beta", _fmt(val.get("beta"))],
            ["52-Week High", _fmt(val.get("52w_high"), suffix=" USD")],
            ["52-Week Low", _fmt(val.get("52w_low"), suffix=" USD")],
        ]
        lines.append(tabulate(val_rows, tablefmt="simple"))

        # Market Disruption
        dis = r["disruption"]
        lines.append("\n  [ Market Disruption Capabilities ]")
        lines.append(f"  Score: {dis.get('score', 'N/A')}/100  –  {dis.get('label', 'N/A')}")
        lines.append("  Breakdown:")
        for reason in dis.get("reasoning", []):
            lines.append(f"    • {reason}")

    lines.append("\n" + "=" * 60)
    lines.append("  End of Report")
    lines.append("=" * 60 + "\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run(tickers: Optional[list[str]] = None, description: str = "") -> list[dict]:
    """
    Run the stock analysis.

    If *tickers* is None the user is prompted interactively.
    Returns the list of analysis result dicts.
    """
    if tickers is None:
        tickers, description = prompt_user()

    print(f"\nFetching data for {len(tickers)} ticker(s)… (this may take a moment)")
    results: list[dict] = []
    for symbol in tickers:
        print(f"  • Analyzing {symbol}…", end=" ", flush=True)
        result = analyze_ticker(symbol)
        if result["error"]:
            print(f"⚠  {result['error']}")
        else:
            print("✓")
        results.append(result)

    report = generate_report(results, description)
    print(report)
    return results


if __name__ == "__main__":
    run()
