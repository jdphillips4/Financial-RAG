"""Fiscal-calendar logic for every company in config.COMPANIES.

Convention (matches how all six companies and FinanceBench name their years):
"fiscal YYYY" = the fiscal year that ENDS in calendar year YYYY.

10-K : fiscal_year = year of (period_end - 20 days). The 20-day shift makes a 52/53-week
       year that ends on Jan 2 count as the previous year, and leaves Jan 26 (NVIDIA) alone.
10-Q : count months since the fiscal-year-end month -> Q1/Q2/Q3, and roll forward to the
       year-end to get the fiscal year.
"""

from datetime import date, timedelta

from src.config import COMPANIES


def fiscal_info(report_date, form, ticker="NVDA"):
    """('2025-04-27', '10-Q', 'NVDA') -> (2026, 'Q1'); ('2025-01-26', '10-K', 'NVDA') -> (2025, 'FY')."""
    if not report_date:
        return None, None
    end = date.fromisoformat(report_date[:10])
    if form == "10-K":
        return (end - timedelta(days=20)).year, "FY"

    fye = COMPANIES[ticker]["fye_month"]
    after = (end.month - fye) % 12                # months since the year-end month
    if after == 0:                                # quarter ending right at year-end: treat as FY
        return (end - timedelta(days=20)).year, "FY"
    quarter = min(3, max(1, round(after / 3)))
    months_to_year_end = 12 - after
    idx = end.year * 12 + (end.month - 1) + months_to_year_end
    return idx // 12, f"Q{quarter}"
