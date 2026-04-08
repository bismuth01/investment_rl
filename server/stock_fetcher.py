"""
Fetch stock price data and identify gainers/losers for a given date.

Uses yfinance to get EOD data and compute daily percentage changes.
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import yfinance as yf

from .config import (
    ASSET_DOWN_THRESHOLD,
    ASSET_UP_THRESHOLD,
    FIXED_ASSETS,
    SP500_TICKERS,
    TOP_N_MOVERS,
)

logger = logging.getLogger(__name__)


def _is_business_day(date_obj: datetime) -> bool:
    """Check if date is a business day (Monday=0, Sunday=6)."""
    return date_obj.weekday() < 5


def _next_business_day(date_obj: datetime) -> datetime:
    """Get next business day."""
    next_day = date_obj + timedelta(days=1)
    while not _is_business_day(next_day):
        next_day += timedelta(days=1)
    return next_day


def get_stock_predictions(date_str: str) -> Optional[Dict]:
    """
    Get top gainers, top losers, and fixed asset directions for a given date.

    Args:
        date_str: Date string in format "YYYY-MM-DD"

    Returns:
        Dict with keys:
        - gainers: List[str] - top N tickers ranked best to worst
        - losers: List[str] - top N tickers ranked worst to best
        - assets: Dict[str, str] - directions for gold/silver/oil (UP/DOWN/NEUTRAL)
        Returns None if no data available for the date.
    """
    try:
        date_obj = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        logger.error(f"Invalid date format: {date_str}")
        return None

    # Skip weekends
    if not _is_business_day(date_obj):
        logger.warning(f"Date {date_str} is a weekend, skipping")
        return None

    next_day = _next_business_day(date_obj)
    next_day_str = next_day.strftime("%Y-%m-%d")

    # Fetch data for all tickers
    ticker_changes = {}
    for ticker in SP500_TICKERS:
        try:
            data = yf.download(
                ticker,
                start=date_str,
                end=next_day_str,
                progress=False,
                interval="1d",
            )
            if len(data) > 0:
                # Get the first row (opening price) and last row (closing price)
                open_price = data.iloc[0]["Open"]
                close_price = data.iloc[-1]["Close"]
                pct_change = ((close_price - open_price) / open_price) * 100
                ticker_changes[ticker] = pct_change
        except Exception as e:
            logger.debug(f"Failed to fetch {ticker}: {e}")
            continue

    if not ticker_changes:
        logger.warning(f"No stock data available for date {date_str}")
        return None

    # Sort by percentage change
    sorted_tickers = sorted(ticker_changes.items(), key=lambda x: x[1], reverse=True)

    # Top N gainers (best to worst)
    gainers = [ticker for ticker, _ in sorted_tickers[:TOP_N_MOVERS]]

    # Top N losers (worst to best)
    losers = [ticker for ticker, _ in sorted_tickers[-TOP_N_MOVERS:]]
    losers.reverse()  # Reverse so worst is first

    # Fixed assets direction
    assets = {}
    for asset_name, ticker in FIXED_ASSETS.items():
        try:
            data = yf.download(
                ticker,
                start=date_str,
                end=next_day_str,
                progress=False,
                interval="1d",
            )
            if len(data) > 0:
                open_price = data.iloc[0]["Open"]
                close_price = data.iloc[-1]["Close"]
                pct_change = ((close_price - open_price) / open_price) * 100

                if pct_change > ASSET_UP_THRESHOLD:
                    assets[asset_name] = "UP"
                elif pct_change < ASSET_DOWN_THRESHOLD:
                    assets[asset_name] = "DOWN"
                else:
                    assets[asset_name] = "NEUTRAL"
            else:
                assets[asset_name] = "NEUTRAL"
        except Exception as e:
            logger.debug(f"Failed to fetch {asset_name} ({ticker}): {e}")
            assets[asset_name] = "NEUTRAL"

    return {
        "gainers": gainers,
        "losers": losers,
        "assets": assets,
    }


if __name__ == "__main__":
    # Test: fetch for a specific date
    result = get_stock_predictions("2024-01-15")
    if result:
        print(f"Gainers: {result['gainers']}")
        print(f"Losers: {result['losers']}")
        print(f"Assets: {result['assets']}")
    else:
        print("No data available")
