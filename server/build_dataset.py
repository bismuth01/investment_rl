"""
Build dataset of news articles paired with ground truth stock predictions.

This script orchestrates the dataset generation pipeline:
1. Fetch long-term and short-term news for each date
2. Get ground truth stock predictions using yfinance
3. Label difficulty based on signal density
4. Save to CSV

Usage:
    python -m server.build_dataset \
        --start 2024-01-01 \
        --end 2024-01-31 \
        --out data/dataset.csv
"""

import argparse
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from tqdm import tqdm

from .config import DATASET_COLUMNS, LONG_TERM_DAYS_BACK
from .difficulty import get_difficulty_with_count
from .news_fetcher import get_long_term_context, get_short_term_articles
from .stock_fetcher import get_stock_predictions

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def _is_business_day(date_obj: datetime) -> bool:
    """Check if date is a business day (Monday=0, Sunday=6)."""
    return date_obj.weekday() < 5


def _next_business_day(date_obj: datetime) -> datetime:
    """Get next business day."""
    next_day = date_obj + timedelta(days=1)
    while not _is_business_day(next_day):
        next_day += timedelta(days=1)
    return next_day


def build_dataset(
    start_date: str,
    end_date: str,
    output_path: str,
    resume: bool = False,
) -> int:
    """
    Build dataset by fetching news and stock data for date range.

    Args:
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        output_path: Output CSV path
        resume: Skip dates already in output file

    Returns:
        Number of rows generated
    """
    try:
        start_obj = datetime.strptime(start_date, "%Y-%m-%d")
        end_obj = datetime.strptime(end_date, "%Y-%m-%d")
    except ValueError as e:
        logger.error(f"Invalid date format: {e}")
        return 0

    # Load existing data if resuming
    existing_dates = set()
    if resume and Path(output_path).exists():
        try:
            existing_df = pd.read_csv(output_path)
            existing_dates = set(existing_df["date"].unique())
            logger.info(f"Resuming: found {len(existing_dates)} existing dates")
        except Exception as e:
            logger.warning(f"Could not load existing file: {e}")

    # Generate date range (business days only)
    dates = []
    current = start_obj
    while current <= end_obj:
        if _is_business_day(current):
            dates.append(current)
        current += timedelta(days=1)

    logger.info(f"Processing {len(dates)} business days from {start_date} to {end_date}")

    rows = []
    row_id = sum(1 for _ in (pd.read_csv(output_path) if Path(output_path).exists() else []))

    pbar = tqdm(dates, desc="Building dataset", unit="day")

    for current_date in pbar:
        date_str = current_date.strftime("%Y-%m-%d")

        # Skip if resuming and date exists
        if resume and date_str in existing_dates:
            pbar.update(1)
            continue

        # Fetch ground truth
        stock_data = get_stock_predictions(date_str)
        if not stock_data or not stock_data.get("gainers"):
            pbar.set_description(f"Skipping {date_str} (no stock data)")
            continue

        # Fetch news
        long_term = get_long_term_context(date_str)
        short_term = get_short_term_articles(date_str)

        if not short_term:
            pbar.set_description(f"Skipping {date_str} (no short-term news)")
            continue

        # Label difficulty
        difficulty, signal_count = get_difficulty_with_count(short_term, stock_data)

        # Create dataset row
        row = {
            "id": row_id,
            "date": date_str,
            "long_term_context": json.dumps(long_term),
            "short_term_context": json.dumps(short_term),
            "stock_predictions": json.dumps(stock_data),
            "difficulty": difficulty,
            "signal_article_count": signal_count,
        }

        rows.append(row)
        row_id += 1
        pbar.set_description(f"Processed {date_str} ({difficulty})")

        # Save incrementally every 5 rows
        if len(rows) >= 5:
            df = pd.DataFrame(rows)
            df = df[DATASET_COLUMNS]
            if Path(output_path).exists() and not resume:
                df.to_csv(output_path, mode="a", header=False, index=False)
            else:
                df.to_csv(output_path, index=False)
            rows = []

    # Save remaining rows
    if rows:
        df = pd.DataFrame(rows)
        df = df[DATASET_COLUMNS]
        if Path(output_path).exists():
            df.to_csv(output_path, mode="a", header=False, index=False)
        else:
            df.to_csv(output_path, index=False)

    # Print summary
    final_df = pd.read_csv(output_path)
    logger.info(f"\nDataset Summary:")
    logger.info(f"Total rows: {len(final_df)}")
    logger.info(f"Difficulty distribution:")
    for difficulty in ["easy", "medium", "hard"]:
        count = len(final_df[final_df["difficulty"] == difficulty])
        pct = 100 * count / len(final_df) if len(final_df) > 0 else 0
        logger.info(f"  {difficulty}: {count} ({pct:.1f}%)")

    return len(final_df)


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Build investment RL dataset")
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--resume", action="store_true", help="Resume from existing file")

    args = parser.parse_args()

    build_dataset(args.start, args.end, args.out, resume=args.resume)


if __name__ == "__main__":
    main()
