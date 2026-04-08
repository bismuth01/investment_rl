"""
Difficulty classification for news-driven stock prediction tasks.

Uses signal density approach:
- Easy: 6+ articles mention movers/assets
- Medium: 3-5 references
- Hard: 0-2 references
"""

import logging
from typing import Dict, List

from .config import EASY_SIGNAL_THRESHOLD, HARD_SIGNAL_THRESHOLD, MEDIUM_SIGNAL_THRESHOLD

logger = logging.getLogger(__name__)


def _extract_mentions(text: str, query_terms: List[str]) -> int:
    """Count how many query terms appear in text (case-insensitive)."""
    if not text:
        return 0
    text_lower = text.lower()
    count = 0
    for term in query_terms:
        if term.lower() in text_lower:
            count += 1
    return count


def label_difficulty_signal_density(
    short_term_articles: List[Dict],
    stock_predictions: Dict,
) -> tuple[str, int]:
    """
    Label difficulty based on signal density.

    Args:
        short_term_articles: List of article dicts with title/description
        stock_predictions: Dict with gainers, losers, assets keys

    Returns:
        Tuple of (difficulty_label, signal_article_count)
        where difficulty_label is "easy", "medium", or "hard"
    """
    gainers = stock_predictions.get("gainers", [])
    losers = stock_predictions.get("losers", [])
    assets = stock_predictions.get("assets", {})

    # Build list of things to look for
    query_terms = gainers + losers + list(assets.keys())

    signal_count = 0
    for article in short_term_articles:
        title = article.get("title", "")
        description = article.get("description", "")
        combined_text = f"{title} {description}"

        mentions = _extract_mentions(combined_text, query_terms)
        if mentions > 0:
            signal_count += 1

    # Classify based on signal count
    if signal_count >= EASY_SIGNAL_THRESHOLD:
        difficulty = "easy"
    elif signal_count >= MEDIUM_SIGNAL_THRESHOLD:
        difficulty = "medium"
    else:
        difficulty = "hard"

    return difficulty, signal_count


def label_difficulty(
    short_term_articles: List[Dict],
    stock_predictions: Dict,
) -> str:
    """
    Label difficulty of a prediction task.

    Args:
        short_term_articles: List of article dicts
        stock_predictions: Ground truth predictions dict

    Returns:
        Difficulty label: "easy", "medium", or "hard"
    """
    difficulty, _ = label_difficulty_signal_density(short_term_articles, stock_predictions)
    return difficulty


def get_difficulty_with_count(
    short_term_articles: List[Dict],
    stock_predictions: Dict,
) -> tuple[str, int]:
    """
    Get difficulty label and signal article count.

    Returns:
        Tuple of (difficulty, signal_count)
    """
    return label_difficulty_signal_density(short_term_articles, stock_predictions)
