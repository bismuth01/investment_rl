"""
Fetch news articles from NewsAPI for market context.

Provides long-term context (7-day window, relevancy-sorted) and
short-term context (same-day, popularity-sorted).
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from newsapi import NewsApiClient

from .config import ALL_KEYWORDS, NEWS_API_KEY, PAGE_SIZE, TRUSTED_DOMAINS

logger = logging.getLogger(__name__)


def _init_news_client() -> Optional[NewsApiClient]:
    """Initialize NewsAPI client with error handling."""
    if not NEWS_API_KEY:
        logger.warning("NEWS_API_KEY not set, cannot initialize NewsAPI client")
        return None
    try:
        return NewsApiClient(api_key=NEWS_API_KEY)
    except Exception as e:
        logger.error(f"Failed to initialize NewsAPI client: {e}")
        return None


def _clean_article(article: dict) -> dict:
    """Clean and normalize article object."""
    return {
        "title": (article.get("title") or "").strip() or "Untitled",
        "description": (article.get("description") or "").strip() or "",
        "source": (article.get("source", {}).get("name") or "Unknown").strip(),
        "url": (article.get("url") or "").strip() or "",
        "published_at": (article.get("publishedAt") or "").strip() or "",
    }


def get_long_term_context(date_str: str) -> List[Dict]:
    """
    Fetch long-term news context (past 7 days from date).

    Args:
        date_str: Date string in format "YYYY-MM-DD"

    Returns:
        List of article dicts with title, description, source, url
    """
    client = _init_news_client()
    if not client:
        return []

    try:
        date_obj = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        logger.error(f"Invalid date format: {date_str}")
        return []

    start_date = date_obj - timedelta(days=7)
    start_date_str = start_date.strftime("%Y-%m-%d")
    end_date_str = date_obj.strftime("%Y-%m-%d")

    query = " OR ".join(ALL_KEYWORDS[:15])  # First 15 keywords
    domains_param = ",".join(TRUSTED_DOMAINS)

    try:
        response = client.get_everything(
            q=query,
            from_param=start_date_str,
            to=end_date_str,
            sort_by="relevancy",
            page_size=PAGE_SIZE,
            sources=domains_param,
        )

        if response.get("status") != "ok":
            logger.warning(f"NewsAPI error: {response.get('message', 'Unknown error')}")
            return []

        articles = response.get("articles", [])
        return [_clean_article(a) for a in articles]

    except Exception as e:
        logger.error(f"Error fetching long-term context: {e}")
        return []


def get_short_term_articles(date_str: str) -> List[Dict]:
    """
    Fetch same-day news (short-term context).

    Args:
        date_str: Date string in format "YYYY-MM-DD"

    Returns:
        List of article dicts sorted by popularity
    """
    client = _init_news_client()
    if not client:
        return []

    query = " OR ".join(ALL_KEYWORDS[:15])  # First 15 keywords
    domains_param = ",".join(TRUSTED_DOMAINS)

    try:
        response = client.get_everything(
            q=query,
            from_param=date_str,
            to=date_str,
            sort_by="popularity",
            page_size=PAGE_SIZE,
            sources=domains_param,
        )

        if response.get("status") != "ok":
            logger.warning(f"NewsAPI error: {response.get('message', 'Unknown error')}")
            return []

        articles = response.get("articles", [])
        return [_clean_article(a) for a in articles]

    except Exception as e:
        logger.error(f"Error fetching short-term articles: {e}")
        return []


if __name__ == "__main__":
    # Test: fetch for a specific date
    print("Fetching long-term context for 2024-01-15...")
    long_term = get_long_term_context("2024-01-15")
    print(f"Long-term articles: {len(long_term)}")
    if long_term:
        print(f"First article: {long_term[0]['title']}")

    print("\nFetching short-term articles for 2024-01-15...")
    short_term = get_short_term_articles("2024-01-15")
    print(f"Short-term articles: {len(short_term)}")
    if short_term:
        print(f"First article: {short_term[0]['title']}")
