"""
Configuration for the Investment RL environment.
"""

import os
from typing import List

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Keys
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", os.getenv("API_KEY", ""))

# LLM Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/Llama-2-7b-chat-hf")

# News API Configuration
TRUSTED_DOMAINS = [
    "bbc.co.uk",
    "cnbc.com",
    "reuters.com",
    "bloomberg.com",
    "ft.com",
    "wsj.com",
    "apnews.com",
    "theguardian.com",
    "forbes.com",
    "techcrunch.com",
    "marketwatch.com",
    "investopedia.com",
]

# Asset and keyword configuration
FIXED_ASSETS = {"gold": "GLD", "silver": "SLV", "oil": "USO"}
FIXED_ASSET_NAMES = list(FIXED_ASSETS.keys())

ASSET_KEYWORDS = ["gold", "silver", "oil", "crude", "rare earth", "copper", "natural gas", "lithium"]
MACRO_KEYWORDS = [
    "war",
    "sanctions",
    "supply chain",
    "rate hike",
    "inflation",
    "recession",
    "federal reserve",
    "OPEC",
    "interest rate",
    "GDP",
    "unemployment",
    "trade war",
    "tariff",
    "scarcity",
    "demand shock",
    "geopolitical",
    "energy crisis",
    "commodity",
    "recession",
    "stimulus",
]

ALL_KEYWORDS = ASSET_KEYWORDS + MACRO_KEYWORDS

# S&P 500 Large-cap tickers for stock universe
SP500_TICKERS: List[str] = [
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOGL",
    "GOOG",
    "META",
    "AMZN",
    "TSLA",
    "BRK.B",
    "JNJ",
    "V",
    "WMT",
    "JPM",
    "PG",
    "MA",
    "DIS",
    "NFLX",
    "KO",
    "MCD",
    "CSCO",
    "PEP",
    "BA",
    "INTC",
    "AMD",
    "MU",
    "AVGO",
    "QCOM",
    "ADBE",
    "CRM",
    "INTU",
    "AMAT",
    "ASML",
    "LRCX",
    "KLAC",
    "SNPS",
    "ADP",
    "EXC",
    "NEE",
    "DUK",
    "SO",
    "XOM",
    "CVX",
    "COP",
    "SLB",
    "EOG",
    "MRO",
    "OXY",
    "FANG",
    "URI",
]

# Dataset configuration
LONG_TERM_DAYS_BACK = 7
SHORT_TERM_ARTICLES_PER_DATE = 10
TOP_N_MOVERS = 5
PAGE_SIZE = 10

# Thresholds for asset direction classification
ASSET_UP_THRESHOLD = 0.3  # % change to classify as UP
ASSET_DOWN_THRESHOLD = -0.3  # % change to classify as DOWN

# Difficulty labeling thresholds
EASY_SIGNAL_THRESHOLD = 6  # articles mentioning movers
MEDIUM_SIGNAL_THRESHOLD = 3
HARD_SIGNAL_THRESHOLD = 2

# Reward configuration
MAX_REWARD_PER_COMPONENT = {
    "gainers_exact": 2.0,  # correct position in gainers list
    "gainers_present": 1.0,  # in list but wrong position
    "losers_exact": 2.0,
    "losers_present": 1.0,
    "asset": 1.0,  # correct direction for one asset
}
MAX_POSSIBLE_REWARD = (
    TOP_N_MOVERS * 2.0  # gainers exact positions
    + TOP_N_MOVERS * 1.0  # gainers present but wrong position (max)
    + TOP_N_MOVERS * 2.0  # losers exact positions
    + TOP_N_MOVERS * 1.0  # losers present but wrong position (max)
    + len(FIXED_ASSET_NAMES) * 1.0  # assets
)

# Difficulty multipliers for reward normalization
DIFFICULTY_MULTIPLIERS = {
    "easy": 1.0,
    "medium": 1.5,
    "hard": 2.0,
}

# Dataset schema
DATASET_COLUMNS = [
    "id",
    "date",
    "long_term_context",
    "short_term_context",
    "stock_predictions",
    "difficulty",
    "signal_article_count",
]
