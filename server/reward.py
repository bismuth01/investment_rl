"""
Reward function for stock prediction tasks.

Implements Wordle-style positional scoring:
- Gainers/losers: +2 for exact position, +1 for present but wrong position
- Assets: +1 for correct direction
- Normalized to [0, 1]
"""

import logging
from typing import Dict, Optional, Tuple

from .config import DIFFICULTY_MULTIPLIERS, FIXED_ASSET_NAMES, MAX_POSSIBLE_REWARD, MAX_REWARD_PER_COMPONENT

logger = logging.getLogger(__name__)


def compute_wordle_reward(
    prediction: Dict,
    ground_truth: Dict,
) -> float:
    """
    Compute Wordle-style reward for stock prediction.

    Args:
        prediction: Dict with keys "gainers", "losers", "assets"
        ground_truth: Same structure

    Returns:
        Raw reward score (before normalization)
    """
    reward = 0.0

    # Gainers: ranked list
    pred_gainers = prediction.get("gainers", [])
    true_gainers = ground_truth.get("gainers", [])

    for rank, ticker in enumerate(pred_gainers):
        if ticker in true_gainers:
            true_rank = true_gainers.index(ticker)
            if true_rank == rank:
                reward += MAX_REWARD_PER_COMPONENT["gainers_exact"]
            else:
                reward += MAX_REWARD_PER_COMPONENT["gainers_present"]

    # Losers: ranked list
    pred_losers = prediction.get("losers", [])
    true_losers = ground_truth.get("losers", [])

    for rank, ticker in enumerate(pred_losers):
        if ticker in true_losers:
            true_rank = true_losers.index(ticker)
            if true_rank == rank:
                reward += MAX_REWARD_PER_COMPONENT["losers_exact"]
            else:
                reward += MAX_REWARD_PER_COMPONENT["losers_present"]

    # Fixed assets: direction only
    pred_assets = prediction.get("assets", {})
    true_assets = ground_truth.get("assets", {})

    for asset in FIXED_ASSET_NAMES:
        if pred_assets.get(asset) == true_assets.get(asset):
            reward += MAX_REWARD_PER_COMPONENT["asset"]

    return reward


def normalize_reward(raw_reward: float) -> float:
    """
    Normalize raw reward to [0, 1] range.

    Args:
        raw_reward: Raw score from compute_wordle_reward

    Returns:
        Normalized reward in [0, 1]
    """
    if MAX_POSSIBLE_REWARD <= 0:
        return 0.0
    normalized = raw_reward / MAX_POSSIBLE_REWARD
    return min(max(normalized, 0.0), 1.0)


def compute_difficulty_adjusted_reward(
    raw_reward: float,
    difficulty: str,
) -> float:
    """
    Apply difficulty multiplier to reward for training signal.

    Harder tasks get higher weight so the model learns more from them.

    Args:
        raw_reward: Raw reward score
        difficulty: "easy", "medium", or "hard"

    Returns:
        Difficulty-adjusted reward
    """
    multiplier = DIFFICULTY_MULTIPLIERS.get(difficulty.lower(), 1.0)
    return raw_reward * multiplier


def compute_reward_with_details(
    prediction: Dict,
    ground_truth: Dict,
    difficulty: str,
) -> Tuple[float, Dict]:
    """
    Compute full reward breakdown with details.

    Args:
        prediction: Model's prediction
        ground_truth: True values
        difficulty: Task difficulty

    Returns:
        Tuple of (normalized_reward, details_dict)
    """
    raw_reward = compute_wordle_reward(prediction, ground_truth)
    normalized = normalize_reward(raw_reward)
    adjusted = compute_difficulty_adjusted_reward(raw_reward, difficulty)

    details = {
        "raw_reward": raw_reward,
        "normalized_reward": normalized,
        "adjusted_reward": adjusted,
        "max_possible": MAX_POSSIBLE_REWARD,
        "difficulty_multiplier": DIFFICULTY_MULTIPLIERS.get(difficulty.lower(), 1.0),
    }

    return normalized, details


def validate_action(action: Dict) -> Tuple[bool, Optional[str]]:
    """
    Validate if action is properly formatted.

    Args:
        action: Predicted action dict

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(action, dict):
        return False, "Action must be a dict"

    # Check required keys
    if "gainers" not in action or "losers" not in action or "assets" not in action:
        return False, "Missing required keys: gainers, losers, assets"

    # Validate gainers and losers are lists
    if not isinstance(action.get("gainers"), list):
        return False, "gainers must be a list"
    if not isinstance(action.get("losers"), list):
        return False, "losers must be a list"

    # Validate assets dict
    if not isinstance(action.get("assets"), dict):
        return False, "assets must be a dict"

    assets = action["assets"]
    for asset in FIXED_ASSET_NAMES:
        direction = assets.get(asset, "").upper()
        if direction not in ["UP", "DOWN", "NEUTRAL"]:
            return False, f"Invalid direction for {asset}: {direction}"

    return True, None
