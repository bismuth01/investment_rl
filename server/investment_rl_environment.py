# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Investment RL Environment Implementation.

News-driven stock prediction RL environment using OpenEnv.
Agent receives news context and predicts ranked stock movers and asset directions.
"""

import json
import logging
import os
import uuid
from typing import Dict, Optional, Tuple

import pandas as pd
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import InvestmentRlAction, InvestmentRlObservation
except ImportError:
    from models import InvestmentRlAction, InvestmentRlObservation

from .config import FIXED_ASSET_NAMES
from .difficulty import get_difficulty_with_count
from .reward import compute_reward_with_details, normalize_reward, validate_action

logger = logging.getLogger(__name__)


class InvestmentRlEnvironment(Environment):
    """
    News-driven macro investment prediction environment.

    The environment loads a dataset of news articles paired with ground truth
    stock predictions. The agent receives contextual news and must predict
    ranked equity movers and commodity directions.

    Reward is computed using Wordle-style positional scoring (2 for exact position,
    1 for present but wrong position) normalized to [0, 1].
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        """Initialize the investment RL environment."""
        self._state = State(episode_id=str(uuid.uuid4()), step_count=0)
        self._dataset: Optional[pd.DataFrame] = None
        self._data_idx = 0
        self._current_observations: Dict = {}
        self._ground_truth: Dict = {}
        self._difficulty = "medium"
        self._steps_taken = 0
        self._current_reward = 0.0
        self._done = False

        dataset_path = os.getenv("DATASET_PATH", "data/dataset.csv")
        if os.path.exists(dataset_path):
            self.load_dataset(dataset_path)

    def load_dataset(self, dataset_path: str):
        """
        Load dataset from CSV file.

        Args:
            dataset_path: Path to dataset CSV
        """
        try:
            self._dataset = pd.read_csv(dataset_path)
            logger.info(f"Loaded dataset with {len(self._dataset)} rows")
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            self._dataset = None

    def reset(self, **kwargs) -> InvestmentRlObservation:
        """
        Reset the environment for a new episode.

        Optional kwargs:
        - difficulty: "easy", "medium", or "hard" (default: random from dataset)
        - idx: specific dataset index (default: next in sequence)

        Returns:
            InvestmentRlObservation with task context
        """
        self._state = State(episode_id=str(uuid.uuid4()), step_count=0)
        self._steps_taken = 0
        self._done = False
        self._current_reward = 0.0

        # If no dataset, return empty observation
        if self._dataset is None or len(self._dataset) == 0:
            return InvestmentRlObservation(
                task_id="none",
                date="",
                difficulty="medium",
                instruction="Dataset not loaded",
                long_term_context=[],
                short_term_context=[],
                done=True,
            )

        # Get data row (cycle through dataset)
        idx = kwargs.get("idx")
        if idx is None:
            idx = self._data_idx % len(self._dataset)
            self._data_idx += 1
        else:
            self._data_idx = (idx + 1) % len(self._dataset)

        row = self._dataset.iloc[idx]

        # Parse ground truth
        try:
            self._ground_truth = json.loads(row["stock_predictions"])
        except Exception as e:
            logger.error(f"Failed to parse stock_predictions: {e}")
            self._ground_truth = {"gainers": [], "losers": [], "assets": {}}

        # Compute difficulty from short_term_context
        short_term_articles = []
        try:
            if isinstance(row.get("short_term_context"), str):
                short_term_articles = json.loads(row["short_term_context"])
            else:
                short_term_articles = row.get("short_term_context", [])
                if isinstance(short_term_articles, list):
                    if all(isinstance(a, dict) for a in short_term_articles):
                        pass  # Already in dict format
                    else:
                        short_term_articles = []
        except Exception as e:
            logger.warning(f"Could not parse short_term_context: {e}")
            short_term_articles = []

        self._difficulty, _ = get_difficulty_with_count(
            short_term_articles,
            self._ground_truth,
        )

        # Parse long-term context
        long_term_articles = []
        try:
            if isinstance(row.get("long_term_context"), str):
                long_term_articles = json.loads(row["long_term_context"])
            else:
                long_term_articles = row.get("long_term_context", [])
                if isinstance(long_term_articles, list):
                    if all(isinstance(a, dict) for a in long_term_articles):
                        pass  # Already in dict format
                    else:
                        long_term_articles = []
        except Exception as e:
            logger.warning(f"Could not parse long_term_context: {e}")
            long_term_articles = []

        # Build task instruction
        instruction = (
            "You are a financial market analyst. Given the news context below, "
            "predict which assets will move today.\n\n"
            "Output a JSON object with:\n"
            "- 'gainers': list of up to 5 stock tickers (ranked best to worst gain)\n"
            "- 'losers': list of up to 5 stock tickers (ranked worst to best loss)\n"
            "- 'assets': dict with gold/silver/oil each set to UP, DOWN, or NEUTRAL\n\n"
            "Output ONLY valid JSON. No explanation. No numbers."
        )

        obs = InvestmentRlObservation(
            task_id=str(row.get("id", str(uuid.uuid4()))),
            date=str(row.get("date", "")),
            difficulty=self._difficulty,
            instruction=instruction,
            long_term_context=long_term_articles,
            short_term_context=short_term_articles,
            done=False,
        )

        self._current_observations = {
            "task_id": obs.task_id,
            "date": obs.date,
            "difficulty": obs.difficulty,
            "long_term": len(long_term_articles),
            "short_term": len(short_term_articles),
        }

        return obs

    def step(self, action: InvestmentRlAction) -> InvestmentRlObservation:
        """
        Execute one step of the environment.

        Args:
            action: InvestmentRlAction with predicted gainers, losers, assets

        Returns:
            InvestmentRlObservation with reward and metadata
        """
        self._steps_taken += 1
        self._done = True  # Only one step per episode

        # Validate and normalize action
        action_dict = {
            "gainers": action.gainers or [],
            "losers": action.losers or [],
            "assets": action.assets or {
                "gold": "NEUTRAL",
                "silver": "NEUTRAL",
                "oil": "NEUTRAL",
            },
        }

        is_valid, error_msg = validate_action(action_dict)
        if not is_valid:
            logger.warning(f"Invalid action: {error_msg}")
            self._current_reward = 0.0
        else:
            # Compute reward
            normalized, details = compute_reward_with_details(
                action_dict,
                self._ground_truth,
                self._difficulty,
            )
            self._current_reward = normalized
            logger.debug(f"Reward details: {details}")

        obs = InvestmentRlObservation(
            task_id=self._current_observations.get("task_id", ""),
            date=self._current_observations.get("date", ""),
            difficulty=self._difficulty,
            instruction="",
            long_term_context=[],
            short_term_context=[],
            done=self._done,
            reward=self._current_reward,
            metadata={
                "ground_truth": self._ground_truth,
                "steps_taken": self._steps_taken,
                "is_valid": is_valid,
                "error": error_msg,
            },
        )

        return obs

    @property
    def state(self) -> State:
        """Get the current environment state.
        
        Returns:
            Current State with episode_id and step_count
        """
        return self._state
