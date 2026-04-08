# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Investment RL Environment.

News-driven macro investment prediction environment.
Agent predicts ranked equity movers and commodity directions based on news context.
"""

from typing import Dict, List

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class InvestmentRlAction(Action):
    """Action: LLM's prediction of market movers and asset directions."""

    gainers: List[str] = Field(
        default_factory=list,
        description="List of up to 5 stock tickers ranked by expected gain (best to worst)"
    )
    losers: List[str] = Field(
        default_factory=list,
        description="List of up to 5 stock tickers ranked by expected loss (worst to best)"
    )
    assets: Dict[str, str] = Field(
        default_factory=lambda: {"gold": "NEUTRAL", "silver": "NEUTRAL", "oil": "NEUTRAL"},
        description="Direction predictions for gold, silver, oil: UP, DOWN, or NEUTRAL"
    )


class InvestmentRlObservation(Observation):
    """Observation: Market context and task definition."""

    task_id: str = Field(default="", description="Unique task identifier")
    date: str = Field(default="", description="Task date (YYYY-MM-DD)")
    difficulty: str = Field(
        default="medium",
        description="Task difficulty: easy, medium, or hard"
    )
    instruction: str = Field(
        default="",
        description="Plain text instruction for the task"
    )
    long_term_context: List[Dict] = Field(
        default_factory=list,
        description="Long-term news context (past 7 days, relevancy-sorted)"
    )
    short_term_context: List[Dict] = Field(
        default_factory=list,
        description="Same-day news context (popularity-sorted, all articles for the date)"
    )
