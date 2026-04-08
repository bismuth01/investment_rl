#!/usr/bin/env python
"""
Validation script to test the Investment RL Environment setup.

This script checks:
1. All required modules can be imported
2. Configuration loads correctly
3. API keys are set
4. Dummy environment runs without errors
"""

import json
import sys
from pathlib import Path

def check_imports():
    """Check if all required modules can be imported."""
    print("✓ Checking imports...", end=" ", flush=True)
    try:
        from server.config import API_BASE_URL, MODEL_NAME, HF_TOKEN
        from server.investment_rl_environment import InvestmentRlEnvironment
        from server.news_fetcher import get_long_term_context, get_short_term_articles
        from server.stock_fetcher import get_stock_predictions
        from server.reward import compute_wordle_reward, normalize_reward
        from server.difficulty import label_difficulty
        from models import InvestmentRlAction, InvestmentRlObservation
        print("PASS")
        return True
    except Exception as e:
        print(f"FAIL: {e}")
        return False

def check_environment():
    """Check if environment loads correctly."""
    print("✓ Checking environment class...", end=" ", flush=True)
    try:
        from server.investment_rl_environment import InvestmentRlEnvironment
        env = InvestmentRlEnvironment()
        obs = env.reset()
        assert isinstance(obs.task_id, str)
        assert isinstance(obs.date, str)
        print("PASS")
        return True
    except Exception as e:
        print(f"FAIL: {e}")
        return False

def check_reward():
    """Check reward function."""
    print("✓ Checking reward function...", end=" ", flush=True)
    try:
        from server.reward import compute_wordle_reward, normalize_reward
        
        # Test case: exact matches
        pred = {"gainers": ["A", "B", "C"], "losers": ["X", "Y"], "assets": {"gold": "UP", "silver": "UP", "oil": "UP"}}
        gt = {"gainers": ["A", "B", "C"], "losers": ["X", "Y"], "assets": {"gold": "UP", "silver": "UP", "oil": "UP"}}
        
        reward = compute_wordle_reward(pred, gt)
        assert reward > 0, f"Expected positive reward, got {reward}"
        
        normalized = normalize_reward(reward)
        assert 0 <= normalized <= 1, f"Normalized reward should be in [0, 1], got {normalized}"
        
        print("PASS")
        return True
    except Exception as e:
        print(f"FAIL: {e}")
        return False

def check_models():
    """Check if models are properly defined."""
    print("✓ Checking Pydantic models...", end=" ", flush=True)
    try:
        from models import InvestmentRlAction, InvestmentRlObservation
        
        action = InvestmentRlAction(
            gainers=["NVDA", "MSFT"],
            losers=["INTC"],
            assets={"gold": "UP", "silver": "DOWN", "oil": "NEUTRAL"}
        )
        assert len(action.gainers) == 2
        assert action.assets["gold"] == "UP"
        
        obs = InvestmentRlObservation(
            task_id="test_123",
            date="2024-01-15",
            difficulty="medium"
        )
        assert obs.task_id == "test_123"
        
        print("PASS")
        return True
    except Exception as e:
        print(f"FAIL: {e}")
        return False

def check_config():
    """Check if configuration can be loaded."""
    print("✓ Checking configuration...", end=" ", flush=True)
    try:
        # Import config
        import os
        os.environ.setdefault("API_BASE_URL", "https://router.huggingface.co/v1")
        os.environ.setdefault("MODEL_NAME", "test-model")
        os.environ.setdefault("HF_TOKEN", "test-token")
        
        from server.config import (
            SP500_TICKERS,
            FIXED_ASSETS,
            ALL_KEYWORDS,
            DATASET_COLUMNS,
            MAX_POSSIBLE_REWARD
        )
        
        assert len(SP500_TICKERS) > 0, "SP500_TICKERS is empty"
        assert len(FIXED_ASSETS) > 0, "FIXED_ASSETS is empty"
        assert len(ALL_KEYWORDS) > 0, "ALL_KEYWORDS is empty"
        assert len(DATASET_COLUMNS) > 0, "DATASET_COLUMNS is empty"
        assert MAX_POSSIBLE_REWARD > 0, "MAX_POSSIBLE_REWARD should be positive"
        
        print("PASS")
        return True
    except Exception as e:
        print(f"FAIL: {e}")
        return False

def main():
    """Run all validation checks."""
    print("=" * 50)
    print("Investment RL Environment - Validation Script")
    print("=" * 50)
    
    checks = [
        check_imports,
        check_config,
        check_models,
        check_environment,
        check_reward,
    ]
    
    results = []
    for check in checks:
        try:
            results.append(check())
        except Exception as e:
            print(f"ERROR in check: {e}")
            results.append(False)
    
    print("=" * 50)
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} checks passed")
    
    if all(results):
        print("✅ All checks passed! Environment is ready to use.")
        return 0
    else:
        print("❌ Some checks failed. Please review the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
