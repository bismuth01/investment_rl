"""
Inference script for Investment RL environment.

Implements OpenEnv competition format with structured stdout logging:
- [START] at episode begin
- [STEP] per step after env.step() returns
- [END] after env.close() or completion

Mandatory environment variables:
- API_BASE_URL: LLM API endpoint (default: https://router.huggingface.co/v1)
- MODEL_NAME: Model identifier (default: meta-llama/Llama-2-7b-chat-hf)
- HF_TOKEN: Hugging Face / LLM API key
"""

import asyncio
import json
import os
import textwrap
from urllib.parse import urlparse, urlunparse
from typing import List, Optional

import requests
from dotenv import load_dotenv
from openai import OpenAI


def _clean_env(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read env var and normalize common formatting artifacts."""
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().strip('"').strip("'")
    return value if value else default


# Load .env so inference works even when vars are not exported in shell.
load_dotenv()

# Configuration from environment
API_BASE_URL = _clean_env("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = _clean_env("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = _clean_env("HF_TOKEN") or _clean_env("API_KEY")
ENV_URL = _clean_env("ENV_URL", "http://localhost:8000")

# Task configuration
TASK_NAME = os.getenv("OPENENV_TASK", "investment-prediction")
BENCHMARK = os.getenv("OPENENV_BENCHMARK", "investment_rl")
MAX_STEPS = 1  # One step per episode (one prediction per day)
REQUEST_TIMEOUT = 30
TEMPERATURE = 0.7
MAX_TOKENS = 500

# Scoring
SUCCESS_SCORE_THRESHOLD = 0.3  # Score threshold for success

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are a financial market analyst with expertise in news analysis and stock prediction.
    
    Your task: Given market context from recent news articles, predict:
    1. Top 5 gainers (stock tickers ranked best to worst gain)
    2. Top 5 losers (stock tickers ranked worst to best loss)
    3. Direction (UP, DOWN, NEUTRAL) for gold, silver, and oil
    
    IMPORTANT RULES:
    - Output ONLY valid JSON. No explanation. No numbers. No price targets.
    - Never use ticker symbols we haven't discussed.
    - Response must be exactly in this format:
    {
        "gainers": ["TICK1", "TICK2", "TICK3", "TICK4", "TICK5"],
        "losers": ["TICK1", "TICK2", "TICK3", "TICK4", "TICK5"],
        "assets": {"gold": "UP", "silver": "DOWN", "oil": "NEUTRAL"}
    }
    - For assets, values must be exactly: UP, DOWN, or NEUTRAL
    - Each list can have fewer than 5 items if you're unsure.
    
    Reason through the market context, but output only JSON at the end.
    """
).strip()


def _candidate_env_urls(base_url: str) -> List[str]:
    """Return candidate local URLs to avoid localhost/IPv4 mismatches."""
    parsed = urlparse(base_url)
    if not parsed.scheme or not parsed.netloc:
        return ["http://127.0.0.1:8000", "http://localhost:8000"]

    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    netloc_current = f"{host}{port}" if host else parsed.netloc

    candidates = [urlunparse((parsed.scheme, netloc_current, "", "", "", ""))]

    # Add localhost/127.0.0.1 alternates when one is provided.
    if host == "localhost":
        candidates.append(urlunparse((parsed.scheme, f"127.0.0.1{port}", "", "", "", "")))
    elif host == "127.0.0.1":
        candidates.append(urlunparse((parsed.scheme, f"localhost{port}", "", "", "", "")))

    # Stable fallback defaults.
    for fallback in ["http://127.0.0.1:8000", "http://localhost:8000"]:
        if fallback not in candidates:
            candidates.append(fallback)

    return candidates


def _log_start(task: str, env: str, model: str) -> None:
    """Log [START] line."""
    print(f"[START] task={task} env={env} model={model}", flush=True)


def _log_step(
    step: int,
    action: str,
    reward: float,
    done: bool,
    error: Optional[str],
) -> None:
    """Log [STEP] line."""
    error_val = error if error else "null"
    done_val = str(done).lower()
    # Truncate action for logging
    action_log = action[:100].replace("\n", " ")
    print(
        f"[STEP] step={step} action={action_log} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def _log_end(
    success: bool,
    steps: int,
    score: float,
    rewards: List[float],
) -> None:
    """Log [END] line."""
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}",
        flush=True,
    )


def _resolve_env_url() -> Optional[str]:
    """Find a reachable environment URL."""
    last_error: Optional[Exception] = None
    for candidate in _candidate_env_urls(ENV_URL or ""):
        try:
            response = requests.get(f"{candidate}/health", timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            status = str(response.json().get("status", "")).lower()
            if status in {"ok", "healthy"}:
                return candidate
        except Exception as e:
            last_error = e

    if last_error is not None:
        print(f"[DEBUG] Health check failed: {last_error}", flush=True)
    return None


def _build_prompt(observation: dict) -> str:
    """Build user prompt from observation."""
    long_term = observation.get("long_term_context", [])
    short_term = observation.get("short_term_context", [])
    difficulty = observation.get("difficulty", "medium")
    date = observation.get("date", "")

    # Compact article representation
    def _article_summary(articles: list, limit: int = 6) -> str:
        summaries = []
        for article in (articles or [])[:limit]:
            if isinstance(article, dict):
                title = (article.get("title") or "")[:100]
                source = article.get("source", "")
                if title:
                    summaries.append(f"[{source}] {title}")
            else:
                summaries.append(str(article)[:100])
        return "\n".join(summaries)

    prompt = textwrap.dedent(
        f"""
        Date: {date}
        Task Difficulty: {difficulty}
        
        === LONG-TERM MARKET CONTEXT (Past 7 Days) ===
        {_article_summary(long_term, limit=6)}
        
        === TODAY'S NEWS ===
        {_article_summary(short_term, limit=8)}
        
        === YOUR PREDICTION ===
        Based on the above news context, predict today's market movements.
        Output a JSON object with gainers, losers (ranked), and asset directions.
        """
    ).strip()

    return prompt[:3000]  # Limit prompt length


def _default_action() -> dict:
    return {
        "gainers": [],
        "losers": [],
        "assets": {"gold": "NEUTRAL", "silver": "NEUTRAL", "oil": "NEUTRAL"},
    }


def _parse_action(response_text: str) -> Optional[dict]:
    """Extract and validate JSON action from response."""
    if not response_text:
        return None

    response_text = response_text.strip()

    # Try to find JSON
    start_idx = response_text.find("{")
    end_idx = response_text.rfind("}")

    if start_idx == -1 or end_idx == -1 or start_idx >= end_idx:
        return None

    candidate = response_text[start_idx : end_idx + 1]

    try:
        parsed = json.loads(candidate)
        # Validate required keys
        if "gainers" not in parsed or "losers" not in parsed or "assets" not in parsed:
            return None
        return parsed
    except json.JSONDecodeError:
        return None


def _get_llm_action(client: OpenAI, observation: dict) -> dict:
    """Get action from LLM."""
    prompt = _build_prompt(observation)

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            timeout=REQUEST_TIMEOUT,
        )
        response_text = (completion.choices[0].message.content or "").strip()
        action_json = _parse_action(response_text)
        if action_json:
            return action_json
        else:
            print(f"[DEBUG] Could not parse JSON from: {response_text[:100]}", flush=True)
            return _default_action()
    except Exception as e:
        print(f"[DEBUG] LLM request failed: {e}", flush=True)
        return _default_action()


def _run_episode(client: OpenAI, env_url: str) -> tuple[float, int, List[float]]:
    """Run one episode."""

    rewards = []
    steps_taken = 0
    total_reward = 0.0
    error_msg = None

    _log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        # Start environment
        start_resp = requests.post(f"{env_url}/start", timeout=REQUEST_TIMEOUT)
        start_resp.raise_for_status()

        # Reset environment
        reset_resp = requests.post(
            f"{env_url}/reset",
            timeout=REQUEST_TIMEOUT,
        )
        reset_resp.raise_for_status()

        # Get initial state
        state_resp = requests.get(f"{env_url}/state", timeout=REQUEST_TIMEOUT)
        state_resp.raise_for_status()
        state = state_resp.json()

        # Run steps
        for step_idx in range(1, MAX_STEPS + 1):
            action_payload = _get_llm_action(client, state)
            action_str = json.dumps(action_payload, separators=(",", ":"))

            # Execute step
            step_resp = requests.post(
                f"{env_url}/step",
                json={"action": action_payload},
                timeout=REQUEST_TIMEOUT,
            )
            step_resp.raise_for_status()
            step_data = step_resp.json()

            reward = float(step_data.get("reward", 0.0))
            done = bool(step_data.get("done", True))
            error_msg = None

            rewards.append(reward)
            total_reward += reward
            steps_taken = step_idx

            _log_step(
                step=step_idx,
                action=action_str,
                reward=reward,
                done=done,
                error=error_msg,
            )

            if done:
                break

            # Get next state
            state_resp = requests.get(f"{env_url}/state", timeout=REQUEST_TIMEOUT)
            state_resp.raise_for_status()
            state = state_resp.json()

    except Exception as e:
        print(f"[DEBUG] Episode failed: {e}", flush=True)
        error_msg = str(e)
        rewards.append(0.0)
        steps_taken = 1
        total_reward = 0.0

    # Normalize score to [0, 1]
    score = min(max(total_reward, 0.0), 1.0)
    success = score >= SUCCESS_SCORE_THRESHOLD

    _log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return total_reward, steps_taken, rewards


async def main() -> None:
    """Main entry point."""
    # Validate environment
    if not HF_TOKEN:
        print("[ERROR] HF_TOKEN environment variable not set", flush=True)
        return

    # Health check
    resolved_env_url = _resolve_env_url()
    if not resolved_env_url:
        print(f"[ERROR] Could not connect to environment at {ENV_URL}", flush=True)
        return

    # Initialize LLM client
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

    _run_episode(client, resolved_env_url)


if __name__ == "__main__":
    asyncio.run(main())
