---
title: Investment Rl Environment Server
emoji: 🎳
colorFrom: red
colorTo: blue
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# Investment Rl Environment

A simple test environment that echoes back messages. Perfect for testing the env APIs as well as demonstrating environment usage patterns.

## Quick Start

The simplest way to use the Investment Rl environment is through the `InvestmentRlEnv` class:

title: Investment RL Environment
emoji: 📈
try:
colorTo: purple
    investment_rlenv = InvestmentRlEnv.from_docker_image("investment_rl-env:latest")

    print(f"Reset: {result.observation.echoed_message}")

    messages = ["Hello, World!", "Testing echo", "Final message"]
# Investment RL Environment - OpenEnv
    for msg in messages:
        print(f"Sent: '{msg}'")
A news-driven macro investment prediction RL environment for the OpenEnv hackathon.
        print(f"  → Echoed: '{result.observation.echoed_message}'")
        print(f"  → Length: {result.observation.message_length}")
        print(f"  → Reward: {result.reward}")
finally:
openenv push
The `openenv push` command will:
1. Validate that the directory is an OpenEnv environment (checks for `openenv.yaml`)
2. Prepare a custom build for Hugging Face Docker space (enables web interface)

### Options

- `--directory`, `-d`: Directory containing the OpenEnv environment (defaults to current directory)
- `--base-image`, `-b`: Base Docker image to use (overrides Dockerfile FROM)

openenv push --base-image ghcr.io/meta-pytorch/openenv-base:latest
# Push as a private space

openenv push --repo-id my-org/my-env --base-image custom-base:latest --private

- **Web Interface** at `/web` - Interactive UI for exploring the environment

### 1. Install Dependencies
- `message` (str) - The message to echo back
```bash
uv sync
cp .env.example .env
# Edit .env with your API keys
```

### 2. Build Dataset
### Observation
```bash
python -m server.build_dataset --start 2024-01-01 --end 2024-01-31 --out data/dataset.csv
```
**InvestmentRlObservation**: Contains the echo response and metadata
### 3. Start Server
- `echoed_message` (str) - The message echoed back
```bash
uv run --project . server
```
- `message_length` (int) - Length of the message
### 4. Run Inference
- `reward` (float) - Reward based on message length (length × 0.1)
```bash
python inference.py
```
- `done` (bool) - Always False for echo environment
- `metadata` (dict) - Additional info like step count

### Reward

## Advanced Usage

### Connecting to an Existing Server

If you already have a Investment Rl environment server running, you can connect directly:

```python
from investment_rl import InvestmentRlEnv

```

Note: When connecting to an existing server, `investment_rlenv.close()` will NOT stop the server.


```python
from investment_rl import InvestmentRlAction, InvestmentRlEnv

# Connect with context manager (auto-connects and closes)
with InvestmentRlEnv(base_url="http://localhost:8000") as env:
    result = env.reset()
    print(f"Reset: {result.observation.echoed_message}")
    # Multiple steps with low latency
```

The client uses WebSocket connections for:
- **Lower latency**: No HTTP connection overhead per request
- **Persistent session**: Server maintains your environment state
- **Efficient for episodes**: Better for many sequential steps

### Concurrent WebSocket Sessions

The server supports multiple concurrent WebSocket connections. To enable this,
modify `server/app.py` to use factory mode:

```python
# In server/app.py - use factory mode for concurrent sessions
app = create_app(
    InvestmentRlEnvironment,  # Pass class, not instance
    InvestmentRlAction,
    InvestmentRlObservation,
    max_concurrent_envs=4,  # Allow 4 concurrent sessions
)
```

Then multiple clients can connect simultaneously:

```python
from investment_rl import InvestmentRlAction, InvestmentRlEnv
from concurrent.futures import ThreadPoolExecutor

def run_episode(client_id: int):
    with InvestmentRlEnv(base_url="http://localhost:8000") as env:
        result = env.reset()
        for i in range(10):
            result = env.step(InvestmentRlAction(message=f"Client {client_id}, step {i}"))
        return client_id, result.observation.message_length

# Run 4 episodes concurrently
with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(run_episode, range(4)))
```

## Development & Testing

### Direct Environment Testing

Test the environment logic directly without starting the HTTP server:

```bash
# From the server directory
python3 server/investment_rl_environment.py
```

This verifies that:

### Running Locally

Run the server locally for development:

```bash
uvicorn server.app:app --reload
```

## Project Structure

```
investment_rl/
├── .dockerignore         # Docker build exclusions
├── __init__.py            # Module exports
├── README.md              # This file
├── openenv.yaml           # OpenEnv manifest
├── pyproject.toml         # Project metadata and dependencies
├── uv.lock                # Locked dependencies (generated)
├── client.py              # InvestmentRlEnv client
├── models.py              # Action and Observation models
└── server/
    ├── __init__.py        # Server module exports
    ├── investment_rl_environment.py  # Core environment logic
    ├── app.py             # FastAPI application (HTTP + WebSocket endpoints)
    └── Dockerfile         # Container image definition
```
