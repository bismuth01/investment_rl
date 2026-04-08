# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
FastAPI application for the Investment RL Environment.

This module creates an HTTP server that exposes the InvestmentRlEnvironment
over HTTP and WebSocket endpoints, compatible with OpenEnv.

Endpoints:
    - POST /reset: Reset the environment
    - POST /step: Execute an action
    - GET /state: Get current environment state
    - GET /schema: Get action/observation schemas
    - GET /health: Health check
    - WS /ws: WebSocket endpoint for persistent sessions

Usage:
    # Development (with auto-reload):
    uvicorn server.app:app --reload --host 0.0.0.0 --port 8000

    # Production:
    uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 4

    # Or run directly:
    python -m server.app
"""

import logging
import os
from pathlib import Path

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required for the web interface. Install dependencies with 'uv sync'"
    ) from e

try:
    from ..models import InvestmentRlAction, InvestmentRlObservation
    from .investment_rl_environment import InvestmentRlEnvironment
except (ModuleNotFoundError, ImportError):
    from models import InvestmentRlAction, InvestmentRlObservation
    from server.investment_rl_environment import InvestmentRlEnvironment

logger = logging.getLogger(__name__)

# Create the app with web interface
app = create_app(
    InvestmentRlEnvironment,
    InvestmentRlAction,
    InvestmentRlObservation,
    env_name="investment_rl",
    max_concurrent_envs=10,  # Allow multiple concurrent WebSocket sessions
)

# Add health check endpoint
@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "environment": "investment_rl"}


@app.post("/start")
async def start():
    """Start endpoint for benchmark compatibility."""
    return {"status": "started", "environment": "investment_rl"}


# Initialize dataset on startup if available
@app.on_event("startup")
async def startup_event():
    """Load dataset on server startup."""
    # Try to find and load the dataset
    dataset_paths = [
        "data/dataset.csv",
        "server/data/dataset.csv",
        os.getenv("DATASET_PATH", ""),
    ]
    
    for path in dataset_paths:
        if path and Path(path).exists():
            try:
                # Note: This would require adding dataset loading to the environment
                logger.info(f"Found dataset at {path}")
                break
            except Exception as e:
                logger.warning(f"Could not load dataset from {path}: {e}")


def main(host: str = "0.0.0.0", port: int = 8000):
    """
    Entry point for direct execution via uv run or python -m.

    This function enables running the server without Docker:
        uv run --project . server
        uv run --project . server --port 8001
        python -m investment_rl.server.app

    Args:
        host: Host address to bind to (default: "0.0.0.0")
        port: Port number to listen on (default: 8000)

    For production deployments, consider using uvicorn directly with
    multiple workers:
        uvicorn investment_rl.server.app:app --workers 4
    """
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()
    main(host=args.host, port=args.port)
