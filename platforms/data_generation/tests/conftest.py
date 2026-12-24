"""Exercise the same replay tools as the deployed agent without reading local credentials."""

import sys
from pathlib import Path

import pytest

DATA_GENERATION = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DATA_GENERATION), str(DATA_GENERATION.parent / "jetson/agent_and_chat")]


@pytest.fixture(autouse=True)
def isolate_dotenv(monkeypatch):
    monkeypatch.setenv("N12_DISABLE_DOTENV", "1")
