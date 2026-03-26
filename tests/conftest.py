from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(autouse=True)
def _set_env() -> None:
    os.environ.setdefault("HAND_STRENGTH_MODEL_PATH", "data/hand_strength_model.pkl")
    os.environ.setdefault("ENGAGEMENT_MODEL_PATH", "data/engagement_model.pkl")


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client
