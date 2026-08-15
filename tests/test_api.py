"""Tests for the FastAPI service using the test client."""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    # The startup event trains a synthetic model if none exists.
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_classes(client: TestClient) -> None:
    response = client.get("/classes")
    assert response.status_code == 200
    assert len(response.json()["classes"]) == 6


def test_predict_valid_image(client: TestClient) -> None:
    array = (np.random.default_rng(2).random((128, 128)) * 255).astype("uint8")
    buffer = io.BytesIO()
    Image.fromarray(array, mode="L").save(buffer, format="PNG")
    buffer.seek(0)

    response = client.post(
        "/predict", files={"file": ("test.png", buffer, "image/png")}
    )
    assert response.status_code == 200
    body = response.json()
    assert "label" in body
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_invalid_file(client: TestClient) -> None:
    response = client.post(
        "/predict", files={"file": ("bad.txt", io.BytesIO(b"not an image"), "text/plain")}
    )
    assert response.status_code == 400
