from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

with patch(
    "src.pipeline.prediction.prediction_pipeline.PredictionPipeline.__init__",
    return_value=None,
):
    from app import app


@pytest.fixture
def valid_text():
    return "x" * 300


@pytest.fixture
def mock_predictor():
    with patch("app.predictor.predict") as mock:
        yield mock


@pytest.fixture
def mock_redis_available():
    mock_redis = MagicMock()
    mock_redis.get = AsyncMock()
    mock_redis.set = MagicMock()
    with patch("app.r", mock_redis):
        yield mock_redis


@pytest.fixture
def mock_redis_unavailable():
    with patch("app.r", None):
        yield


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def sample_df():
    return pd.DataFrame({"feature": [1.0, 2.0, 3.0]})


@pytest.fixture
def mock_model_object():
    model = MagicMock()
    model.predict_proba.return_value = np.array([[0.1, 0.9]])
    return model
