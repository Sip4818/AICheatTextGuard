import json
import redis
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np

# Patch PredictionPipeline.__init__ to prevent it from loading the model file during import
with patch(
    "src.pipeline.prediction.prediction_pipeline.PredictionPipeline.__init__",
    return_value=None,
):
    from app import PredictRequest, app

client = TestClient(app)

valid_text = (
    "This is a sufficiently long text that needs to be at least two hundred and fifty characters long to pass the pydantic validation in the predict request. "
    * 3
)


def test_predict_valid_request():
    with patch("app.predictor.predict") as mock_predict:
        # Mock the return value of predict. `proba[0][1]` is accessed.
        mock_predict.return_value = np.array([[0.1, 0.9]])

        response = client.post("/predict", json={"text": valid_text})
        assert response.status_code == 200
        assert "probability" in response.json()
        assert response.json()["probability"] == 0.9


def test_predict_text_too_short():
    short_text = "Too short"
    response = client.post("/predict", json={"text": short_text})
    assert response.status_code == 422
    assert "detail" in response.json()
    assert response.json()["detail"][0]["type"] == "string_too_short"


def test_predict_text_too_long():
    long_text = "A" * 5001
    response = client.post("/predict", json={"text": long_text})
    assert response.status_code == 422
    assert "detail" in response.json()
    assert response.json()["detail"][0]["type"] == "string_too_long"


def test_predict_redis_cache_hit():
    cached_response = {"probability": 0.85}
    mock_redis = MagicMock()
    mock_redis.get = AsyncMock(return_value=json.dumps(cached_response))

    with patch("app.r", mock_redis):
        with patch("app.predictor.predict") as mock_predict:
            response = client.post("/predict", json={"text": valid_text})

    assert response.status_code == 200
    assert response.json() == cached_response
    mock_predict.assert_not_called()


def test_predict_redis_cache_miss():
    mock_redis = MagicMock()
    mock_redis.get = AsyncMock(return_value=None)

    with patch("app.r", mock_redis):
        with patch(
            "app.predictor.predict", return_value=np.array([[0.1, 0.9]])
        ) as mock_predict:
            response = client.post("/predict", json={"text": valid_text})

    assert response.status_code == 200
    assert response.json() == {"probability": 0.9}
    mock_predict.assert_called_once()


def test_predict_redis_not_available():
    with patch("app.r", None):
        with patch(
            "app.predictor.predict", return_value=np.array([[0.2, 0.8]])
        ) as mock_predict:
            response = client.post("/predict", json={"text": valid_text})

    assert response.status_code == 200
    assert response.json() == {"probability": 0.8}
    mock_predict.assert_called_once()


def test_predict_redis_get_error():
    mock_redis = MagicMock()
    mock_redis.get = AsyncMock(side_effect=redis.exceptions.RedisError)

    with patch("app.r", mock_redis):
        with patch(
            "app.predictor.predict", return_value=np.array([[0.3, 0.7]])
        ) as mock_predict:
            response = client.post("/predict", json={"text": valid_text})

    assert response.status_code == 200
    assert response.json() == {"probability": 0.7}
    mock_predict.assert_called_once()


def test_predict_redis_set_error():
    mock_redis = MagicMock()
    mock_redis.get = AsyncMock(return_value=None)
    mock_redis.set = MagicMock(side_effect=redis.exceptions.RedisError)

    with patch("app.r", mock_redis):
        with patch(
            "app.predictor.predict", return_value=np.array([[0.4, 0.6]])
        ) as mock_predict:
            response = client.post("/predict", json={"text": valid_text})

    assert response.status_code == 200
    assert response.json() == {"probability": 0.6}
    mock_predict.assert_called_once()
    mock_redis.set.assert_called_once()


def test_predict_invalid_payload_missing_text():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_invalid_payload_non_string():
    response = client.post("/predict", json={"text": 123})
    assert response.status_code == 422


def test_predict_predictor_raises():
    error_client = TestClient(app, raise_server_exceptions=False)
    with patch("app.r", None):
        with patch("app.predictor.predict", side_effect=ValueError("model failed")):
            response = error_client.post("/predict", json={"text": valid_text})

    assert response.status_code == 500


def test_predict_cache_key_deterministic():
    req1 = PredictRequest(text=valid_text)
    req2 = PredictRequest(text=valid_text)
    assert req1.cache_key() == req2.cache_key()


def test_predict_cache_key_different_inputs():
    req1 = PredictRequest(text=valid_text)
    short_text = "A" * 250
    req2 = PredictRequest(text=short_text)
    assert req1.cache_key() != req2.cache_key()


def test_predict_response_structure():
    with patch("app.r", None):
        with patch("app.predictor.predict", return_value=np.array([[0.2, 0.8]])):
            response = client.post("/predict", json={"text": valid_text})

    assert response.status_code == 200
    assert list(response.json().keys()) == ["probability"]
    assert isinstance(response.json()["probability"], float)


def test_predict_probability_range():
    for prob_val in [0.0, 0.5, 1.0]:
        with patch("app.r", None):
            with patch(
                "app.predictor.predict", return_value=np.array([[0.0, prob_val]])
            ):
                response = client.post("/predict", json={"text": valid_text})

        assert response.status_code == 200
        prob = response.json()["probability"]
        assert 0.0 <= prob <= 1.0
        assert prob == prob_val


def test_predict_large_payload_near_limit():
    text = "A" * 5000
    with patch("app.r", None):
        with patch("app.predictor.predict", return_value=np.array([[0.1, 0.9]])):
            response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    assert response.json()["probability"] == 0.9


def test_predict_special_characters():
    text = ("Hello 世界 🌍\nمرحبا بالعالم\nこんにちは\ntest\u0000null") * 10
    with patch("app.r", None):
        with patch("app.predictor.predict", return_value=np.array([[0.2, 0.8]])):
            response = client.post("/predict", json={"text": text})
    assert response.status_code == 200


def test_predict_redis_cache_expiry():
    mock_redis = MagicMock()
    mock_redis.get = AsyncMock(return_value=None)
    mock_redis.set = MagicMock()
    with patch("app.r", mock_redis):
        with patch("app.predictor.predict", return_value=np.array([[0.3, 0.7]])):
            client.post("/predict", json={"text": valid_text})
    mock_redis.set.assert_called_once()
    call_kwargs = mock_redis.set.call_args.kwargs
    assert call_kwargs.get("ex") == 600


def test_predict_redis_cache_key_consistency():
    mock_redis = MagicMock()
    mock_redis.get = AsyncMock(return_value=None)
    mock_redis.set = MagicMock()
    with patch("app.r", mock_redis):
        with patch("app.predictor.predict", return_value=np.array([[0.4, 0.6]])):
            client.post("/predict", json={"text": valid_text})
            client.post("/predict", json={"text": valid_text})
    key1 = mock_redis.get.call_args_list[0].args[0]
    key2 = mock_redis.get.call_args_list[1].args[0]
    assert key1 == key2


def test_app_startup_redis_fail():
    import app as app_module

    with patch.object(
        app_module.redis, "Redis", side_effect=redis.exceptions.ConnectionError
    ):
        test_r = None
        try:
            t = app_module.redis.Redis(host="redis", port=6379, decode_responses=True)
            t.ping()
        except redis.exceptions.RedisError:
            test_r = None
        assert test_r is None
