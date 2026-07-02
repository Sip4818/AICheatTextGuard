import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from src.pipeline.prediction.prediction_pipeline import PredictionPipeline
from src.utils.exception import AITextException


PREDICTION_MODULE = "src.pipeline.prediction.prediction_pipeline"


def test_prediction_pipeline_init():
    mock_model = MagicMock()
    with patch(
        f"{PREDICTION_MODULE}.read_object", return_value=mock_model
    ) as mock_read:
        pipeline = PredictionPipeline(final_model_path="some/path/model.pkl")
    mock_read.assert_called_once_with("some/path/model.pkl")
    assert pipeline.model is mock_model


def test_prediction_pipeline_init_file_not_found():
    with patch(
        f"{PREDICTION_MODULE}.read_object",
        side_effect=AITextException("Model does not exist"),
    ):
        with pytest.raises(AITextException, match="Model does not exist"):
            PredictionPipeline(final_model_path="missing.pkl")


def test_prediction_pipeline_predict():
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = np.array([[0.3, 0.7]])
    with patch(f"{PREDICTION_MODULE}.read_object", return_value=mock_model):
        pipeline = PredictionPipeline(final_model_path="model.pkl")
    X = pd.DataFrame({"feature": [1.0]})
    result = pipeline.predict(X)
    mock_model.predict_proba.assert_called_once_with(X)
    np.testing.assert_array_equal(result, np.array([[0.3, 0.7]]))


def test_prediction_pipeline_predict_empty_df():
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = np.empty((0, 2))
    with patch(f"{PREDICTION_MODULE}.read_object", return_value=mock_model):
        pipeline = PredictionPipeline(final_model_path="model.pkl")
    X = pd.DataFrame({"feature": []})
    result = pipeline.predict(X)
    assert result.shape == (0, 2)


def test_prediction_pipeline_predict_model_raises():
    mock_model = MagicMock()
    mock_model.predict_proba.side_effect = ValueError("predict failed")
    with patch(f"{PREDICTION_MODULE}.read_object", return_value=mock_model):
        pipeline = PredictionPipeline(final_model_path="model.pkl")
    X = pd.DataFrame({"feature": [1.0]})
    with pytest.raises(ValueError, match="predict failed"):
        pipeline.predict(X)
