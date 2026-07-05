import importlib
import sys
from unittest.mock import patch

import pytest


def test_streamlit_missing_backend_url_raises():
    sys.modules.pop("ui.streamlit_app", None)
    with (
        patch("os.getenv", return_value=None),
        patch("streamlit.set_page_config"),
        pytest.raises(ValueError, match="not set"),
    ):
        importlib.import_module("ui.streamlit_app")


def test_streamlit_backend_url_from_env():
    sys.modules.pop("ui.streamlit_app", None)
    test_url = "http://test:8080/predict"
    with (
        patch("os.getenv", return_value=test_url),
        patch("streamlit.set_page_config"),
        patch("streamlit.title"),
        patch("streamlit.text_area"),
        patch("streamlit.button", return_value=False),
    ):
        mod = importlib.import_module("ui.streamlit_app")
    assert mod.API_URL == test_url


def test_streamlit_page_config():
    sys.modules.pop("ui.streamlit_app", None)
    with patch("os.getenv", return_value="http://test:8080/predict"):
        with patch("streamlit.set_page_config") as mock_set_page:
            with patch("streamlit.title"):
                with patch("streamlit.text_area"):
                    with patch("streamlit.button", return_value=False):
                        importlib.import_module("ui.streamlit_app")
    mock_set_page.assert_called_once_with(
        page_title="AI Cheat Text Guard", layout="centered"
    )


def test_streamlit_predict_success():
    sys.modules.pop("ui.streamlit_app", None)
    with patch("os.getenv", return_value="http://test:8080/predict"):
        with patch("streamlit.set_page_config"):
            with patch("streamlit.title"):
                with patch("streamlit.text_area", return_value="Sample text"):
                    with patch("streamlit.button", return_value=True):
                        with patch("streamlit.spinner"):
                            with patch("streamlit.success") as mock_success:
                                with patch("requests.post") as mock_post:
                                    mock_post.return_value.status_code = 200
                                    mock_post.return_value.json.return_value = {
                                        "probability": 0.85
                                    }
                                    importlib.import_module("ui.streamlit_app")
    mock_post.assert_called_once()
    mock_success.assert_called_once_with("Cheating probability: 85.00%")


def test_streamlit_predict_failure():
    sys.modules.pop("ui.streamlit_app", None)
    with patch("os.getenv", return_value="http://test:8080/predict"):
        with patch("streamlit.set_page_config"):
            with patch("streamlit.title"):
                with patch("streamlit.text_area", return_value="Sample text"):
                    with patch("streamlit.button", return_value=True):
                        with patch("streamlit.spinner"):
                            with patch("streamlit.error") as mock_error:
                                with patch("requests.post") as mock_post:
                                    mock_post.return_value.status_code = 500
                                    importlib.import_module("ui.streamlit_app")
    mock_post.assert_called_once()
    mock_error.assert_called_once_with("Prediction failed")
