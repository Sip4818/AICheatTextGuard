import hashlib
import json
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from app import PredictRequest


class TestPredictRequestValidation:
    def test_min_length_too_short(self):
        with pytest.raises(ValidationError):
            PredictRequest(text="a" * 249)

    def test_max_length_too_long(self):
        with pytest.raises(ValidationError):
            PredictRequest(text="a" * 5001)

    def test_exact_min_boundary(self):
        req = PredictRequest(text="a" * 250)
        assert len(req.text) == 250

    def test_exact_max_boundary(self):
        req = PredictRequest(text="a" * 5000)
        assert len(req.text) == 5000

    def test_empty_string(self):
        with pytest.raises(ValidationError):
            PredictRequest(text="")

    def test_whitespace_only(self):
        req = PredictRequest(text=" " * 300)
        assert len(req.text) == 300


class TestPredictRequestCacheKey:
    def test_cache_key_format(self):
        req = PredictRequest(text="x" * 300)
        key = req.cache_key()
        assert key.startswith("Predict:")
        hex_part = key[len("Predict:") :]
        assert len(hex_part) == 64
        int(hex_part, 16)

    def test_cache_key_deterministic(self):
        req1 = PredictRequest(text="x" * 300)
        req2 = PredictRequest(text="x" * 300)
        assert req1.cache_key() == req2.cache_key()

    def test_cache_key_different_inputs(self):
        req1 = PredictRequest(text="x" * 300)
        req2 = PredictRequest(text="y" * 300)
        assert req1.cache_key() != req2.cache_key()

    def test_cache_key_structure(self):
        req = PredictRequest(text="hello world" * 30)
        raw = json.dumps(req.model_dump(), sort_keys=True)
        expected_hash = hashlib.sha256(raw.encode()).hexdigest()
        assert req.cache_key() == f"Predict:{expected_hash}"


class TestStreamlitBackendUrl:
    def test_backend_url_required(self):
        import importlib
        import sys

        sys.modules.pop("ui.streamlit_app", None)
        with (
            patch("os.getenv", return_value=None),
            patch("streamlit.set_page_config"),
            pytest.raises(ValueError, match="not set"),
        ):
            importlib.import_module("ui.streamlit_app")

    def test_backend_url_set(self):
        import importlib
        import sys

        sys.modules.pop("ui.streamlit_app", None)
        with (
            patch("os.getenv", return_value="http://test:8080/predict"),
            patch("streamlit.set_page_config"),
        ):
            mod = importlib.import_module("ui.streamlit_app")
            assert mod.API_URL == "http://test:8080/predict"
