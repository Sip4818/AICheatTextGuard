import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from src.feature_generation.basic_features import BasicFeatureGenerator
from src.feature_generation.transformer_embedding import EmbeddingFeaturesGenerator


class TestBasicFeatureGeneratorHelpers:
    def test_get_cleaned_string_lowercases(self):
        gen = BasicFeatureGenerator()
        result = gen.get_cleaned_string("HELLO World")
        assert result == "hello world"

    def test_get_cleaned_string_removes_special_chars(self):
        gen = BasicFeatureGenerator()
        result = gen.get_cleaned_string("hello, world! #test")
        assert result == "hello world test"

    def test_get_cleaned_string_normalizes_whitespace(self):
        gen = BasicFeatureGenerator()
        result = gen.get_cleaned_string("hello    world")
        assert result == "hello world"

    def test_get_cleaned_string_non_string_returns_empty(self):
        gen = BasicFeatureGenerator()
        assert gen.get_cleaned_string(123) == ""
        assert gen.get_cleaned_string(None) == ""

    def test_get_punctuation_count(self):
        gen = BasicFeatureGenerator()
        assert gen.get_punctuation_count("hello, world! How are you?") == 3
        assert gen.get_punctuation_count("no punctuation") == 0

    def test_get_avg_word_length_normal(self):
        gen = BasicFeatureGenerator()
        assert gen.get_avg_word_length("a bb ccc") == 2.0

    def test_get_avg_word_length_empty(self):
        gen = BasicFeatureGenerator()
        assert gen.get_avg_word_length("") == 0.0

    def test_get_avg_word_length_single_word(self):
        gen = BasicFeatureGenerator()
        assert gen.get_avg_word_length("hello") == 5.0

    def test_get_capital_words_count_uppercase(self):
        gen = BasicFeatureGenerator()
        result = gen.get_capital_words_count("HELLO world ABC")
        assert result == 2

    def test_get_capital_words_count_mixed_case(self):
        gen = BasicFeatureGenerator()
        result = gen.get_capital_words_count("Hello World")
        assert result == 0

    def test_get_capital_words_count_no_uppercase(self):
        gen = BasicFeatureGenerator()
        result = gen.get_capital_words_count("hello world")
        assert result == 0

    def test_get_stopword_count_multiple(self):
        gen = BasicFeatureGenerator()
        result = gen.get_stopword_count("the quick brown fox jumps over the lazy dog")
        assert result == 3

    def test_get_stopword_count_none(self):
        gen = BasicFeatureGenerator()
        result = gen.get_stopword_count("quick brown fox")
        assert result == 0


class TestBasicFeatureGeneratorTransform:
    def test_transform_adds_all_feature_columns(self):
        gen = BasicFeatureGenerator()
        df = pd.DataFrame({"text": ["Hello, world! Test 123."]})
        result = gen.transform(df)
        expected = [
            "cleaned_text",
            "text_character_count",
            "text_word_count",
            "text_stopword_count",
            "text_unique_word_count",
            "text_punctuation_count",
            "text_avg_word_length",
            "text_capital_words_count",
            "text_number_count",
            "text_symbol_count",
        ]
        for col in expected:
            assert col in result.columns

    def test_transform_missing_text_column_raises_key_error(self):
        gen = BasicFeatureGenerator()
        df = pd.DataFrame({"wrong_col": ["hello"]})
        with pytest.raises(KeyError, match="text"):
            gen.transform(df)

    def test_transform_drops_text_column(self):
        gen = BasicFeatureGenerator()
        df = pd.DataFrame({"text": ["hello"]})
        result = gen.transform(df)
        assert "text" not in result.columns

    def test_fit_returns_self(self):
        gen = BasicFeatureGenerator()
        result = gen.fit(None)
        assert result is gen


class TestEmbeddingFeaturesGenerator:
    def test_init_stores_defaults(self):
        gen = EmbeddingFeaturesGenerator(model_path="/tmp/models")
        assert gen.model_path == "/tmp/models"
        assert gen.model_name == "all-MiniLM-L6-v2"
        assert gen.model is None

    def test_fit_loads_sentence_transformer(self):
        with patch(
            "src.feature_generation.transformer_embedding.SentenceTransformer"
        ) as mock_st:
            mock_instance = MagicMock()
            mock_st.return_value = mock_instance

            gen = EmbeddingFeaturesGenerator(
                model_path="/tmp/models", model_name="test-model"
            )
            result = gen.fit(None)

            mock_st.assert_called_once_with("test-model", cache_folder="/tmp/models")
            assert gen.model is mock_instance
            assert result is gen

    def test_transform_returns_expected_shape(self):
        with patch(
            "src.feature_generation.transformer_embedding.SentenceTransformer"
        ) as mock_st:
            mock_model = MagicMock()
            mock_model.encode.return_value = np.zeros((2, 384))
            mock_st.return_value = mock_model

            gen = EmbeddingFeaturesGenerator(model_path="/tmp/models")
            gen.fit(None)

            df = pd.DataFrame(
                {
                    "cleaned_text": ["hello world", "test data"],
                    "text_character_count": [11, 9],
                    "text_word_count": [2, 2],
                    "label": [0, 1],
                }
            )
            result = gen.transform(df)

            assert isinstance(result, np.ndarray)
            assert result.shape == (2, 386)

    def test_transform_missing_cleaned_text_raises_key_error(self):
        with patch("src.feature_generation.transformer_embedding.SentenceTransformer"):
            gen = EmbeddingFeaturesGenerator(model_path="/tmp/models")
            gen.model = MagicMock()
            df = pd.DataFrame({"wrong": ["hello"]})
            with pytest.raises(KeyError, match="cleaned_text"):
                gen.transform(df)
