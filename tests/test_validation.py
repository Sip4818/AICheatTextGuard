import json
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch, mock_open

from src.components.data_validation import DataValidation
from src.entity.config_entity import DataValidationConfig
from src.entity.artifact_entity import DataValidationArtifact
from src.utils.exception import AITextException


class TestValidateSchema:
    def test_all_columns_present(self):
        cfg = MagicMock(spec=DataValidationConfig)
        cfg.required_columns = ["text", "label"]
        dv = DataValidation(cfg)
        df = pd.DataFrame({"text": ["hello"], "label": [0]})
        result = dv.validate_schema(df)
        assert result["status"] is True
        assert result["missing_columns"] == []

    def test_missing_columns(self):
        cfg = MagicMock(spec=DataValidationConfig)
        cfg.required_columns = ["text", "label", "extra"]
        dv = DataValidation(cfg)
        df = pd.DataFrame({"text": ["hello"], "label": [0]})
        result = dv.validate_schema(df)
        assert result["status"] is False
        assert result["missing_columns"] == ["extra"]


class TestValidateMissingValues:
    def test_no_missing_values(self):
        cfg = MagicMock(spec=DataValidationConfig)
        dv = DataValidation(cfg)
        df = pd.DataFrame({"text": ["hello"], "label": [0]})
        result = dv.validate_missing_values(df)
        assert result["status"] is True

    def test_has_nan(self):
        cfg = MagicMock(spec=DataValidationConfig)
        dv = DataValidation(cfg)
        df = pd.DataFrame({"text": ["hello", None], "label": [0, 1]})
        result = dv.validate_missing_values(df)
        assert result["status"] is False
        assert result["details"]["text"] == 1

    def test_empty_strings_in_text(self):
        cfg = MagicMock(spec=DataValidationConfig)
        dv = DataValidation(cfg)
        df = pd.DataFrame({"text": ["hello", "", "  "], "label": [0, 1, 0]})
        result = dv.validate_missing_values(df)
        assert result["status"] is False
        assert result["details"]["text_empty_string"] == 2


class TestValidateAllowedValues:
    def test_all_valid(self):
        cfg = MagicMock(spec=DataValidationConfig)
        cfg.allowed_values = {"label": [0, 1]}
        dv = DataValidation(cfg)
        df = pd.DataFrame({"text": ["a", "b"], "label": [0, 1]})
        result = dv.validate_allowed_values(df)
        assert result["status"] is True

    def test_invalid_values(self):
        cfg = MagicMock(spec=DataValidationConfig)
        cfg.allowed_values = {"label": [0, 1]}
        dv = DataValidation(cfg)
        df = pd.DataFrame({"text": ["a", "b"], "label": [0, 2]})
        result = dv.validate_allowed_values(df)
        assert result["status"] is False
        assert 1 in result["invalid_rows"]["label"]

    def test_truncates_to_10_indices(self):
        cfg = MagicMock(spec=DataValidationConfig)
        cfg.allowed_values = {"label": [0, 1]}
        dv = DataValidation(cfg)
        df = pd.DataFrame({"text": ["x"] * 20, "label": [2] * 20})
        result = dv.validate_allowed_values(df)
        assert len(result["invalid_rows"]["label"]) == 10


class TestValidateDtype:
    def test_matching_dtypes(self):
        cfg = MagicMock(spec=DataValidationConfig)
        cfg.columns_dtype = {"label": "int"}
        dv = DataValidation(cfg)
        df = pd.DataFrame({"text": ["hello"], "label": [0]})
        result = dv.validate_dtype(df)
        assert result["status"] is True

    def test_mismatched_dtypes(self):
        cfg = MagicMock(spec=DataValidationConfig)
        cfg.columns_dtype = {"label": "int"}
        dv = DataValidation(cfg)
        df = pd.DataFrame({"text": ["hello"], "label": ["not_int"]})
        result = dv.validate_dtype(df)
        assert result["status"] is False
        assert "label" in result["mismatched_dtypes"]


class TestValidateDataDriftAndLeakage:
    def test_no_overlap(self):
        cfg = MagicMock(spec=DataValidationConfig)
        dv = DataValidation(cfg)
        train = pd.DataFrame({"text": ["hello world", "foo bar"]})
        test = pd.DataFrame({"text": ["different text", "unique data"]})
        result = dv.validate_data_drift_and_leakage(train, test)
        assert result["status"] is True
        assert result["overlap_count"] == 0

    def test_some_overlap(self):
        cfg = MagicMock(spec=DataValidationConfig)
        dv = DataValidation(cfg)
        train = pd.DataFrame({"text": ["shared text", "train only"]})
        test = pd.DataFrame({"text": ["shared text", "test only"]})
        result = dv.validate_data_drift_and_leakage(train, test)
        assert result["status"] is False
        assert result["overlap_count"] == 1

    def test_overlap_with_nan(self):
        cfg = MagicMock(spec=DataValidationConfig)
        dv = DataValidation(cfg)
        train = pd.DataFrame({"text": ["shared", None, "train only"]})
        test = pd.DataFrame({"text": ["shared", None, "test only"]})
        result = dv.validate_data_drift_and_leakage(train, test)
        assert result["status"] is False
        assert result["overlap_count"] == 1


class TestInitiateDataValidation:
    def test_initiate_data_validation(self):
        cfg = MagicMock(spec=DataValidationConfig)
        cfg.raw_train_data_path = "/tmp/train.csv"
        cfg.raw_test_data_path = "/tmp/test.csv"
        cfg.data_validation_report_path = "/tmp/report.json"
        cfg.required_columns = ["text", "label"]
        cfg.allowed_values = {"label": [0, 1]}
        cfg.columns_dtype = {"label": "int"}

        df = pd.DataFrame({"text": ["hello"], "label": [0]})

        dv = DataValidation(cfg)

        with patch("src.components.data_validation.read_csv_file", return_value=df):
            with patch("builtins.open", mock_open()) as mock_file:
                artifact = dv.initiate_data_validation()

        mock_file.assert_called_once_with(cfg.data_validation_report_path, "w")
        handle = mock_file()
        written_content = "".join(call.args[0] for call in handle.write.call_args_list)
        report = json.loads(written_content)
        assert "train_set" in report
        assert "test_set" in report
        assert "contamination_check" in report
        assert isinstance(artifact, DataValidationArtifact)

    def test_initiate_data_validation_raises(self):
        cfg = MagicMock(spec=DataValidationConfig)
        dv = DataValidation(cfg)
        with patch(
            "src.components.data_validation.read_csv_file",
            side_effect=AITextException("File not found"),
        ):
            with pytest.raises(AITextException):
                dv.initiate_data_validation()
