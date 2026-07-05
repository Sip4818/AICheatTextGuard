import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from src.components.data_transformation import DataTransformation
from src.entity.config_entity import DataTransformationConfig
from src.entity.artifact_entity import DataTransformationArtifact
from src.utils.exception import AITextException


class TestSplitData:
    def test_split_data(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4], "target": [0, 1]})
        cfg = MagicMock(spec=DataTransformationConfig)
        cfg.target_column_name = "target"
        dt = DataTransformation(cfg)
        X, y = dt.split_data(df)
        assert list(X.columns) == ["a", "b"]
        assert list(y) == [0, 1]

    def test_split_data_missing_target(self):
        df = pd.DataFrame({"a": [1, 2]})
        cfg = MagicMock(spec=DataTransformationConfig)
        cfg.target_column_name = "target"
        dt = DataTransformation(cfg)
        with pytest.raises(KeyError):
            dt.split_data(df)


class TestIdentityFunc:
    def test_identity_func_returns_input(self):
        dt = DataTransformation(MagicMock(spec=DataTransformationConfig))
        X = np.array([[1, 2], [3, 4]])
        result = dt._identity_func(X)
        np.testing.assert_array_equal(result, X)


class TestInitiateDataTransformation:
    def test_initiate_data_transformation(self):
        df = pd.DataFrame({"feat1": [1.0, 2.0], "feat2": [3.0, 4.0], "target": [0, 1]})
        mock_transformed = np.array([[0.1, 0.2], [0.3, 0.4]])

        cfg = MagicMock(spec=DataTransformationConfig)
        cfg.target_column_name = "target"
        cfg.transformed_train_data_path = "/tmp/train.npy"
        cfg.data_transformation_object_path = "/tmp/pipeline.pkl"
        cfg.temp_model_dir = "/tmp/models"
        cfg.validated_data_train_path = "/tmp/validated.csv"

        dt = DataTransformation(cfg)

        with patch("src.components.data_transformation.read_csv_file", return_value=df):
            with patch(
                "src.components.data_transformation.Pipeline"
            ) as mock_pipeline_cls:
                mock_pipeline = MagicMock()
                mock_pipeline.fit_transform.return_value = mock_transformed
                mock_pipeline_cls.return_value = mock_pipeline
                with patch(
                    "src.components.data_transformation.save_numpy"
                ) as mock_save_np:
                    with patch(
                        "src.components.data_transformation.save_object"
                    ) as mock_save_obj:
                        with patch(
                            "src.components.data_transformation.assert_file_exists"
                        ):
                            with patch(
                                "src.components.data_transformation.log_file_size"
                            ):
                                artifact = dt.initiate_data_transformation()

        mock_save_np.assert_called_once()
        mock_save_obj.assert_called_once()
        assert mock_save_obj.call_args[0][1] == cfg.data_transformation_object_path
        assert isinstance(artifact, DataTransformationArtifact)
        assert (
            artifact.data_transformation_object_path
            == cfg.data_transformation_object_path
        )
        assert artifact.transformed_data_dir == "/tmp"

    def test_initiate_data_transformation_file_not_found(self):
        cfg = MagicMock(spec=DataTransformationConfig)
        dt = DataTransformation(cfg)
        with patch(
            "src.components.data_transformation.read_csv_file",
            side_effect=AITextException("CSV not found"),
        ):
            with pytest.raises(AITextException):
                dt.initiate_data_transformation()
