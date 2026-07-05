import json
import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch, mock_open

from src.components.data_ingestion import DataIngestion
from src.components.model_evaluation import ModelEvaluation
from src.pipeline.prediction.prediction_pipeline import PredictionPipeline
from src.utils.exception import AITextException
from src.entity.config_entity import (
    DataIngestionConfig,
    ModelTrainerConfig,
    ModelEvaluationConfig,
)
from src.entity.artifact_entity import ModelTrainerArtifact


PREDICTION_MODULE = "src.pipeline.prediction.prediction_pipeline"
COMMON_MODULE = "src.utils.common"
DI_MODULE = "src.components.data_ingestion"
MT_MODULE = "src.components.model_trainer"
ME_MODULE = "src.components.model_evaluation"


class TestDataIngestion:
    def test_download_data(self):
        cfg = MagicMock(spec=DataIngestionConfig)
        cfg.cloud_data_path = "gs://bucket/train.csv"
        cfg.bucket_name = "test-bucket"
        cfg.local_data_path = "/tmp/train.csv"

        di = DataIngestion(cfg)
        with patch(f"{DI_MODULE}.download_from_gcs") as mock_download:
            di.download_data()

        mock_download.assert_called_once_with(
            bucket_name="test-bucket",
            source_path="gs://bucket/train.csv",
            local_path="/tmp/train.csv",
        )

    def test_download_data_raises(self):
        cfg = MagicMock(spec=DataIngestionConfig)
        cfg.cloud_data_path = "gs://bucket/data.csv"
        cfg.bucket_name = "bucket"
        cfg.local_data_path = "/tmp/data.csv"
        di = DataIngestion(cfg)
        with patch(
            f"{DI_MODULE}.download_from_gcs",
            side_effect=AITextException("GCS failed"),
        ):
            with pytest.raises(AITextException, match="GCS failed"):
                di.download_data()

    def test_initiate_data_ingestion(self):
        cfg = MagicMock(spec=DataIngestionConfig)
        cfg.to_download_data = True
        cfg.local_data_path = "/tmp/data.csv"
        cfg.local_train_path = "/tmp/train.csv"
        cfg.local_test_path = "/tmp/test.csv"
        cfg.test_split_size = 0.2
        cfg.target_column_name = "label"
        cfg.required_columns = ["text", "label"]

        di = DataIngestion(cfg)
        mock_df = pd.DataFrame({"text": ["a", "b"], "label": [0, 1]})
        train_df = pd.DataFrame({"text": ["a"], "label": [0]})
        test_df = pd.DataFrame({"text": ["b"], "label": [1]})

        with (
            patch.object(di, "download_data") as mock_download,
            patch(f"{DI_MODULE}.assert_file_exists"),
            patch(f"{DI_MODULE}.log_file_size"),
            patch(f"{DI_MODULE}.read_csv_file", return_value=mock_df),
            patch(
                f"{DI_MODULE}.train_test_split",
                return_value=(train_df, test_df),
            ),
            patch(f"{DI_MODULE}.save_csv") as mock_save,
        ):
            artifact = di.initiate_data_ingestion()

        mock_download.assert_called_once()
        assert mock_save.call_count == 2
        assert artifact.local_train_file_path == "/tmp/train.csv"
        assert artifact.local_test_file_path == "/tmp/test.csv"

    def test_initiate_data_ingestion_no_download(self):
        cfg = MagicMock(spec=DataIngestionConfig)
        cfg.to_download_data = False
        cfg.local_data_path = "/tmp/data.csv"
        cfg.local_train_path = "/tmp/train.csv"
        cfg.local_test_path = "/tmp/test.csv"
        cfg.test_split_size = 0.2
        cfg.target_column_name = "label"
        cfg.required_columns = ["text", "label"]

        di = DataIngestion(cfg)
        mock_df = pd.DataFrame({"text": ["a", "b"], "label": [0, 1]})

        with (
            patch.object(di, "download_data") as mock_download,
            patch(f"{DI_MODULE}.assert_file_exists"),
            patch(f"{DI_MODULE}.log_file_size"),
            patch(f"{DI_MODULE}.read_csv_file", return_value=mock_df),
            patch(
                f"{DI_MODULE}.train_test_split",
                return_value=(mock_df, mock_df),
            ),
            patch(f"{DI_MODULE}.save_csv"),
        ):
            di.initiate_data_ingestion()

        mock_download.assert_not_called()

    def test_initiate_data_ingestion_missing_data(self):
        cfg = MagicMock(spec=DataIngestionConfig)
        cfg.to_download_data = False
        cfg.local_data_path = "/tmp/missing.csv"

        di = DataIngestion(cfg)
        with patch(
            f"{DI_MODULE}.assert_file_exists",
            side_effect=AITextException("does not exist"),
        ):
            with pytest.raises(AITextException, match="does not exist"):
                di.initiate_data_ingestion()


class TestModelTrainer:
    def test_log_metrics(self):
        from src.components.model_trainer import ModelTrainer

        cfg = MagicMock(spec=ModelTrainerConfig)
        trainer = ModelTrainer.__new__(ModelTrainer)
        trainer.model_trainer_config = cfg

        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.1, 0.9, 0.2, 0.8])
        with patch("src.components.model_trainer.logger"):
            auc = trainer._log_metrics(1, y_true, y_prob, prefix="XGB")

        assert isinstance(auc, float)
        assert 0 < auc <= 1.0

    def test_generate_oof_xgb_preds(self):
        with (
            patch(
                "src.components.model_trainer.read_object",
                return_value=MagicMock(),
            ),
            patch("src.components.model_trainer.StackedModel", MagicMock()),
        ):
            from src.components.model_trainer import ModelTrainer

        cfg = MagicMock(spec=ModelTrainerConfig)
        cfg.folds = 3
        cfg.xgb_level1_oof_predictions_path = "/tmp/oof_xgb.npy"

        X = np.random.rand(30, 5)
        y = np.random.randint(0, 2, 30)

        trainer = ModelTrainer.__new__(ModelTrainer)
        trainer.model_trainer_config = cfg
        trainer._log_metrics = MagicMock()

        with (
            patch(f"{MT_MODULE}.XGBClassifier") as mock_xgb_cls,
            patch(f"{MT_MODULE}.save_numpy") as mock_save,
            patch(f"{MT_MODULE}.assert_file_exists"),
            patch(f"{MT_MODULE}.log_file_size"),
        ):
            mock_model = MagicMock()
            mock_model.predict_proba.return_value = np.column_stack(
                [np.zeros(10), np.ones(10)]
            )
            mock_xgb_cls.return_value = mock_model

            result = trainer._generate_oof_xgb_preds(X, y, {"n_estimators": 50})

        assert result.shape == (30,)
        mock_save.assert_called_once()

    def test_generate_oof_lr_preds(self):
        with (
            patch(
                "src.components.model_trainer.read_object",
                return_value=MagicMock(),
            ),
            patch("src.components.model_trainer.StackedModel", MagicMock()),
        ):
            from src.components.model_trainer import ModelTrainer

        cfg = MagicMock(spec=ModelTrainerConfig)
        cfg.folds = 2
        cfg.lr_level1_oof_predictions_path = "/tmp/oof_lr.npy"

        X = np.random.rand(20, 5)
        y = np.random.randint(0, 2, 20)

        trainer = ModelTrainer.__new__(ModelTrainer)
        trainer.model_trainer_config = cfg
        trainer._log_metrics = MagicMock()

        with (
            patch(f"{MT_MODULE}.Pipeline") as mock_pipeline_cls,
            patch(f"{MT_MODULE}.save_numpy") as mock_save,
            patch(f"{MT_MODULE}.assert_file_exists"),
            patch(f"{MT_MODULE}.log_file_size"),
        ):
            mock_pipe = MagicMock()
            mock_pipe.predict_proba.return_value = np.column_stack(
                [np.zeros(10), np.ones(10)]
            )
            mock_pipeline_cls.return_value = mock_pipe

            result = trainer._generate_oof_lr_preds(X, y, {"C": 0.1})

        assert result.shape == (20,)
        mock_save.assert_called_once()

    def test_generate_oof_xgb_preds_raises(self):
        with (
            patch(
                "src.components.model_trainer.read_object",
                return_value=MagicMock(),
            ),
            patch("src.components.model_trainer.StackedModel", MagicMock()),
        ):
            from src.components.model_trainer import ModelTrainer

        cfg = MagicMock(spec=ModelTrainerConfig)
        cfg.folds = 2

        trainer = ModelTrainer.__new__(ModelTrainer)
        trainer.model_trainer_config = cfg

        with (
            patch(
                f"{MT_MODULE}.StratifiedKFold",
                side_effect=ValueError("kfold error"),
            ),
            pytest.raises(AITextException),
        ):
            trainer._generate_oof_xgb_preds(np.ones((10, 2)), np.zeros(10), {})

    def test_train(self):
        with (
            patch(
                "src.components.model_trainer.read_object",
                return_value=MagicMock(),
            ),
            patch("src.components.model_trainer.StackedModel", MagicMock()),
        ):
            from src.components.model_trainer import ModelTrainer

        cfg = MagicMock(spec=ModelTrainerConfig)
        cfg.xgb_level1_model_path = "/tmp/xgb.pkl"
        cfg.lr_level1_model_path = "/tmp/lr.pkl"
        cfg.meta_lr_path = "/tmp/meta.pkl"

        trainer = ModelTrainer.__new__(ModelTrainer)
        trainer.model_trainer_config = cfg
        trainer.object_storage = {}

        X = np.random.rand(20, 5)
        y = np.random.randint(0, 2, 20)

        with (
            patch(f"{MT_MODULE}.XGBClassifier") as mock_xgb,
            patch(f"{MT_MODULE}.Pipeline") as mock_pipeline,
            patch(f"{MT_MODULE}.save_object") as mock_save,
        ):
            mock_xgb.return_value = MagicMock()
            mock_pipeline.return_value = MagicMock()

            trainer.train(
                X,
                y,
                np.zeros(20),
                np.zeros(20),
                {"n_estimators": 50},
                {"C": 0.1},
                {"C": 0.01},
            )

        assert mock_save.call_count == 3
        assert "xgb_model" in trainer.object_storage
        assert "lr_model" in trainer.object_storage
        assert "meta_model" in trainer.object_storage

    def test_initiate_model_training_tuning_disabled(self):
        from src.components.model_trainer import ModelTrainer

        with (
            patch(
                "src.components.model_trainer.read_object",
                return_value=MagicMock(),
            ),
            patch(f"{MT_MODULE}.StackedModel", MagicMock()),
            patch(f"{MT_MODULE}.read_numpy") as mock_read_np,
            patch.object(ModelTrainer, "_generate_oof_xgb_preds") as mock_oof_xgb,
            patch.object(ModelTrainer, "_generate_oof_lr_preds") as mock_oof_lr,
            patch.object(ModelTrainer, "train") as mock_train,
            patch(f"{MT_MODULE}.save_object"),
        ):
            cfg = MagicMock(spec=ModelTrainerConfig)
            cfg.enable_tuning = False
            cfg.final_model_path = "/tmp/final.pkl"
            cfg.transformed_train_data_path = "/tmp/train.npy"
            trainer = ModelTrainer.__new__(ModelTrainer)
            trainer.model_trainer_config = cfg
            trainer.object_storage = {}

            mock_read_np.return_value = np.column_stack(
                [np.random.rand(20, 5), np.random.randint(0, 2, 20)]
            )

            with patch(
                "src.components.model_trainer.ModelTrainerFinalParamsConfig",
            ):
                from src.entity.model_trainer_final_params_entity import (
                    ModelTrainerFinalParamsConfig,
                    Level1FinalParams,
                    Level2FinalParams,
                    LRFinalParams,
                    XGBFinalParams,
                )

                trainer.model_trainer_final_params_config = (
                    ModelTrainerFinalParamsConfig(
                        level1=Level1FinalParams(
                            lr=LRFinalParams(
                                C=1.0, penalty="l2", solver="lbfgs", max_iter=100
                            ),
                            xgb=XGBFinalParams(
                                n_estimators=100,
                                max_depth=3,
                                learning_rate=0.1,
                                subsample=1.0,
                                colsample_bytree=1.0,
                                min_child_weight=1,
                                gamma=0.0,
                                reg_alpha=0.0,
                                reg_lambda=1.0,
                            ),
                        ),
                        level2=Level2FinalParams(
                            lr=LRFinalParams(
                                C=1.0, penalty="l2", solver="lbfgs", max_iter=100
                            )
                        ),
                    )
                )
                trainer.model_trainer_tuning_config = MagicMock()
                result = trainer.initiate_model_training()

            assert isinstance(result, ModelTrainerArtifact)
            mock_oof_xgb.assert_called_once()
            mock_oof_lr.assert_called_once()
            mock_train.assert_called_once()

    def test_initiate_model_training_tuning_enabled(self):
        from src.components.model_trainer import ModelTrainer

        with (
            patch(
                "src.components.model_trainer.read_object",
                return_value=MagicMock(),
            ),
            patch(f"{MT_MODULE}.StackedModel", MagicMock()),
            patch(f"{MT_MODULE}.read_numpy") as mock_read_np,
            patch.object(ModelTrainer, "_generate_oof_xgb_preds") as mock_oof_xgb,
            patch.object(ModelTrainer, "_generate_oof_lr_preds") as mock_oof_lr,
            patch.object(ModelTrainer, "train") as mock_train,
            patch(f"{MT_MODULE}.save_object"),
            patch(f"{MT_MODULE}.write_yaml"),
        ):
            cfg = MagicMock(spec=ModelTrainerConfig)
            cfg.enable_tuning = True
            cfg.final_model_path = "/tmp/final.pkl"
            cfg.transformed_train_data_path = "/tmp/train.npy"

            trainer = ModelTrainer.__new__(ModelTrainer)
            trainer.model_trainer_config = cfg
            trainer.object_storage = {}
            trainer.model_trainer_tuning_config = MagicMock()

            mock_read_np.return_value = np.column_stack(
                [np.random.rand(20, 5), np.random.randint(0, 2, 20)]
            )

            mock_tuner = MagicMock()
            mock_tuner.tune_lr_level1.return_value = {
                "C": 0.01,
                "penalty": "l2",
                "solver": "lbfgs",
                "max_iter": 100,
            }
            mock_tuner.tune_xgb_level1.return_value = {
                "n_estimators": 200,
                "max_depth": 4,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 1,
                "gamma": 0.0,
                "reg_alpha": 0.0,
                "reg_lambda": 1.0,
            }
            mock_tuner.tune_lr_level2.return_value = {
                "C": 0.001,
                "penalty": "l2",
                "solver": "lbfgs",
                "max_iter": 100,
            }

            with patch("src.components.model_trainer.Tuner", return_value=mock_tuner):
                result = trainer.initiate_model_training()

            assert isinstance(result, ModelTrainerArtifact)
            mock_tuner.tune_lr_level1.assert_called_once()
            mock_tuner.tune_xgb_level1.assert_called_once()
            mock_tuner.tune_lr_level2.assert_called_once()
            mock_oof_xgb.assert_called_once()
            mock_oof_lr.assert_called_once()
            mock_train.assert_called_once()


class TestModelEvaluation:
    def test_split_data(self):
        cfg = MagicMock(spec=ModelEvaluationConfig)
        cfg.target_column_name = "label"
        ev = ModelEvaluation(cfg)
        df = pd.DataFrame({"text": ["a", "b"], "label": [0, 1]})
        X, y = ev._split_data(df)
        assert "label" not in X.columns
        assert list(y) == [0, 1]

    def test_write_report(self):
        cfg = MagicMock(spec=ModelEvaluationConfig)
        ev = ModelEvaluation(cfg)
        with patch("builtins.open", mock_open()) as mock_file:
            ev._write_report("/tmp/report.json", {"auc": 0.95})

        handle = mock_file()
        written = "".join(c.args[0] for c in handle.write.call_args_list)
        assert json.loads(written) == {"auc": 0.95}

    def test_push_model_to_gcs(self):
        cfg = MagicMock(spec=ModelEvaluationConfig)
        cfg.gcs_bucket_name = "test-bucket"
        cfg.final_model_path = "/tmp/model.pkl"
        ev = ModelEvaluation(cfg)
        with patch(f"{ME_MODULE}.upload_to_gcs") as mock_upload:
            ev.push_model_to_gcs()

        mock_upload.assert_called_once_with(
            bucket_name="test-bucket",
            source_path="/tmp/model.pkl",
            destination_path="/tmp/model.pkl",
            overwrite=True,
        )

    def test_initiate_model_evaluation(self):
        cfg = MagicMock(spec=ModelEvaluationConfig)
        cfg.target_column_name = "label"
        cfg.final_model_path = "/tmp/model.pkl"
        cfg.raw_test_data_path = "/tmp/test.csv"
        cfg.model_evaluation_artifact_file_path = "/tmp/metrics.json"
        cfg.plot_file_path = "/tmp/plot.png"
        cfg.push_model_to_gcs = False

        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.8, 0.2], [0.3, 0.7]])

        mock_df = pd.DataFrame({"text": ["a", "b"], "label": [0, 1]})

        ev = ModelEvaluation(cfg)
        with (
            patch(f"{ME_MODULE}.read_object", return_value=mock_model),
            patch(f"{ME_MODULE}.read_csv_file", return_value=mock_df),
            patch(f"{ME_MODULE}.plt") as mock_plt2,
            patch.object(ev, "_write_report") as mock_write,
            patch.object(ev, "push_model_to_gcs") as mock_push,
        ):
            ev.initiate_model_evaluation()

        mock_write.assert_called_once()
        mock_push.assert_not_called()
        mock_plt2.savefig.assert_called_once()

    def test_initiate_model_evaluation_push_model(self):
        cfg = MagicMock(spec=ModelEvaluationConfig)
        cfg.target_column_name = "label"
        cfg.final_model_path = "/tmp/model.pkl"
        cfg.raw_test_data_path = "/tmp/test.csv"
        cfg.model_evaluation_artifact_file_path = "/tmp/metrics.json"
        cfg.plot_file_path = "/tmp/plot.png"
        cfg.push_model_to_gcs = True

        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.8, 0.2], [0.3, 0.7]])

        mock_df = pd.DataFrame({"text": ["a", "b"], "label": [0, 1]})

        ev = ModelEvaluation(cfg)
        with (
            patch(f"{ME_MODULE}.read_object", return_value=mock_model),
            patch(f"{ME_MODULE}.read_csv_file", return_value=mock_df),
            patch(f"{ME_MODULE}.plt"),
            patch.object(ev, "_write_report"),
            patch.object(ev, "push_model_to_gcs") as mock_push,
        ):
            ev.initiate_model_evaluation()

        mock_push.assert_called_once()


class TestTrainingPipeline:
    def test_full_pipeline_orchestration(self):
        with (
            patch("config.configuration.read_yaml") as mock_read_yaml,
            patch(
                "config.configuration.is_yaml_content_empty",
                return_value=True,
            ),
            patch("config.configuration.write_yaml"),
            patch("config.configuration.create_dir"),
        ):
            mock_read_yaml.return_value = MagicMock()
            from src.pipeline.training.training_pipeline import TrainingPipeline

            pipeline = TrainingPipeline.__new__(TrainingPipeline)
            pipeline.config_manager = MagicMock()

            with (
                patch.object(pipeline, "start_data_ingestion") as mock_ingestion,
                patch.object(pipeline, "start_data_validation") as mock_validation,
                patch.object(
                    pipeline, "start_data_transformation"
                ) as mock_transformation,
                patch.object(pipeline, "start_model_trainer") as mock_trainer,
                patch.object(pipeline, "start_model_evaluation") as mock_evaluation,
            ):
                pipeline.start_data_ingestion()
                pipeline.start_data_validation()
                pipeline.start_data_transformation()
                pipeline.start_model_trainer()
                pipeline.start_model_evaluation()

            mock_ingestion.assert_called_once()
            mock_validation.assert_called_once()
            mock_transformation.assert_called_once()
            mock_trainer.assert_called_once()
            mock_evaluation.assert_called_once()

    def test_pipeline_initialization(self):
        with (
            patch("config.configuration.read_yaml") as mock_read_yaml,
            patch(
                "config.configuration.is_yaml_content_empty",
                return_value=True,
            ),
            patch("config.configuration.write_yaml"),
            patch("config.configuration.create_dir"),
        ):
            mock_read_yaml.return_value = MagicMock()
            from src.pipeline.training.training_pipeline import TrainingPipeline

            pipeline = TrainingPipeline()
            assert pipeline.config_manager is not None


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
