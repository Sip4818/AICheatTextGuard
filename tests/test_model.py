import json
import numpy as np
import pytest
from unittest.mock import MagicMock, patch, mock_open

from src.tuning._search_spaces import SearchSpaces
from src.tuning._objective import Objective
from src.tuning._utils import (
    set_seed,
    save_study_best_params,
    save_study,
    print_study_results,
    namespace_params,
)


class TestSearchSpaces:
    def _build_space(self, cfg_as_dict):
        search_spaces = SearchSpaces(MagicMock())
        trial = MagicMock()
        with patch("src.tuning._search_spaces.asdict", return_value=cfg_as_dict):
            search_spaces._build_space(trial, MagicMock())
        return trial

    def test_build_space_float_without_log(self):
        trial = self._build_space(
            {
                "learning_rate": {
                    "type": "float",
                    "low": 1e-4,
                    "high": 1.0,
                    "log": False,
                }
            }
        )
        trial.suggest_float.assert_called_once_with(
            "learning_rate", 1e-4, 1.0, log=False
        )

    def test_build_space_float_with_log(self):
        trial = self._build_space(
            {
                "learning_rate": {
                    "type": "float",
                    "low": 1e-4,
                    "high": 1.0,
                    "log": True,
                }
            }
        )
        trial.suggest_float.assert_called_once_with(
            "learning_rate", 1e-4, 1.0, log=True
        )

    def test_build_space_int(self):
        trial = self._build_space(
            {
                "max_depth": {
                    "type": "int",
                    "low": 3,
                    "high": 10,
                }
            }
        )
        trial.suggest_int.assert_called_once_with("max_depth", 3, 10)

    def test_build_space_categorical(self):
        trial = self._build_space(
            {
                "solver": ["liblinear", "lbfgs", "saga"],
            }
        )
        trial.suggest_categorical.assert_called_once_with(
            "solver", ["liblinear", "lbfgs", "saga"]
        )

    def test_build_space_unsupported_type_raises(self):
        search_spaces = SearchSpaces(MagicMock())
        trial = MagicMock()
        with patch(
            "src.tuning._search_spaces.asdict",
            return_value={
                "bad_param": {"type": "bool", "low": 0, "high": 1},
            },
        ):
            with pytest.raises(ValueError, match="Unsupported parameter type: bool"):
                search_spaces._build_space(trial, MagicMock())


class TestObjective:
    def test_call_returns_score(self):
        objective = Objective(
            model_name="lr",
            search_spaces=MagicMock(),
            cfg=MagicMock(),
            X=np.ones((10, 2)),
            y=np.zeros(10),
        )
        objective._build_model = MagicMock(return_value=MagicMock())
        objective._evaluate = MagicMock(return_value=0.85)
        trial = MagicMock()

        score = objective(trial)

        assert score == 0.85
        objective._build_model.assert_called_once()
        objective._evaluate.assert_called_once()

    def test_build_model_lr(self):
        objective = Objective(
            model_name="lr",
            search_spaces=MagicMock(),
            cfg=MagicMock(),
            X=np.ones((10, 2)),
            y=np.zeros(10),
        )
        from sklearn.linear_model import LogisticRegression

        model = objective._build_model({"C": 0.1, "max_iter": 100})
        assert isinstance(model, LogisticRegression)
        assert model.C == 0.1
        assert model.max_iter == 100

    def test_build_model_xgb(self):
        objective = Objective(
            model_name="xgb",
            search_spaces=MagicMock(),
            cfg=MagicMock(),
            X=np.ones((10, 2)),
            y=np.zeros(10),
        )
        from xgboost import XGBClassifier

        model = objective._build_model({"n_estimators": 50, "max_depth": 3})
        assert isinstance(model, XGBClassifier)
        assert model.n_estimators == 50
        assert model.max_depth == 3

    def test_build_model_unknown_raises(self):
        objective = Objective(
            model_name="unknown",
            search_spaces=MagicMock(),
            cfg=MagicMock(),
            X=np.ones((10, 2)),
            y=np.zeros(10),
        )
        with pytest.raises(ValueError, match="Unknown model: unknown"):
            objective._build_model({})

    def test_evaluate_uses_cross_val_score(self):
        with patch(
            "src.tuning._objective.cross_val_score", return_value=np.array([0.8, 0.9])
        ) as mock_cv:
            objective = Objective(
                model_name="lr",
                search_spaces=MagicMock(),
                cfg=MagicMock(),
                X=np.ones((10, 2)),
                y=np.zeros(10),
            )
            model = MagicMock()
            score = objective._evaluate(model)

            assert score == pytest.approx(0.85)
            mock_cv.assert_called_once()


class TestTuner:
    def test_setup_mlflow_creates_experiment(self):
        with patch("src.tuning.tuner.mlflow") as mock_mlflow:
            mock_mlflow.get_experiment_by_name.return_value = None

            from src.tuning.tuner import Tuner

            tuner = Tuner(MagicMock())
            tuner._setup_mlflow()

            mock_mlflow.create_experiment.assert_called_once_with(
                "My_Stacking_Model_Project"
            )
            mock_mlflow.set_experiment.assert_called_once_with(
                "My_Stacking_Model_Project"
            )

    def test_setup_mlflow_experiment_exists(self):
        with patch("src.tuning.tuner.mlflow") as mock_mlflow:
            mock_mlflow.get_experiment_by_name.return_value = MagicMock()

            from src.tuning.tuner import Tuner

            tuner = Tuner(MagicMock())
            tuner._setup_mlflow()

            mock_mlflow.create_experiment.assert_not_called()
            mock_mlflow.set_experiment.assert_called_once_with(
                "My_Stacking_Model_Project"
            )

    def test_tune_xgb_level1(self):
        with (
            patch("src.tuning.tuner.mlflow"),
            patch("src.tuning.tuner.optuna.create_study") as mock_create_study,
        ):
            mock_study = MagicMock()
            mock_study.best_params = {"n_estimators": 100, "max_depth": 4}
            mock_study.best_value = 0.92
            mock_create_study.return_value = mock_study

            from src.tuning.tuner import Tuner

            tuner = Tuner(MagicMock())
            tuner._setup_mlflow = MagicMock()

            X = np.ones((20, 5))
            y = np.zeros(20)
            result = tuner.tune_xgb_level1(X, y, n_trials=5)

            assert result == {"n_estimators": 100, "max_depth": 4}
            mock_create_study.assert_called_once()
            mock_study.optimize.assert_called_once()

    def test_tune_lr_level1(self):
        with (
            patch("src.tuning.tuner.mlflow"),
            patch("src.tuning.tuner.optuna.create_study") as mock_create_study,
        ):
            mock_study = MagicMock()
            mock_study.best_params = {"C": 0.1, "max_iter": 200}
            mock_study.best_value = 0.85
            mock_create_study.return_value = mock_study

            from src.tuning.tuner import Tuner

            tuner = Tuner(MagicMock())
            tuner._setup_mlflow = MagicMock()

            X = np.ones((20, 5))
            y = np.zeros(20)
            result = tuner.tune_lr_level1(X, y, n_trials=3)

            assert result == {"C": 0.1, "max_iter": 200}
            mock_create_study.assert_called_once()

    def test_tune_lr_level2(self):
        with (
            patch("src.tuning.tuner.mlflow"),
            patch("src.tuning.tuner.optuna.create_study") as mock_create_study,
        ):
            mock_study = MagicMock()
            mock_study.best_params = {"C": 0.01}
            mock_study.best_value = 0.88
            mock_create_study.return_value = mock_study

            from src.tuning.tuner import Tuner

            tuner = Tuner(MagicMock())
            tuner._setup_mlflow = MagicMock()

            X_meta = np.column_stack([np.ones(20), np.zeros(20)])
            y = np.zeros(20)
            result = tuner.tune_lr_level2(X_meta, y, n_trials=3)

            assert result == {"C": 0.01}
            mock_create_study.assert_called_once()

    def test_tune_lr_level2_raises_when_xmeta_none(self):
        from src.tuning.tuner import Tuner

        tuner = Tuner(MagicMock())
        with pytest.raises(ValueError, match="Level-2 features must be provided"):
            tuner.tune_lr_level2(None, None)


class TestUtils:
    def test_set_seed(self):
        set_seed(42)
        assert True

    def test_save_study_best_params(self):
        study = MagicMock()
        study.best_params = {"C": 0.1, "max_iter": 100}

        with patch("builtins.open", mock_open()) as mock_file:
            save_study_best_params(study, "/tmp/params.json")

        handle = mock_file()
        written = "".join(call.args[0] for call in handle.write.call_args_list)
        assert json.loads(written) == {"C": 0.1, "max_iter": 100}

    def test_save_study(self):
        study = MagicMock()
        mock_df = MagicMock()
        study.trials_dataframe.return_value = mock_df

        with patch("builtins.open", mock_open()):
            save_study(study, "/tmp/trials.csv")

        mock_df.to_csv.assert_called_once_with("/tmp/trials.csv", index=False)

    def test_namespace_params(self):
        result = namespace_params("lr", {"C": 0.1, "max_iter": 100})
        assert result == {"lr_C": 0.1, "lr_max_iter": 100}

    def test_print_study_results(self, capsys):
        study = MagicMock()
        study.best_value = 0.95
        study.best_params = {"C": 0.1, "max_iter": 100}

        print_study_results(study)

        captured = capsys.readouterr()
        assert "Best Score : 0.95" in captured.out
        assert "C: 0.1" in captured.out
        assert "max_iter: 100" in captured.out


class TestStackedModel:
    def test_predict_proba_chains_preprocess_level1_level2(self):
        preprocessor = MagicMock()
        preprocessor.transform.return_value = np.array([[0.1, 0.2], [0.3, 0.4]])
        xgb_model = MagicMock()
        xgb_model.predict_proba.return_value = np.array([[0.6, 0.4], [0.7, 0.3]])
        lr_model = MagicMock()
        lr_model.predict_proba.return_value = np.array([[0.4, 0.6], [0.5, 0.5]])
        meta_model = MagicMock()
        meta_model.predict_proba.return_value = np.array([[0.5, 0.5], [0.6, 0.4]])

        from src.model.stack_model import StackedModel

        sm = StackedModel(
            preprocessor=preprocessor,
            xgb_model=xgb_model,
            lr_model=lr_model,
            meta_model=meta_model,
        )

        result = sm.predict_proba(MagicMock())

        preprocessor.transform.assert_called_once()
        xgb_model.predict_proba.assert_called_once_with(
            preprocessor.transform.return_value
        )
        lr_model.predict_proba.assert_called_once_with(
            preprocessor.transform.return_value
        )
        meta_input = meta_model.predict_proba.call_args.args[0]
        np.testing.assert_allclose(meta_input, np.array([[0.4, 0.6], [0.3, 0.5]]))
        assert result is meta_model.predict_proba.return_value
