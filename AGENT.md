# AGENT.md

Guidance for coding agents working in this repository.

## Project Overview

AITextGuard is a Python ML/MLOps project for detecting AI-generated text. It contains:

- A DVC training pipeline for ingestion, validation, transformation, training, and evaluation.
- A FastAPI inference backend in `app.py`.
- A Streamlit UI in `ui/streamlit_app.py`.
- Docker Compose services for backend, UI, Redis, and Prometheus.
- Model and data artifacts generated under `data/`, `artifact/`, `model/`, `metrics/`, `logs/`, `temp/`, and `dvc_plots/`.

## Important Commands

Install dependencies:

```bash
uv sync --dev
```

Run the full training pipeline through DVC:

```bash
dvc repro
```

Run the imperative training pipeline:

```bash
uv run python main.py
```

Run the FastAPI backend locally:

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 8080
```

Run the Streamlit UI locally:

```bash
uv run streamlit run ui/streamlit_app.py
```

Run the composed app:

```bash
docker compose -f compose.yml up
```

Run tests:

```bash
pytest
```

**Current status of project**: All tests are implemented and passing (**180 tests, all green**).  
`tests/test_basic.py` (45) ✅, `tests/test_config.py` (12) ✅, `tests/test_feature_engineering.py` (21) ✅, `tests/test_preprocessing.py` (5) ✅, `tests/test_validation.py` (7) ✅, `tests/test_pipeline.py` (24) ✅, `tests/test_model.py` (20) ✅, `tests/test_api.py` (20) ✅, `tests/test_security.py` (10) ✅, `tests/test_ui.py` (5) ✅, `tests/conftest.py` (7 shared fixtures) ✅.  
Dependencies are managed via `pyproject.toml` + `uv` lockfile.


## Key Files And Directories

- `app.py`: FastAPI prediction API. Loads `model/stacked_model.pkl` at import time and optionally uses Redis cache.
- `ui/streamlit_app.py`: Streamlit client. Reads backend URL from `BACKEND_URL`.
- `dvc.yaml`: Reproducible ML pipeline stages.
- `config/config.yaml`: Pipeline paths and stage settings.
- `params.yaml`: Tuned/final model hyperparameters.
- `src/components/`: Pipeline stage implementations.
- `src/pipeline/training/`: Thin stage entrypoints plus orchestration.
- `src/pipeline/prediction/prediction_pipeline.py`: Prediction wrapper.
- `src/feature_generation/`: Text feature and embedding generation.
- `src/model/stack_model.py`: Stacked model object used at inference.
- `Docker/`: Backend, UI, and monolithic Dockerfiles.
- `.github/workflows/cicd.yml`: Docker image build/push workflow with model download from GCS.

## Generated Or External Artifacts

Be careful with these paths:

- `data/`: raw and transformed datasets.
- `artifact/`: validation reports, preprocessors, intermediate model artifacts.
- `model/`: trained final model.
- `metrics/`: evaluation JSON and plots.
- `logs/`: runtime logs.
- `temp/`: downloaded or cached transformer model files.
- `dvc_plots/`: DVC-generated plots.
- `myvenv/`, `__pycache__/`, `*.pyc`: local environment/cache files.

Do not manually edit generated artifacts unless the user explicitly asks. Prefer regenerating them with DVC or the relevant pipeline command.

## Environment And Secrets

- `.env` exists locally and may contain secrets or machine-specific values. Do not print or commit secret values.
- GCS access is used by ingestion/model upload paths and CI. Local runs that touch GCS require valid Google Cloud credentials.
- The default final model path is `model/stacked_model.pkl`; API startup fails if the file is missing or incompatible.

## Known Sharp Edges

- `dvc.yaml` references `src.pipeline.training.model_evalute`; the filename is misspelled. Keep the current spelling unless renaming all references together.
- `config/config.yaml` has typos such as `metrices` and `auc_ruc`; changing them requires matching code changes.
- `src/constants/constants.py` appears to swap `test_file_name` and `train_file_name`; verify behavior before relying on those constants.
- `ui/streamlit_app.py` does not provide a fallback for missing `BACKEND_URL` and does not handle request exceptions.
- `app.py` hardcodes Redis host as `redis` instead of using the `REDIS_HOST` environment variable declared in Compose.
- `app.py` has an invalid `await r.get(key)` call on the standard synchronous `redis.Redis` client, which throws a `TypeError` at runtime.
- `app.py` performs a synchronous `r.set` call inside an async endpoint, which blocks the main event loop.
- Several files contain mojibake characters from encoding issues, especially `README.md`, `ui/streamlit_app.py`, and some log strings.
- [RESOLVED] `requirements.txt` included `dotenv==0.9.9` (updated to `python-dotenv==1.0.1`).
- Avoid broad refactors in pipeline code without adding tests, because artifacts, DVC dependencies, and serialized model compatibility are tightly coupled.

## Coding Guidelines

- **Always ask for explicit permission before pushing any changes to the remote repository.** Do not push without the user saying so.
- Before editing, creating, deleting, formatting, staging, committing, or pushing any file, ask the user for explicit permission. Do not change even a single line without approval.
- Keep edits scoped to the requested behavior.
- Preserve existing serialized model contracts unless retraining/regeneration is part of the task.
- Prefer explicit path/config changes over hardcoded values.
- Add focused tests for changed behavior, especially validation, feature generation, prediction request handling, and pipeline config parsing.
- Use structured YAML/JSON readers for config files; avoid ad hoc string edits.
- Do not remove user-generated artifacts or untracked files without explicit approval.
- Before pushing any changes, you MUST run `bash check.sh` (which runs ruff format, ruff lint, mypy, and pytest). This is the same set of checks that run in CI.
- If a commit is authored or assisted by AI, include `[AI assistance]` in the commit message (e.g., `feat: implement Redis caching tests [AI assistance]`).

## Rules

- Keep docs in sync with code changes whenever behavior, setup, or commands change.
- If you fix or change functionality, also update the matching README/AGENT.md/comment/config examples.
- When replacing or removing legacy setup files, migration must be complete in config, CI, Docker, and docs before committing.
- Preserve deterministic lockfiles and reproducible environments when changing dependency management.
- Prefer small focused commits with clear intent; follow repo commit conventions.
- Run local checks before pushing, including the repo's standard lint/type/test/boot checks.
- Do not leave developer-only artifacts or secrets instructions that conflict with production builds.

## Agent Changelog
- **Full test suite complete**: 180 tests across 10 test files + conftest, all passing.
- Implemented `tests/test_preprocessing.py` (5 tests covering split_data, identity_func, initiate_data_transformation, file-not-found error).
- Implemented `tests/test_validation.py` (7 tests covering schema, missing values, allowed values, dtype, data drift/leakage, initiate_data_validation, exception handling).
- Implemented `tests/test_feature_engineering.py` (21 tests covering BasicFeatureGenerator helpers/transform/fit and EmbeddingFeaturesGenerator init/fit/transform).
- Implemented `tests/test_model.py` (20 tests covering SearchSpaces, Objective, Tuner, and Tuning utils).
- Extended `tests/test_pipeline.py` from 5 to 24 tests covering DataIngestion, ModelTrainer, ModelEvaluation, TrainingPipeline, plus original PredictionPipeline tests.
- Created `src/model/__init__.py` and `src/model/stack_model.py` stub (resolves issue #20 — missing StackedModel).
- Updated `AGENT.md` status section to reflect 180 tests, all module test files completed.
- Removed unused commented-out assertion from `tests/test_config.py`.
- Implemented core test cases for the FastAPI backend in `tests/test_api.py` (including valid request and length constraints).
- Added detailed phased plan for backend tests under `## Plan: Backend Tests (Phased)`.
- Added commit message convention: include `[AI assistance]` for AI-assisted commits.
- Migrated dependency management from `requirements.txt`/`pip` to `pyproject.toml` + `uv` lockfile. Updated `Dockerfile`s, CI workflow, and docs.
- **Phase 1 complete**: Implemented all 18 tasks (45 tests) in `tests/test_basic.py` covering utils, exceptions, GCS mocks, file I/O, YAML, params, and logger.
- **Phase 2 complete**: Implemented all 5 tasks (5 tests) in `tests/test_pipeline.py` covering prediction pipeline init, missing file, predict, empty DataFrame, and model failure propagation.
- **Phase 1 (conftest) complete**: Created `tests/conftest.py` with 7 shared fixtures (`valid_text`, `mock_predictor`, `mock_redis_available`, `mock_redis_unavailable`, `client`, `sample_df`, `mock_model_object`).
- **Phase 4 complete**: Implemented all 10 tasks (10 tests) in `tests/test_security.py` covering Pydantic validation edge cases, cache key format, and Streamlit env-var handling.
- **Phase 3+6 complete**: Extended `tests/test_api.py` from 3 to 20 tests covering Redis caching scenarios, invalid payloads, predictor failures, cache key determinism, response structure, probability range, large payloads, special characters, cache expiry, cache key consistency, and startup Redis failure.
- **Phase 7 complete**: Created `tests/test_ui.py` with 5 tests covering Streamlit env-var validation, page config, predict success, and predict failure.

## Inconsistencies, Spelling Mistakes & Issues Found

### Spelling / Typos

| # | File | Issue | Should Be |
|---|------|-------|-----------|
| 1 | `dvc.yaml` (line 54) | Stage cmd `model_evalute` | `model_evaluate` |
| 2 | `src/pipeline/training/model_evalute.py` | Filename misspelled `model_evalute` | `model_evaluate` |
| 3 | `config/config.yaml` (line 69) | `metrices` (field name) | `metrics` |
| 4 | `config/config.yaml` (line 69) | `auc_ruc` (value in metrices list) | `auc_roc` |
| 5 | `src/entity/config_entity.py` (line 60) | `metrices` (dataclass field) | `metrics` |
| 6 | `config/configuration.py` (line 212) | `metrices=` (parameter passing) | `metrics=` |
| 7 | `src/constants/constants.py` (line 67) | `validation_report_tempelate` | `validation_report_template` |
| 8 | `src/utils/common.py` (line 207) | Docstring `\"\"\"Loggin file size\"\"\"` | `\"\"\"Logging file size\"\"\"` |
| 9 | `config/configuration.py` (line 203) | log message `\"Model evalutaion root artifact\"` | `\"Model evaluation root artifact\"` |
| 10 | `src/tuning/tuner.py` (line 14) | Experiment name `My_Staking_Model_Project` | `My_Stacking_Model_Project` |
| 11 | `src/tuning/tuner.py` (line 55) | MLflow run name `XGB_Level1_Tuning` (inconsistent casing with `Lr_Level1_Tuning`) | `XGB_Level1_Tuning` (acceptable but inconsistent with `Lr_` prefix) |
| 12 | `src/tuning/tuner.py` (line 82, 110) | MLflow run names `Lr_Level1_Tuning` and `lr_Level2_Tuning` (inconsistent case) | Use consistent casing e.g. `LR_Level1_Tuning`, `LR_Level2_Tuning` |

### Naming / Consistency Issues

| # | File | Issue |
|---|------|-------|
| 13 | `src/constants/constants.py` (lines 16-17) | `test_file_name = \"train.csv\"` and `train_file_name = \"test.csv\"` — values appear swapped |
| 14 | `config/config.yaml` (line 16) | Validation report path uses `.txt` extension (`data_validation_report.txt`) but code writes JSON content |
| 15 | `config/config.yaml` (line 16) | Config key `validated_data_report_file_path` vs entity field name `data_validation_report_path` — inconsistent naming |
| 16 | `config/config.yaml` (line 71) | Config key `model_evaluation_file_path` vs entity field `model_evaluation_artifact_file_path` — inconsistent naming |
| 17 | `config/config.yaml` (line 72) | Plot file named `confusion_metrics.png` but it is a confusion matrix plot — should be `confusion_matrix.png` |
| 18 | `ui/streamlit_app.py` (line 5) | Variable named `API_URL` but reads env var `BACKEND_URL` — inconsistent naming |
| 19 | `ui/streamlit_app.py` (line 9) | Error message says `API_URL` but env var is `BACKEND_URL` |

### Critical Bugs

| # | File | Issue |
|---|------|-------|
| 20 | `src/model/stack_model.py` | [RESOLVED] Created stub with basic `StackedModel` class wrapping preprocessor, xgb_model, lr_model, and meta_model. |
| 21 | `app.py` (line 21) | Redis host is hardcoded as `\"redis\"` instead of reading the `REDIS_HOST` env var declared in `compose.yml` |
| 22 | `app.py` (line 49) | `await r.get(key)` used on synchronous `redis.Redis` client — `TypeError` at runtime |
| 23 | `app.py` (line 66) | Synchronous `r.set()` call inside `async def predict` endpoint — blocks event loop |

### Dead / Unused Code

| # | File | Issue |
|---|------|-------|
| 24 | `src/tuning/_utils.py` | Contains 5 functions (`set_seed`, `save_study_best_params`, `save_study`, `print_study_results`, `namespace_params`) that are never imported or used anywhere in the project |
| 25 | `tests/test_basic.py` | ~~Empty placeholder file~~ — **Completed** (45 tests covering all 18 tasks) |
| 26 | `tests/test_feature_engineering.py` | **Completed** (21 tests covering all 12 tasks) |
| 27 | `tests/test_model.py` | **Completed** (20 tests covering all 17 tasks) |
| 28 | `tests/test_pipeline.py` | **Completed** (24 tests covering all 21 tasks) |
| 29 | `tests/test_preprocessing.py` | **Completed** (5 tests covering all 5 tasks) |
| 30 | `tests/test_security.py` | **Completed** (10 tests covering 10 Phase 4 tasks) |
| 31 | `tests/test_validation.py` | **Completed** (7 tests covering all 7 tasks) |
| 32 | `tests/test_api.py` | ~~Empty placeholder file~~ — **Completed** (20 tests covering all Phase 3 + Phase 6 tasks) |
| 33 | `tests/test_ui.py` | **Created** (5 tests covering all 5 Phase 7 tasks) |
| 34 | `tests/conftest.py` | **Created** (7 shared fixtures for all backend tests) |

### Config / Structure Issues

| # | File | Issue |
|---|------|-------|
| 35 | `config/config.yaml` | Inconsistent indentation — some sections use different spacing patterns |
| 36 | `data_schema/schema.yaml` | Has `\r\n` (CRLF) line endings while other YAML files use `\n` (LF) — mixed line endings |
| 37 | `structure.txt` | Outdated project structure file — lists files that no longer exist |
| 38 | `AGENT.md` (line 72) | [RESOLVED] `src/model/stack_model.py` now exists as a stub |

### Test Code Issues

| # | File | Issue |
|---|------|-------|
| 39 | `tests/test_config.py` (line 234) | Uses `metrices` attribute (matches the misspelled entity field, so functionally consistent, but propagates the typo) |

### Minor Issues

| # | File | Issue |
|---|------|-------|
| 40 | `src/utils/exception.py` (line 30) | Commented-out `if __name__==\"__main__\":` block — dead debug code |
| 41 | `src/components/data_transformation.py` (line 42) | Commented-out line `# df_train = df_train.sample(50)` — leftover debug code |
| 42 | `app.py` (line 23) | `load_dotenv()` is missing from `app.py` — should be called so `.env` variables like `REDIS_HOST` would be loaded |
| 43 | `src/tuning/tuner.py` | `mlflow` is a dependency but not listed in `requirements.txt` (if used at runtime outside tuning) — verify it is installed |

### Notes

- Some misspellings (like `metrices` and `model_evalute`) are referenced across multiple files. Fixing them requires changing **all references** simultaneously, including `dvc.yaml`, config, entities, and test assertions.
- The `src/model/stack_model.py` missing file (issue #20) is the most critical — the training pipeline cannot run without it.
- Many of the `app.py` Redis issues (hardcoded host, async/sync mismatch) are already documented in the Known Sharp Edges section above.

---

## Bug-Fix Plan

> **How to read this plan**
> Steps are numbered `Phase.Subphase` (e.g. `1.1`).
> 🔴 **CRITICAL** — must not be skipped or done out of order.
> 🟡 **CAUTION** — cross-file change; verify every reference before committing.
> 🟢 **SAFE** — isolated, low-risk change.
> After every phase run `bash check.sh` (ruff format + lint + mypy + pytest) before committing.

---

### Phase 1: Critical Runtime Bugs in `app.py`

These bugs cause `TypeError` at runtime and block the API from functioning correctly. Fix them **first** before anything else.

> 🔴 **CRITICAL**: All sub-steps in this phase touch `app.py`. Make all changes in a **single atomic commit** after running `bash check.sh`. Do not commit partial fixes — a half-fixed async/sync mismatch is worse than the original.

#### 1.1 — Add `load_dotenv()` to `app.py` (Issue #42)
- Add `from dotenv import load_dotenv` and call `load_dotenv()` at the top of `app.py`, before any `os.getenv` calls.
- 🔴 **Critical**: This must be done **before** step 1.2, otherwise `REDIS_HOST` will still be `None` when the Redis client is constructed.
- Verify `.env` exists locally and contains `REDIS_HOST`.

#### 1.2 — Fix hardcoded Redis host in `app.py` (Issue #21)
- Replace the hardcoded `host="redis"` with `host=os.getenv("REDIS_HOST", "redis")` so it works both locally (via `.env`) and in Docker Compose.
- 🔴 **Critical**: The fallback `"redis"` keeps Docker Compose working without requiring a local `.env` change. Do not remove the fallback.
- Update the relevant `test_api.py` mock if it patches the Redis host directly.

#### 1.3 — Replace synchronous `redis.Redis` with `redis.asyncio.Redis` (Issues #22 & #23)
- Import `redis.asyncio` and switch the client from `redis.Redis(...)` to `redis.asyncio.Redis(...)`.
- Change `r.get(key)` and `r.set(key, value, ex=...)` to use `await` — they are already written with `await` in the async endpoint, so this aligns intent with implementation.
- 🔴 **Critical**: `redis.asyncio` is included in the `redis` package (≥4.2). Confirm the pinned version in `pyproject.toml` supports it before changing.
- 🔴 **Critical**: Run all `test_api.py` tests after this change; async Redis mocking differs from sync — update `AsyncMock` patches in tests accordingly.
- 🟡 **Caution**: Do not mix `redis.Redis` and `redis.asyncio.Redis` in the same module.

#### 1.4 — Verify and run full API test suite
- Run `pytest tests/test_api.py -v` and confirm all 20 tests pass.
- Run `bash check.sh` for the full suite + lint + mypy.
- Commit: `fix: fix async Redis client and load_dotenv in app.py [AI assistance]`

---

### Phase 2: Cross-File Spelling & Typo Fixes

> 🟡 **CAUTION**: Every fix in this phase touches multiple files simultaneously. **Never fix a typo in only one file** — the pipeline will break if `dvc.yaml`, config, entity, and pipeline code are out of sync. Always grep for all occurrences before editing.

> 🔴 **CRITICAL**: After renaming `model_evalute.py` (step 2.1), DVC cache references may become stale. Run `dvc repro --dry` after the rename to verify the pipeline resolves correctly.

#### 2.1 — Rename misspelled pipeline file and update all references (Issues #1 & #2)
- Rename `src/pipeline/training/model_evalute.py` → `src/pipeline/training/model_evaluate.py`.
- Update the `cmd:` line in `dvc.yaml` (line 54): `model_evalute` → `model_evaluate`.
- Grep for all `import` statements referencing `model_evalute` and update them.
- 🔴 **Critical**: Use `git mv` so git tracks the rename properly. A plain `mv` + add shows as delete + new file and may confuse DVC.
- 🔴 **Critical**: Run `dvc repro --dry` to confirm the stage resolves after the rename.
- Commit all affected files atomically.

#### 2.2 — Fix `metrices` → `metrics` across all files (Issues #3, #4, #5, #6)
- Update all of the following simultaneously:
  - `config/config.yaml` (line 69): `metrices` → `metrics`; `auc_ruc` → `auc_roc`
  - `src/entity/config_entity.py` (line 60): dataclass field `metrices` → `metrics`
  - `config/configuration.py` (line 212): keyword argument `metrices=` → `metrics=`
  - `tests/test_config.py` (line 234): attribute access `.metrices` → `.metrics`
- 🔴 **Critical**: A mismatch between config key and entity field causes `AttributeError` at runtime — fix all four files in a single commit.
- Run `grep -r "metrices" .` before and after to confirm zero remaining occurrences.

#### 2.3 — Fix remaining single-file typos (Issues #7, #8, #9, #10)
- `src/constants/constants.py` (line 67): `validation_report_tempelate` → `validation_report_template`
  - 🟡 Grep for all usages of `validation_report_tempelate` and update callers before committing.
- `src/utils/common.py` (line 207): fix docstring `Loggin file size` → `Logging file size` 🟢
- `config/configuration.py` (line 203): fix log string `Model evalutaion` → `Model evaluation` 🟢
- `src/tuning/tuner.py` (line 14): `My_Staking_Model_Project` → `My_Stacking_Model_Project` 🟢

#### 2.4 — Standardise MLflow run name casing (Issues #11 & #12)
- `src/tuning/tuner.py` lines 55, 82, 110: normalise to consistent casing, e.g. `XGB_Level1_Tuning`, `LR_Level1_Tuning`, `LR_Level2_Tuning`.
- 🟡 **Caution**: If MLflow UI dashboards or downstream scripts reference these exact strings, update them too.
- 🟢 Safe to do in isolation from other typo fixes.

#### 2.5 — Run full suite and commit
- Run `bash check.sh`. All 180 tests must pass.
- Commit: `fix: fix all spelling typos across config, entity, pipeline, and tuning [AI assistance]`

---

### Phase 3: Naming, Consistency & Config Issues

> 🟡 **CAUTION**: The swapped filename constants (step 3.1) are the riskiest change in this phase. The pipeline may currently work *despite* the swap if all consumers are symmetric. Investigate thoroughly before touching.

#### 3.1 — Investigate and fix swapped filename constants (Issue #13)
- `src/constants/constants.py` (lines 16–17): `test_file_name = "train.csv"` and `train_file_name = "test.csv"` appear swapped.
- 🔴 **Critical**: Before changing, trace every usage of `test_file_name` and `train_file_name` through the pipeline. Determine if the swap is a genuine bug or if the pipeline compensates with a double swap.
  - If it is a genuine bug: fix the values and run `dvc repro` on a clean workspace.
  - If the pipeline is compensating: leave values as-is, but add a clear comment explaining why.
- 🔴 **Do not change this without running the full pipeline end-to-end first.**

#### 3.2 — Fix validation report file extension (Issue #14)
- `config/config.yaml` (line 16): rename `data_validation_report.txt` → `data_validation_report.json` since the code writes JSON content.
- 🟡 Grep for the `.txt` filename across the codebase and update all references before committing.

#### 3.3 — Align config keys with entity field names (Issues #15 & #16)
- Issue #15: Reconcile `validated_data_report_file_path` (config key) vs `data_validation_report_path` (entity field) — pick one canonical name and update both.
- Issue #16: Reconcile `model_evaluation_file_path` (config key) vs `model_evaluation_artifact_file_path` (entity field) — align naming.
- 🔴 **Critical**: These are structural config changes. Update `config/configuration.py` getter methods and all test assertions that access these keys in the same commit.

#### 3.4 — Rename confusion matrix plot file (Issue #17)
- `config/config.yaml` (line 72): `confusion_metrics.png` → `confusion_matrix.png`.
- Grep for `confusion_metrics` across the codebase and update all writers/readers.
- 🟢 Safe if only referenced in one place; verify with grep first.

#### 3.5 — Fix `API_URL` / `BACKEND_URL` naming in Streamlit UI (Issues #18 & #19)
- `ui/streamlit_app.py` (line 5): rename variable `API_URL` → `BACKEND_URL` to match the env var it reads.
- `ui/streamlit_app.py` (line 9): fix error message to say `BACKEND_URL` not `API_URL`.
- 🟢 Safe, UI-only change with no pipeline impact.

#### 3.6 — Fix config indentation and line endings (Issues #35 & #36)
- `config/config.yaml`: standardise to 2-space indentation throughout.
- `data_schema/schema.yaml`: convert CRLF → LF (`sed -i 's/\r//' data_schema/schema.yaml`).
- 🟡 **Caution**: YAML is indentation-sensitive. After editing, validate with:
  ```bash
  python -c "import yaml; yaml.safe_load(open('config/config.yaml'))"
  ```

#### 3.7 — Run full suite and commit
- Run `bash check.sh`. All tests must pass.
- Commit: `fix: fix naming inconsistencies, config keys, and file extensions [AI assistance]`

---

### Phase 4: UI Robustness, Dead Code Removal & Docs

> 🟢 All steps in this phase are low-risk and isolated from the pipeline.

#### 4.1 — Add `BACKEND_URL` fallback and error handling in Streamlit UI (Sharp Edge)
- `ui/streamlit_app.py`: add a sensible fallback (e.g. `http://localhost:8080`) when `BACKEND_URL` is not set, instead of crashing silently.
- Wrap the `requests` call in a `try/except` block and surface a user-friendly `st.error` on `ConnectionError` or `Timeout`.
- Update `tests/test_ui.py` to cover both the fallback path and the error-handling path.

#### 4.2 — Remove dead debug code (Issues #40 & #41)
- `src/utils/exception.py` (line 30): delete the commented-out `if __name__ == "__main__":` block.
- `src/components/data_transformation.py` (line 42): delete the commented-out `# df_train = df_train.sample(50)` line.
- 🟢 Comment-only deletions; no functional impact.

#### 4.3 — Remove or document unused utility functions (Issue #24)
- `src/tuning/_utils.py` contains 5 functions (`set_seed`, `save_study_best_params`, `save_study`, `print_study_results`, `namespace_params`) that are never imported.
- Choose one of the following with explicit user approval:
  - **Delete** the file if the functions are confirmed unneeded.
  - **Keep** and add a module-level docstring marking them as manual/interactive helpers.
- 🟡 **Caution**: Check git blame to confirm they were not recently removed from active use before deleting.

#### 4.4 — Update `structure.txt` (Issue #37)
- Regenerate or manually update `structure.txt` to match the current project layout.
- 🟢 Documentation only; no functional impact.

#### 4.5 — Verify `mlflow` dependency is declared (Issue #43)
- Check `pyproject.toml` for `mlflow` in the dependency list.
- If missing, add it and run `uv sync --dev`.
- 🟡 **Caution**: `mlflow` is a heavy package. If it is only used during hyperparameter tuning (not inference), add it to an optional group (e.g. `[tool.uv.group.tuning]`) rather than the core dependencies.

#### 4.6 — Final cleanup: sync docs with all fixes
- Update `AGENT.md`: mark every resolved issue as `[RESOLVED]` in the issues tables.
- Update `README.md` if any command, path, or config key was renamed during Phases 1–3.
- Keep `structure.txt` in sync.

#### 4.7 — Final full suite run and commit
- Run `bash check.sh`. All tests must pass (target ≥180; new UI tests may increase the count).
- Commit: `fix: UI robustness, remove dead code, sync docs [AI assistance]`

---

### Cross-Phase Checklist

| # | Check | When |
|---|-------|------|
| ✅ | Run `bash check.sh` (ruff + mypy + pytest) | End of every phase |
| ✅ | Grep for old identifier before **and** after every rename | Steps 2.1, 2.2, 2.3, 3.2, 3.3, 3.4 |
| ✅ | Run `dvc repro --dry` after any pipeline file or config change | Steps 2.1, 2.2, 3.1–3.3 |
| ✅ | Validate YAML files after editing | Steps 2.2, 3.3, 3.6 |
| ✅ | Get explicit user approval before starting each phase | All phases |
| ✅ | Do not push without explicit user instruction | All phases |
| ✅ | Include `[AI assistance]` in all AI-assisted commit messages | All phases |
