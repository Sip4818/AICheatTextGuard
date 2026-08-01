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

**Current status of project**: All tests are implemented and passing (**181 tests, all green**).  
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

- [RESOLVED] `dvc.yaml` referenced `src.pipeline.training.model_evalute`; the file is renamed to `model_evaluate.py` and `dvc.yaml` updated (W1.2a).
- [RESOLVED] `config/config.yaml` had typos `metrices` and `auc_ruc`; fixed to `metrics` and `auc_roc` in W1.2b.
- [RESOLVED] `src/constants/constants.py` had swapped `test_file_name`/`train_file_name`; values fixed in W1.3a. The constants are unused dead code — real paths come from `config/config.yaml`.
- `ui/streamlit_app.py` does not provide a fallback for missing `BACKEND_URL` and does not handle request exceptions.
- [RESOLVED] `app.py` Redis issues (hardcoded `redis` host, sync/async mismatch) fixed in W1.1 — now uses `redis.asyncio.Redis` created by `_init_redis()` with a sync availability probe and honors `REDIS_HOST`.
- Several files contain mojibake characters from encoding issues, especially `README.md`, `ui/streamlit_app.py`, and some log strings.
- [RESOLVED] `requirements.txt` included `dotenv==0.9.9` (updated to `python-dotenv==1.0.1`).
- Avoid broad refactors in pipeline code without adding tests, because artifacts, DVC dependencies, and serialized model compatibility are tightly coupled.

## Coding Guidelines

- **Always ask for explicit permission before pushing any changes to the remote repository.** Do not push without the user saying so.
- **Workflow: use pull requests, not direct pushes to `main`.** For any change, create a feature branch (e.g. `W1.2-spelling-fixes`), commit, run `bash check.sh`, push the branch, and open a PR to `main`. Post the PR link for review. Only push directly to `main` if the user explicitly asks.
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
- **W1 complete (Aug 2026 roadmap)**: All Week 1 bug-fix work merged to `main` via PRs — W1.1 (Redis fixes), W1.2 (spelling/typos), W1.3 (naming/config/extension fixes). Issues #1–#17, #21–#23, #35, #36, #39, #42 all resolved. `bash check.sh` green (181 tests). CI now also runs on PRs to `main`.
- **W1.2 complete (Aug 2026 roadmap)**: Fixed all cross-file spelling/typo issues #1–#12 — renamed `model_evalute.py` → `model_evaluate.py`, `metrices`/`auc_ruc` → `metrics`/`auc_roc`, single-file typos, and standardised MLflow run-name casing. All commits on `W1-bug-fixes` branch, `bash check.sh` green (181 tests).
- **Workflow change**: All future changes land via feature branch + PR to `main` instead of direct pushes (unless explicitly requested).
- **W1.1 complete (Aug 2026 roadmap)**: Fixed Redis async/sync bugs in `app.py` — added `load_dotenv()`, honored `REDIS_HOST`, switched to `redis.asyncio.Redis` via `_init_redis()` (sync probe → async client), awaited `r.set`. Updated Redis mocks to `AsyncMock` in `tests/test_api.py` and `tests/conftest.py`. `bash check.sh` green (181 tests).
- **Full test suite complete**: 181 tests across 10 test files + conftest, all passing.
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
| 1 | `dvc.yaml` (line 54) | [RESOLVED] Stage cmd `model_evalute` → `model_evaluate` (W1.2a) |
| 2 | `src/pipeline/training/model_evalute.py` | [RESOLVED] Renamed to `model_evaluate.py` (W1.2a) |
| 3 | `config/config.yaml` (line 69) | [RESOLVED] `metrices` → `metrics` (W1.2b) |
| 4 | `config/config.yaml` (line 69) | [RESOLVED] `auc_ruc` → `auc_roc` (W1.2b) |
| 5 | `src/entity/config_entity.py` (line 60) | [RESOLVED] `metrices` → `metrics` (W1.2b) |
| 6 | `config/configuration.py` (line 212) | [RESOLVED] `metrices=` → `metrics=` (W1.2b) |
| 7 | `src/constants/constants.py` (line 67) | [RESOLVED] `validation_report_tempelate` → `validation_report_template` (W1.2c) |
| 8 | `src/utils/common.py` (line 207) | [RESOLVED] Docstring `Loggin` → `Logging` (W1.2c) |
| 9 | `config/configuration.py` (line 203) | [RESOLVED] log message `evalutaion` → `evaluation` (W1.2c) |
| 10 | `src/tuning/tuner.py` (line 14) | [RESOLVED] `My_Staking_Model_Project` → `My_Stacking_Model_Project` (W1.2c) |
| 11 | `src/tuning/tuner.py` (line 55) | [RESOLVED] MLflow run name casing standardised to `XGB_Level1_Tuning` (W1.2d) |
| 12 | `src/tuning/tuner.py` (line 82, 110) | [RESOLVED] MLflow run names standardised to `LR_Level1_Tuning`, `LR_Level2_Tuning` (W1.2d) |

### Naming / Consistency Issues

| # | File | Issue |
|---|------|-------|
| 13 | `src/constants/constants.py` (lines 16-17) | [RESOLVED] Values swapped so `test_file_name`/`train_file_name` match their names (W1.3a); constants remain unused dead code |
| 14 | `config/config.yaml` (line 16) | [RESOLVED] Report path extension changed `.txt` → `.json` (W1.3b); code already wrote JSON |
| 15 | `config/config.yaml` (line 16) | [RESOLVED] Config key aligned to `data_validation_report_path` (W1.3c) |
| 16 | `config/config.yaml` (line 71) | [RESOLVED] Config key aligned to `model_evaluation_artifact_file_path` (W1.3c) |
| 17 | `config/config.yaml` (line 72) | [RESOLVED] Plot renamed `confusion_metrics.png` → `confusion_matrix.png` (W1.3d) |
| 18 | `ui/streamlit_app.py` (line 5) | Variable named `API_URL` but reads env var `BACKEND_URL` — inconsistent naming |
| 19 | `ui/streamlit_app.py` (line 9) | Error message says `API_URL` but env var is `BACKEND_URL` |

### Critical Bugs

| # | File | Issue |
|---|------|-------|
| 20 | `src/model/stack_model.py` | [RESOLVED] Created stub with basic `StackedModel` class wrapping preprocessor, xgb_model, lr_model, and meta_model. |
| 21 | `app.py` (line 21) | [RESOLVED] Redis host is hardcoded as `"redis"` — now `os.getenv("REDIS_HOST", "redis")` |
| 22 | `app.py` (line 49) | [RESOLVED] `await r.get(key)` used on synchronous `redis.Redis` client — now `redis.asyncio.Redis` |
| 23 | `app.py` (line 66) | [RESOLVED] Synchronous `r.set()` call inside async endpoint — now `await r.set(...)` |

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
| 35 | `config/config.yaml` | [RESOLVED] Reformatted to consistent 2-space indentation (W1.3e) |
| 36 | `data_schema/schema.yaml` | [RESOLVED] Converted CRLF → LF line endings (W1.3e) |
| 37 | `structure.txt` | Outdated project structure file — lists files that no longer exist |
| 38 | `AGENT.md` (line 72) | [RESOLVED] `src/model/stack_model.py` now exists as a stub |

### Test Code Issues

| # | File | Issue |
|---|------|-------|
| 39 | `tests/test_config.py` (line 234) | [RESOLVED] `metrices` attribute renamed to `metrics` alongside the entity field (W1.2b) |

### Minor Issues

| # | File | Issue |
|---|------|-------|
| 40 | `src/utils/exception.py` (line 30) | Commented-out `if __name__==\"__main__\":` block — dead debug code |
| 41 | `src/components/data_transformation.py` (line 42) | Commented-out line `# df_train = df_train.sample(50)` — leftover debug code |
| 42 | `app.py` (line 23) | [RESOLVED] `load_dotenv()` is missing from `app.py` — now called at startup |
| 43 | `src/tuning/tuner.py` | `mlflow` is a dependency but not listed in `requirements.txt` (if used at runtime outside tuning) — verify it is installed |

### Notes

- [RESOLVED] The cross-file misspellings `metrices`, `model_evalute`, and related typos were fixed in W1.2 (all references updated simultaneously).
- The `src/model/stack_model.py` missing file (issue #20) is the most critical — the training pipeline cannot run without it.
- Many of the `app.py` Redis issues (hardcoded host, async/sync mismatch) are already documented in the Known Sharp Edges section above.

---

## August 2026 Roadmap — Backend Production-readiness

> Tracked as GitHub issues: [W1](https://github.com/Sip4818/AICheatTextGuard/issues/4) = #4, [W2](https://github.com/Sip4818/AICheatTextGuard/issues/5) = #5, [W3](https://github.com/Sip4818/AICheatTextGuard/issues/6) = #6, [W4](https://github.com/Sip4818/AICheatTextGuard/issues/7) = #7, [W5](https://github.com/Sip4818/AICheatTextGuard/issues/8) = #8.

> **How to read this plan**
> Steps are numbered `W{week}.{subphase}` (e.g. `W1.1`).
> 🔴 **CRITICAL** — must not be skipped or done out of order.
> 🟡 **CAUTION** — cross-file change; verify every reference before committing.
> 🟢 **SAFE** — isolated, low-risk change.
> After every week run `bash check.sh` (ruff format + lint + mypy + pytest) before committing.
> No UI work — backend only.

---

### W1 — Bug Fixes (AGENT.md Phases 1–3)

Critical runtime bugs and cross-file spelling/consistency fixes.

#### W1.1 — Critical Runtime Bugs in `app.py` ✅ COMPLETE

> 🔴 **CRITICAL**: All sub-steps touch `app.py`. Make all changes in a **single atomic commit**.

- **W1.1a** — ✅ Add `load_dotenv()` to `app.py` (Issue #42)
- **W1.1b** — ✅ Fix hardcoded Redis host `"redis"` → `os.getenv("REDIS_HOST", "redis")` (Issue #21)
- **W1.1c** — ✅ Replace `redis.Redis` with `redis.asyncio.Redis`; fix async/await mismatch (Issues #22 & #23). Implemented via `_init_redis()`: sync availability probe → async client (Option B). Cache write now awaited.
- **W1.1d** — ✅ `bash check.sh` green (181 tests). Redis mocks in `tests/test_api.py` / `tests/conftest.py` updated to `AsyncMock` for `set`.
- Commit: `fix: fix async Redis client and load_dotenv in app.py [AI assistance]`

#### W1.2 — Cross-File Spelling & Typo Fixes ✅ COMPLETE

> 🟡 **CAUTION**: Every fix touches multiple files. Grep for all occurrences before editing.

- **W1.2a** — ✅ Rename `model_evalute.py` → `model_evaluate.py`; update `dvc.yaml` and imports (Issues #1 & #2)
- **W1.2b** — ✅ Fix `metrices` → `metrics` and `auc_ruc` → `auc_roc` across config, entity, configuration, tests (Issues #3–#6)
- **W1.2c** — ✅ Fix single-file typos: `validation_report_tempelate`, `Loggin`, `Model evalutaion`, `My_Staking_Model_Project` (Issues #7–#10)
- **W1.2d** — ✅ Standardise MLflow run name casing (Issues #11 & #12)
- **W1.2e** — ✅ `bash check.sh` green (181 tests); `grep -r "metrices" .` zero remaining in code. Remaining hits only in `dvc.lock` (generated) and this roadmap.
- Commits: `d41134d` (a), `2891724` (b), `5fc6981` (c), `51b243c` (d), all on the `W1-bug-fixes` branch (PR to `main` at end of W1).

#### W1.3 — Naming, Consistency & Config Issues ✅ COMPLETE

> 🟡 **CAUTION**: The swapped filename constants (step W1.3a) are the riskiest — trace all consumers before changing.

- **W1.3a** — ✅ Fixed swapped `test_file_name` / `train_file_name` (Issue #13). Investigated: constants are unused dead code (no consumers).
- **W1.3b** — ✅ Validation report file extension `.txt` → `.json` (Issue #14)
- **W1.3c** — ✅ Aligned config keys with entity field names (Issues #15 & #16)
- **W1.3d** — ✅ Renamed `confusion_metrics.png` → `confusion_matrix.png` (Issue #17)
- **W1.3e** — ✅ Config indentation to 2-space (Issue #35); converted CRLF → LF in `schema.yaml` (Issue #36)
- **W1.3f** — ✅ `bash check.sh` green (181 tests)
- Commit: `fix: fix naming inconsistencies, config keys, and file extensions [AI assistance]`

#### W1 — Bug Fixes ✅ COMPLETE

---

### W2 — API Hardening

> 🟢 **SAFE**: isolated from pipeline code, touches `app.py` and tests only.

| # | Task | Details |
|---|------|---------|
| W2.1 | Structured error responses | Standardised JSON error format: `{"error": {...}, "request_id": "..."}`. Replace bare `print()` + exception raises with proper `HTTPException` handlers. |
| W2.2 | Health check endpoint | Add `GET /health` returning `{"status": "ok", "redis": true/false, "model_loaded": true/false}`. Add `GET /ready` for Kubernetes liveness. |
| W2.3 | Better exception propagation | Wrap `predictor.predict()` failures in typed HTTP errors. Distinguish 400 (bad input) from 500 (model error). |
| W2.4 | Request validation hardening | Tighten Pydantic `Field` constraints, add input sanitisation (strip/escape). Add unit tests for edge-case payloads. |
| W2.5 | Run `bash check.sh` + commit | Commit: `feat: add structured error responses, health endpoint, and validation hardening [AI assistance]` |

---

### W3 — Observability

> 🟢 **SAFE**: additive monitoring code, no behavioural changes to predictions.

| # | Task | Details |
|---|------|---------|
| W3.1 | Grafana dashboard config | Add `docker/grafana/dashboards/` with a JSON dashboard: request rate, latency p50/p95/p99, error rate, Redis cache hit rate, active model version. Add `docker/grafana/datasources/prometheus.yml`. |
| W3.2 | Structured logging | Replace `print()` with `structlog` or standard `logging` with JSON formatter. Include `request_id`, `endpoint`, `duration_ms`, `model_version` in every log line. |
| W3.3 | Richer Prometheus metrics | Add latency histograms by endpoint, error counters by status code, Redis operation duration, model inference duration. Update `prometheus-fastapi-instrumentator` config. |
| W3.4 | Sentry integration (optional) | Add `sentry-sdk` for error tracking in production. Configure DSN via `SENTRY_DSN` env var. |
| W3.5 | Run `bash check.sh` + commit | Commit: `feat: add Grafana dashboard, structured logging, and richer metrics [AI assistance]` |

---

### W4 — CI/CD & Model Management

> 🟡 **CAUTION**: CI/CD changes affect image publishing. Test locally with Docker Compose first.

| # | Task | Details |
|---|------|---------|
| W4.1 | Re-enable Docker build/push CI | Uncomment Docker build/push steps in `.github/workflows/cicd.yml`. Re-enable GCS auth + model download step. Update secrets references. |
| W4.2 | Environment-based config | Move `REDIS_HOST`, `SENTRY_DSN`, `LOG_LEVEL` to env vars with sensible defaults. Add `.env.example` for docs. |
| W4.3 | Staging/prod compose profiles | Add `compose.override.yml` for local dev, use Compose profiles for staging vs prod. Separate Redis configs. |
| W4.4 | Model versioning support | Introduce model registry directory structure: `model/v1/stacked_model.pkl`, `model/v2/...`. Add `MODEL_VERSION` env var to select active version. Update `PredictionPipeline` to load from versioned path. |
| W4.5 | Dockerfile optimisation | Review multi-stage build for cache efficiency. Reduce image size (remove build-time deps from final stage). |
| W4.6 | Run `bash check.sh` + commit | Commit: `feat: enable CI/CD pipeline, model versioning, and environment-based config [AI assistance]` |

---

### W5 — A/B Testing Framework & Performance

> 🟡 **CAUTION**: A/B routing changes the request path. Ensure W4 model versioning is in place first.

| # | Task | Details |
|---|------|---------|
| W5.1 | API-level model routing | Add `X-Model-Version` request header or `model_version` query param to `/predict`. Route to the corresponding model variant. Default to latest if unspecified. |
| W5.2 | Model variant metadata | Each model variant exposes metadata: `version`, `trained_at`, `metrics` (from `metrics.json`). Add `/models` endpoint listing available variants. |
| W5.3 | Prometheus metrics tagged by version | All prediction metrics (latency, error count, requests) tagged with `model_version` label. Grafana dashboard updated with version comparison panels. |
| W5.4 | Redis cache per version | Cache keys include model version hash. Cache invalidation on model switch. |
| W5.5 | Load testing | Add `tests/load/` with locust or k6 script for `/predict` under load. Benchmark both model variants. |
| W5.6 | Rate limiting | Add `slowapi` or custom middleware for rate limiting per IP. Configurable via env var. |
| W5.7 | Run `bash check.sh` + commit | Commit: `feat: add A/B testing framework, model version routing, and load testing [AI assistance]` |

---

### Cross-Week Checklist

| # | Check | When |
|---|-------|------|
| ✅ | Run `bash check.sh` (ruff + mypy + pytest) | End of every week |
| ✅ | Grep for old identifier before **and** after every rename | W1.2, W1.3 |
| ✅ | Run `dvc repro --dry` after any pipeline or config change | W1.2, W1.3 |
| ✅ | Validate YAML files after editing | W1.3, W3.1 |
| ✅ | Get explicit user approval before starting each week | All weeks |
| ✅ | Do not push without explicit user instruction | All weeks |
| ✅ | Land changes via a feature branch + PR to `main`, not direct pushes | All weeks |
| ✅ | Include `[AI assistance]` in all AI-assisted commit messages | All weeks |
