# Heart Disease Prediction — MLOps Pipeline

An educational ML training, model registry and serving project. **Not intended for medical diagnosis.**

## Architecture

- MLflow: experiment tracking, SQLite database and artifact storage.
- Training script: trains eight classifiers, registers every candidate as a new model version, selects the highest validation F1 and promotes the verified winner as `champion` after evaluating it on a separate test split.
- FastAPI: starts after successful training and loads `models:/heart_disease_prediction@champion`.

The database and artifacts persist in the `mlflow-data` Docker volume. Each training cycle adds eight versions and keeps the previous ones. Avoid `docker compose down -v` if you want to retain them. Only localhost ports are exposed.

## Run

Start Docker Desktop, then in the repository root:

```bash
docker compose up --build
```

Demo interface: http://localhost:8000 (train and predict buttons). MLflow UI: http://localhost:5000. API documentation: http://localhost:8000/docs.

Retrain using `docker compose run --rm training-script`, then reload the deployed model using `docker compose restart fastapi`.

## Local development

Install Python 3.12 and Poetry 2.5.1:

```bash
poetry env use 3.12
poetry lock
poetry check --lock
poetry sync
poetry run ruff check .
poetry run ruff format --check .
poetry run mypy
poetry run pytest -q
poetry run pre-commit install
poetry run pre-commit run --all-files
```

Regenerate the Poetry lock once after dependency changes and commit the regenerated file. Do not edit it manually. On subsequent setup, use `poetry sync`. The virtual environment is created inside `.venv` and excluded from version control; the dependency manifest, lock and Poetry configuration belong in version control.

GitHub Actions checks dependencies, lint, formatting, types, unit and integration tests, and Docker API smoke tests on pushes and pull requests.

## Dataset and models

There are 1025 entries in `data/heart.csv`, with 302 unique rows. Duplicate rows are removed before a stratified train/validation/test split (approximately 60/20/20). Validation F1 selects the winner. Independent test metrics are logged for the winner with a `test_` prefix.

See `scripts/config.yaml` for the eight models and their hyperparameters.

## API

- GET `/`: Russian-language demo interface.
- POST `/train`: start training in the background and reload the model on success.
- GET `/train/status`: training status.
- GET `/health`: model readiness.
- POST `/predict`: binary classifier output; inspect the request schema in Swagger.
- `poetry run python -m API.request_check`: HTTP smoke test.

Use `MLFLOW_TRACKING_URI` to configure the tracking server. Use `MLFLOW_MODEL_URI` to override the default registered model alias.

See the Russian README for local startup commands, file layout and limitations. This is a local learning environment; public deployment requires authentication, TLS, monitoring and further validation.

If a lock file is outdated, CI regenerates it with Poetry and uploads the result as the `updated-poetry-lock` artifact. Download and commit the regenerated file to restore reproducible installs.
