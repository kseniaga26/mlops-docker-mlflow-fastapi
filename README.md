# Heart Disease Prediction — MLOps Pipeline

Учебный ML-проект: обучение моделей, регистрация лучшего результата и обслуживание предсказаний через API. **Не предназначен для медицинской диагностики.**

## Архитектура

1. **MLflow (:5000)** — tracking server, SQLite и хранилище артефактов.
2. **training-script** — последовательно обучает восемь классификаторов, логирует параметры и метрики, регистрирует все модели отдельными версиями и выбирает модель по F1 на validation-выборке. Проверяет победителя на отдельной test-выборке и назначает алиас `champion` после проверки загрузки и предсказания.
3. **FastAPI (:8000)** — ждёт успешного завершения обучения, при старте загружает `models:/heart_disease_prediction@champion` и обслуживает запросы.

MLflow хранит состояние в Docker volume `mlflow-data`. API скачивает модель через MLflow HTTP API; общий том с FastAPI не нужен. Порты опубликованы только на localhost.

## Запуск в Docker

Запустите Docker Desktop, перейдите в корень репозитория и выполните:

```bash
docker compose up --build
```

- Веб-интерфейс: http://localhost:8000 (кнопки обучения и предсказания)
- MLflow UI: http://localhost:5000
- Swagger: http://localhost:8000/docs
- Health: http://localhost:8000/health

В веб-интерфейсе нажмите «Обучить модель» для повторного обучения, затем «Получить предсказание» для первой строки учебного датасета. FastAPI запускает тот же скрипт обучения отдельным процессом и автоматически загружает новую модель; прямой доступ к Docker не требуется. При заданном фиксированном MLFLOW_MODEL_URI загрузится именно указанная версия.

Для повторного обучения из терминала выполните `docker compose run --rm training-script`, затем `docker compose restart fastapi`. API считывает алиас при старте и не меняет модель посреди запроса.

Для остановки без удаления модели и истории: `docker compose down`.

### История Model Registry

Каждый успешный запуск добавляет 8 версий к зарегистрированной модели `heart_disease_prediction`. Предыдущие версии не удаляются. В MLflow откройте Models → heart_disease_prediction, чтобы увидеть номера версий, имя алгоритма, F1 и идентификатор цикла обучения (теги). Алиас `champion` указывает на победителя последнего успешного цикла, а не обязательно на версию с самым большим номером. Не используйте `docker compose down -v`, если хотите сохранить историю: эта команда удаляет том MLflow.

## Локальная разработка: Python и Poetry

Используется Python **3.12** и Poetry **2.5.1**. Установите их перед выполнением команд. В Windows:

```powershell
py -3.12 -m pip install --user poetry==2.5.1
poetry env use 3.12
poetry lock
poetry check --lock
poetry sync
```

**Важно:** после обновления зависимостей нужно один раз пересоздать `poetry.lock` командой `poetry lock`. Обновлённый файл фиксирует версии; в дальнейшем для воспроизводимой установки достаточно `poetry sync`. Не редактируйте lock-файл вручную.

Настройка `poetry.toml` создаёт окружение `.venv` внутри проекта. В GitHub хранятся `pyproject.toml`, `poetry.lock`, `poetry.toml` и конфиги проверок, но не папка `.venv` и не секреты. Файл `environment.yml` оставлен как альтернативное Conda-окружение; для разработки рекомендуется Poetry.

### Проверки и pre-commit

```bash
poetry run ruff check .
poetry run ruff format --check .
poetry run mypy
poetry run pytest -q
poetry run pre-commit install
poetry run pre-commit run --all-files
```

Ruff проверяет и форматирует код; mypy выполняет статическую проверку типов. Pytest проверяет API без фонового сервера, пайплайны и регистрацию модели в локальном MLflow. Хуки используют инструменты из Poetry-окружения.

GitHub Actions (`.github/workflows/ci.yml`) запускает проверки при push и pull request, а также собирает Docker-стек и проверяет API. Если lock-файл устарел, CI создаёт его заново командой `poetry lock` и публикует артефакт `updated-poetry-lock`. Скачайте его из результатов запуска GitHub Actions, замените локальный `poetry.lock` и сохраните обновлённый файл в репозитории. При актуальном lock-файле CI использует его без изменений.

## Запуск без Docker

В отдельных терминалах с Poetry:

```bash
poetry run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --serve-artifacts --artifacts-destination ./mlartifacts
poetry run python -m scripts.train
poetry run uvicorn API.server:app --host 127.0.0.1 --port 8000
```

Вторую команду запускайте после готовности MLflow, третью — после завершения обучения. API и обучение используют переменную `MLFLOW_TRACKING_URI` (по умолчанию `http://127.0.0.1:5000`). Чтобы загрузить конкретную версию, установите `MLFLOW_MODEL_URI`, например `models:/heart_disease_prediction/2`. Если обучение выпускает модель под другим именем через `MLFLOW_MODEL_NAME`, задайте соответствующий URI для API.

## API

- `GET /` — русскоязычный веб-интерфейс.
- `POST /train` — обучение в фоне и загрузка модели после успеха.
- `GET /train/status` — текущее состояние обучения.
- `GET /health` — готовность загруженной модели.
- `POST /predict` — предсказание бинарного класса, например `{"prediction": 1}`. Значение зависит от модели и входных данных.
- `python -m API.request_check` — ручная проверка API (в Poetry: `poetry run python -m API.request_check`).

Схема входных признаков и тестовые примеры доступны в Swagger и `common/schema.py`. Некорректный запрос возвращает HTTP 422.

## Данные и модели

`data/heart.csv` — набор данных Heart Disease, 1025 строк, из которых 302 уникальны. Повторы удаляются до стратифицированного разбиения примерно 60/20/20 (train/validation/test). Предобработка обучается только на train; F1 для выбора модели считается на validation, а метрики победителя на test сохраняются с префиксом `test_`.

Модели и гиперпараметры задаются в `scripts/config.yaml`: Decision Tree, Random Forest, Logistic Regression, SVC, Gradient Boosting, XGBoost, KNN, MLP.

## Структура

- `API/` — FastAPI, ручной smoke-test, Dockerfile.
- `common/` — общие признаки и схема данных.
- `scripts/` — обучение и регистрация, конфигурация моделей, Dockerfile.
- `tests/` — тесты API, обучения и Model Registry.
- `Docker-compose.yaml`, `Dockerfile` — оркестрация, образ MLflow.
- `requirements_*.txt` — прямые зависимости Docker-сервисов; версии основных ML-библиотек согласованы с Poetry.
- `pyproject.toml`, `poetry.lock`, `poetry.toml` — зависимости, инструменты и локальное окружение.

## Ограничения

Это локальный учебный стенд, не готовая медицинская система. Для реальной эксплуатации потребуются аутентификация, HTTPS, мониторинг, внешняя БД и хранилище артефактов, проверка данных и модели на независимой выборке, резервное копирование.
