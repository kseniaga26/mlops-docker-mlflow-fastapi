FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements_mlflow.txt .
RUN pip install --no-cache-dir -r requirements_mlflow.txt \
    && groupadd --system app \
    && useradd --system --gid app --create-home app \
    && mkdir -p /var/lib/mlflow/artifacts \
    && chown -R app:app /var/lib/mlflow

USER app
EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "sqlite:////var/lib/mlflow/mlflow.db", "--artifacts-destination", "/var/lib/mlflow/artifacts", "--serve-artifacts", "--allowed-hosts", "localhost:*,127.0.0.1:*,mlflow:5000"]
