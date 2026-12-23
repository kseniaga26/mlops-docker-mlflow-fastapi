FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app && useradd --system --gid app --create-home app

COPY requirements_script_training.txt .
RUN pip install --no-cache-dir -r requirements_script_training.txt
COPY scripts/ scripts/
COPY common/ common/
COPY data/heart.csv data/

USER app
CMD ["python", "-m", "scripts.train"]
