FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app && useradd --system --gid app --create-home app

COPY requirements_fasapi.txt .
RUN pip install --no-cache-dir -r requirements_fasapi.txt
COPY API/ API/
COPY common/ common/
COPY scripts/ scripts/
COPY data/heart.csv data/

USER app
EXPOSE 8000
CMD ["uvicorn", "API.server:app", "--host", "0.0.0.0", "--port", "8000"]
