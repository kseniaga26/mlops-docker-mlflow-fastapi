FROM python:3.12.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY monitoring/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY monitoring ./monitoring
COPY data/heart.csv data/heart.csv

EXPOSE 8001

CMD ["python", "-m", "monitoring.monitor"]
