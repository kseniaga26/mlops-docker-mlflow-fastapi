import os

import httpx

from common.schema import InputPatient


def main() -> None:
    base_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
    patient = InputPatient(
        age=55,
        sex=1,
        cp=0,
        trestbps=160,
        chol=289,
        fbs=0,
        restecg=0,
        thalach=145,
        exang=1,
        oldpeak=0.8,
        slope=1,
        ca=1,
        thal=3,
    )
    with httpx.Client(base_url=base_url, timeout=15) as client:
        health = client.get("/health")
        health.raise_for_status()
        print(health.json())
        response = client.post("/predict", json=patient.model_dump())
        response.raise_for_status()
        print(response.json())


if __name__ == "__main__":
    main()
