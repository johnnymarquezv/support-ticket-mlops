FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN python -m pip install --no-cache-dir --upgrade pip

COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir .

COPY models ./models
COPY feature_repo ./feature_repo

EXPOSE 8000
CMD ["uvicorn", "ticket_triage_mlops.api:app", "--host", "0.0.0.0", "--port", "8000"]
