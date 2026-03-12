FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[dev]"

COPY . .
RUN pip install -e .

EXPOSE 8000

CMD ["uvicorn", "nightrun.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
