# Serving image: API + Kafka worker + replay. No torch/GNN here; only the LightGBM path is served.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]"

RUN useradd --create-home app
USER app
ENV PYTHONUNBUFFERED=1 MODEL_DIR=/models
EXPOSE 8000 9100
CMD ["ringbreaker", "serve", "--host", "0.0.0.0"]
