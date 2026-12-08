FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY atlas ./atlas
COPY eval ./eval
COPY models ./models
RUN pip install --no-cache-dir ".[llm]"
ENV ATLAS_DB=/data/atlas.db
VOLUME ["/data"]
EXPOSE 8000
CMD ["sh", "-c", "python -m atlas.cli init && python -m atlas.cli serve --host 0.0.0.0 --port 8000"]
