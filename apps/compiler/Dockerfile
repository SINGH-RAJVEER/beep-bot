FROM python:3.11-slim

WORKDIR /app

# Install uv from its official image — avoids pip network issues
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

COPY pyproject.toml uv.lock ./
# Install only deps first (project src not needed yet — better layer caching)
RUN uv sync --no-dev --frozen --no-install-project

COPY src/ ./src/
COPY data/euphemism_dict.json ./data/euphemism_dict.json
COPY main.py .

# Trained model is mounted at /app/output at runtime via docker-compose volume
ENV ADAPTER_PATH=/app/output/bart-detox-childfriendly/final_adapter
ENV DICT_PATH=/app/data/euphemism_dict.json

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
