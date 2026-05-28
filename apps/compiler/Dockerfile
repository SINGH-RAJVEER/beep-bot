FROM python:3.11-slim

WORKDIR /app

RUN pip install uv --no-cache-dir

COPY pyproject.toml uv.lock ./
RUN uv sync --no-dev --frozen

COPY src/ ./src/
COPY data/euphemism_dict.json ./data/euphemism_dict.json
COPY main.py .

# Trained model is mounted at /app/output at runtime via docker-compose volume
ENV ADAPTER_PATH=/app/output/bart-detox-childfriendly/final_adapter
ENV DICT_PATH=/app/data/euphemism_dict.json

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
