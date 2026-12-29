# Stage 1: Build React + Vite frontend
FROM node:22-alpine AS frontend-builder
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python FastAPI runtime serving API + built SPA
FROM python:3.12-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    USE_ONNX=true

ARG RELEASE_TAG=v1.0.0
ARG RELEASE_BASE=https://github.com/solmon2004/Multi-modal-AI-8-Puzzle-Solver-with-Neural-Network-and-LLM-Integration/releases/download/${RELEASE_TAG}

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY configs ./configs
COPY data/samples ./data/samples
COPY data/manifests ./data/manifests
COPY docs ./docs
COPY models ./models
COPY --from=frontend-builder /web/dist ./frontend/dist

RUN if [ ! -f models/best_model.onnx ]; then \
      curl -fSL "${RELEASE_BASE}/best_model.onnx" -o models/best_model.onnx && \
      curl -fSL "${RELEASE_BASE}/best_model.pt" -o models/best_model.pt && \
      curl -fSL "${RELEASE_BASE}/temperature.json" -o models/temperature.json; \
    fi

RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-deps -e .

EXPOSE 8000
CMD ["sh", "-c", "uvicorn multimodal_ai_8_puzzle_solver.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
