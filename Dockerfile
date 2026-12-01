# CausalTwin: API + dashboard in one image. Runs on Hugging Face Spaces (port 7860), Render or Cloud Run ($PORT).
# Needs about 2 GB of RAM. Build: docker build -t causaltwin .   Run: docker run -p 7860:7860 causaltwin

FROM node:20-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 \
    CAUSALTWIN_CACHE_DIR=/app/.cache MPLCONFIGDIR=/tmp/mpl
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY backend backend
COPY configs configs
COPY scripts scripts
COPY experiments/results experiments/results
COPY --from=web /web/dist frontend/dist
# Precompute the default demo for each scenario (deterministic; only makes first load fast).
RUN PYTHONPATH=backend python -W ignore scripts/prewarm_demo.py && chown -R user /app
USER user
EXPOSE 7860
CMD ["sh", "-c", "uvicorn causaltwin.api.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-7860}"]
