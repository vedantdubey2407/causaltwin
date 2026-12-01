# Hugging Face Space build: fetches the public GitHub repo, then builds exactly like the root Dockerfile.
# To deploy a newer commit: Space settings -> "Factory rebuild". REF can be a branch or a tag.

FROM node:20-slim AS src
ARG REPO=https://github.com/vedantdubey2407/causaltwin.git
ARG REF=main
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "$REF" "$REPO" /src
WORKDIR /src/frontend
RUN npm ci --no-audit --no-fund && npm run build

FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 \
    CAUSALTWIN_CACHE_DIR=/app/.cache MPLCONFIGDIR=/tmp/mpl
RUN useradd -m -u 1000 user
WORKDIR /app
COPY --from=src /src/requirements.txt .
RUN pip install -r requirements.txt
COPY --from=src /src/backend backend
COPY --from=src /src/configs configs
COPY --from=src /src/scripts scripts
COPY --from=src /src/experiments/results experiments/results
COPY --from=src /src/frontend/dist frontend/dist
RUN PYTHONPATH=backend python -W ignore scripts/prewarm_demo.py && chown -R user /app
USER user
EXPOSE 7860
CMD ["sh", "-c", "uvicorn causaltwin.api.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-7860}"]
