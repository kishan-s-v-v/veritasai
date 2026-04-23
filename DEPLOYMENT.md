# VeritasAI — Deployment Guide

## Quick Start (Local)

```bash
python start.py
```
Opens http://localhost:8000 automatically.

Or manually:
```bash
cd deploy/
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## Docker

```bash
docker compose up -d
# App at http://localhost:8000
```

## Render.com (free, auto-deploy)

1. Push repo to GitHub
2. Render → New → Web Service → connect repo
3. `render.yaml` auto-detected → Deploy
4. Live at `https://your-app.onrender.com`

## Architecture

```
deploy/static/index.html  ← Frontend (served by FastAPI at /)
deploy/main.py            ← FastAPI backend (serves frontend + API)
deploy/requirements.txt   ← Python deps
Dockerfile                ← Docker build (COPY deploy/ → /app)
docker-compose.yml        ← Docker Compose config
start.py                  ← Local launcher (installs deps, opens browser)
```

## API Endpoints

| Method | Path              | Description                     |
|--------|-------------------|---------------------------------|
| GET    | `/`               | Frontend UI                     |
| GET    | `/health`         | Health check + model status     |
| GET    | `/stats`          | Dataset + architecture stats    |
| POST   | `/predict`        | Single article prediction       |
| POST   | `/predict/batch`  | Batch prediction (up to 50)     |
| GET    | `/predict/examples` | Example inputs               |
| GET    | `/model/status`   | Model load status               |
| GET    | `/docs`           | Swagger UI                      |

## Notes

- Runs in **rule-based mode** by default (no GPU needed)
- Neural mode: place `best_model.pt` in `project/outputs/checkpoints/`
- Frontend auto-detects API URL (no hardcoded localhost)
