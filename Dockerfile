FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY deploy/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy deploy folder (backend + frontend)
COPY deploy/ .

# Expose port
EXPOSE 8000

# Non-root user
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
