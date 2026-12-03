# ============================================================
# PURPOSE: SHOPVERSE CHURN API IMAGE
# ============================================================
# 1. Base image: same Python minor version as training (see Step 1)
FROM python:3.11-slim

# 2. Python settings: no .pyc files, print logs immediately
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 3. All following commands run in /app
WORKDIR /app

# 4. Install the pinned libraries (cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the API code and the serialized model
COPY main.py schemas.py ./
COPY model/ ./model/

# 6. Run as a normal user, not root, with a writable logs folder
RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

# 7. Default settings (can be overridden at run time) -- no secrets here
ENV MODEL_DIR=/app/model \
    PREDICTION_LOG=/app/logs/predictions.jsonl \
    THRESHOLD=0.5

# 8. Document the port and start the API
EXPOSE 8000
ARG GIT_SHA=dev
ENV GIT_SHA=$GIT_SHA
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
