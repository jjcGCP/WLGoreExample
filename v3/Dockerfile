# W. L. Gore Patent Funnel FastAPI container for Google Cloud Run
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    GORE_DEMO_EXPORT_DIR=/tmp/gore_exports \
    PORT=8080

WORKDIR /app

# Create least-privilege non-root runtime user
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser \
    && mkdir -p /tmp/gore_exports \
    && chown -R appuser:appgroup /app /tmp/gore_exports

COPY requirements-cloud.txt /app/requirements-cloud.txt
RUN pip install --no-cache-dir -r /app/requirements-cloud.txt

COPY --chown=appuser:appgroup src /app/src
COPY --chown=appuser:appgroup briefs /app/briefs

USER appuser
EXPOSE 8080

# Cloud Run injects PORT and routes ingress strictly inside the managed sandbox
CMD ["sh", "-c", "exec uvicorn gore_demo.asgi:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
