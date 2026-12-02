# Multi-stage build: install deps and train in the builder, ship a slim runtime
# image that only needs the trained artifact + serving deps.
FROM python:3.11-slim AS builder

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

COPY src ./src
ENV PYTHONPATH=/app/src
# Train during the build so the image ships with a ready model artifact.
RUN python -m mlservice.train

# --- runtime ---
FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY --from=builder /install /usr/local
COPY --from=builder /app/src ./src
COPY --from=builder /app/models ./models

RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "mlservice.app:app", "--host", "0.0.0.0", "--port", "8000"]
