FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Runtime deps only (no Jupyter / test tooling in the image)
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY models/ ./models/
COPY data/processed/ ./data/processed/

RUN pip install --no-cache-dir --no-deps -e . \
    && useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,os,sys; p=os.environ.get('HEALTH_PORT','8501'); u='http://localhost:%s/%s' % (p, '_stcore/health' if p=='8501' else 'health'); sys.exit(0 if urllib.request.urlopen(u).status==200 else 1)"

# Default: Streamlit dashboard. Override CMD to run FastAPI (see docker-compose.yml):
#   docker run -e HEALTH_PORT=8000 -p 8000:8000 <image> uvicorn src.api:app --host 0.0.0.0 --port 8000
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
