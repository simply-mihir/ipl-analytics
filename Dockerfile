FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY models/ ./models/
COPY data/processed/ ./data/processed/

RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 8501 8000

# Default: Streamlit dashboard. Override CMD to run FastAPI:
#   docker run -p 8000:8000 <image> uvicorn src.api:app --host 0.0.0.0 --port 8000
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
