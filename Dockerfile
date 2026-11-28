
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY app/ ./app/

# Copy model and configuration
COPY models/ ./models/
COPY params.yaml ./params.yaml

# Python configuration
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

# API port
EXPOSE 8000

# Start FastAPI
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
