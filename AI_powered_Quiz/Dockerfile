FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Set default port to 8003
ENV PORT=8003
EXPOSE 8003

# Run the app.main module
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port 8003"]
