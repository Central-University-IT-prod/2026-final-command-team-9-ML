FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY app/ ./app/
COPY data/ ./data/

ENV HAND_STRENGTH_MODEL_PATH=/app/data/hand_strength_model.pkl
ENV ENGAGEMENT_MODEL_PATH=/app/data/engagement_model.pkl
ENV PORT=8001
ENV LOG_LEVEL=info

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
