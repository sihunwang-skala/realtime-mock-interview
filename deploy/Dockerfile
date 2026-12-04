# Build from ai/qa-lab:  docker build -f deploy/Dockerfile -t qa-service .
FROM python:3.12-slim
WORKDIR /app
# ffmpeg: each evaluator speaks at their own speed
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY deploy/requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt
# only the code: never .env, data/ or results/
COPY qa_lab ./qa_lab
RUN useradd --system --uid 10001 qa
USER 10001
ENV PYTHONUNBUFFERED=1 QA_HOST=0.0.0.0 QA_PORT=8080 QA_USAGE_FILE=/tmp/openai_usage.json
EXPOSE 8080
CMD ["python", "-m", "qa_lab.service"]
