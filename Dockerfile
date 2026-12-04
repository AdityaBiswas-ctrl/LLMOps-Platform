FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-train.txt ./
RUN pip install --no-cache-dir -r requirements-train.txt
COPY src ./src
COPY params.yaml ./
# Mount the trained adapter at /app/models/lora-adapter (see docker-compose.yml)
ENV BACKEND=finetuned
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "src.server.main:app", "--host", "0.0.0.0", "--port", "8000"]
