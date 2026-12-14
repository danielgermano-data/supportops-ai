FROM python:3.12-slim
WORKDIR /app
COPY requirements.lock requirements-integrations.txt ./
RUN pip install --no-cache-dir -r requirements.lock -r requirements-integrations.txt
COPY src ./src
COPY data/knowledge.json ./data/knowledge.json
COPY web ./web
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
USER 65534:65534
CMD ["python", "-m", "supportops.mcp_server"]
