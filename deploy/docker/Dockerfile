FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md* ./
COPY cloud2local ./cloud2local
RUN pip install --no-cache-dir . && useradd -u 1000 -m c2l
USER 1000
ENV C2L_HOME=/data
CMD ["c2l-mcp", "--http", "--host", "0.0.0.0", "--port", "8894"]
