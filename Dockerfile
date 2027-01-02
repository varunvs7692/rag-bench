FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/appuser

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir -e . \
    && groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/appuser --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/.rag_runs /home/appuser/.cache \
    && chown -R 1000:1000 /app /home/appuser

USER 1000:1000
EXPOSE 8001
CMD ["ragbench", "serve", "--host", "0.0.0.0", "--port", "8001"]
