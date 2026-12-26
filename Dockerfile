FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HOME=/cache/huggingface \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 ANONYMIZED_TELEMETRY=False \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false DB_FOLDER=/storage/db DATA_FOLDER=/data

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 chatbot \
    && install -d -o chatbot -g chatbot /storage/db /cache/huggingface /data

WORKDIR /app
COPY requirements.txt .
# Resolve torch's dependencies from PyPI, keeping its CPU build mandatory.
RUN python -m pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu \
    && python -m pip install --no-cache-dir torch==2.9.1+cpu -r requirements.txt \
    && python -m pip check

COPY app.py config.py ingest.py rag.py container_entry.py ./
USER chatbot
EXPOSE 8501
HEALTHCHECK --interval=20s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).read()"]
ENTRYPOINT ["python", "container_entry.py"]
CMD ["streamlit", "run", "app.py", "--server.headless=true", "--server.address=0.0.0.0", "--server.port=8501"]
