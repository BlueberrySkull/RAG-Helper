# Образ приложения: работает и в Hugging Face Spaces (Docker Space),
# и на любом другом хостинге контейнеров.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf

# libgomp1 нужен llama.cpp (OpenMP), в slim-образе его нет.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch ставим отдельно CPU-сборкой: версия с PyPI тянет ~2.5 ГБ библиотек CUDA,
# которые на бесплатном CPU-хостинге не нужны.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# На PyPI у llama-cpp-python только исходники (сборка не укладывается в лимит
# времени сборки Space), поэтому берём готовое manylinux-колесо из индекса
# автора. Версии >=0.3 там собраны под musl (Alpine) и в Debian-образе не
# загружаются, поэтому зафиксирована 0.2.62 — последняя с glibc-колесом.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# Модели скачиваются при сборке, чтобы контейнер стартовал уже с весами на диске
# (при старте качать 2.9 ГБ с HF пришлось бы при каждом холодном запуске).
COPY scripts/ scripts/
RUN python scripts/download_models.py

COPY knowledge_base/ knowledge_base/
COPY rag_core.py app.py ./

EXPOSE 7860
CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
