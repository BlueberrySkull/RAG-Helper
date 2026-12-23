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

# Готовые linux-колёса llama-cpp-python 0.3.19 в индексе автора собраны под
# musl (Alpine) и в Debian-образе не загружаются, а сборка из исходников не
# укладывается в лимит времени сборки Space (30 минут). Поэтому колесо
# собирается заранее в GitHub Actions (job build_wheel) и кладётся в wheelhouse/.
COPY requirements.txt .
RUN grep -vi '^llama-cpp-python' requirements.txt > /tmp/requirements.txt \
    && pip install --no-cache-dir -r /tmp/requirements.txt

COPY wheelhouse/ /app/wheelhouse/
RUN pip install --no-cache-dir /app/wheelhouse/*.whl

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
