"""Публикует приложение в Hugging Face Space (Docker Space).

Запускается из CI после успешных тестов, но работает и локально:

    HF_TOKEN=hf_... HF_SPACE=username/bdd-assistant python deploy/push_to_hf_space.py

Space собирается из Dockerfile: модели скачиваются при сборке образа, поэтому
в Space попадает только код приложения.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent

# Что копируем в Space: приложение и всё, что нужно для сборки образа.
# wheelhouse/ с колесом llama-cpp-python (0.3.19, glibc) собирается в CI
# (job build_wheel) и передаётся сюда артефактом.
FILES = ["Dockerfile", "app.py", "rag_core.py", "requirements.txt"]
DIRS = ["knowledge_base", "scripts", "wheelhouse"]
SPACE_README = ROOT / "deploy" / "space_README.md"


def build_staging_dir(staging: Path) -> None:
    """Собирает папку с файлами Space (README.md с метаданными лежит в deploy/)."""
    for name in FILES:
        shutil.copy2(ROOT / name, staging / name)
    for name in DIRS:
        shutil.copytree(ROOT / name, staging / name)
    shutil.copy2(SPACE_README, staging / "README.md")


def main() -> int:
    token = os.environ.get("HF_TOKEN", "").strip()
    space_id = os.environ.get("HF_SPACE", "").strip()
    if not token or not space_id:
        print(
            "::warning::HF_TOKEN или HF_SPACE не заданы - деплой в Hugging Face "
            "Space пропущен (см. README, раздел «Деплой»)."
        )
        return 0

    api = HfApi(token=token)
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        build_staging_dir(staging)
        api.upload_folder(
            folder_path=str(staging),
            repo_id=space_id,
            repo_type="space",
            commit_message="Обновить приложение из GitHub Actions",
            # без этого файлы, удалённые из репозитория, остались бы в Space
            delete_patterns="*",
        )

    print(f"Готово: https://huggingface.co/spaces/{space_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
