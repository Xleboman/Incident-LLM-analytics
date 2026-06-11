
from __future__ import annotations

from pathlib import Path

from loguru import logger

from config import (
    LOCAL_LLM_GGUF_FILE,
    LOCAL_LLM_HF_FILENAME,
    LOCAL_LLM_HF_REPO,
    LLM_MODELS_DIR,
)

def gguf_path() -> Path:
    return LLM_MODELS_DIR / LOCAL_LLM_GGUF_FILE

def model_ready() -> bool:
    path = gguf_path()
    return path.is_file() and path.stat().st_size > 10_000_000

def download_gguf_model(*, force: bool = False) -> Path:
    path = gguf_path()
    LLM_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if model_ready() and not force:
        logger.info("GGUF уже на диске: {}", path)
        return path

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError("pip install huggingface_hub") from exc

    logger.info("Скачивание {} → {}", LOCAL_LLM_HF_REPO, path)
    downloaded = hf_hub_download(
        repo_id=LOCAL_LLM_HF_REPO,
        filename=LOCAL_LLM_HF_FILENAME,
        local_dir=str(LLM_MODELS_DIR),
        local_dir_use_symlinks=False,
    )
    resolved = Path(downloaded)
    if resolved != path and resolved.is_file():
        resolved.replace(path)
    if not model_ready():
        raise FileNotFoundError(f"Модель не скачалась: {path}")
    logger.info("GGUF сохранена: {} ({:.0f} МБ)", path, path.stat().st_size / 1_048_576)
    return path

def ensure_gguf_model() -> Path:
    if model_ready():
        return gguf_path()
    return download_gguf_model()
