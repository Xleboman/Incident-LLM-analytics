

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm_assets import download_gguf_model, gguf_path, model_ready

def main() -> None:
    if model_ready():
        print(f"Модель уже есть: {gguf_path()}")
        return
    path = download_gguf_model()
    print(f"Готово: {path}")

    if __name__ == "__main__":
        main()
