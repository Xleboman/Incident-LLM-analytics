from __future__ import annotations

from typing import Any

from loguru import logger

from config import (
    LOCAL_LLM_BATCH_SIZE,
    LOCAL_LLM_MAX_NEW_TOKENS,
    LOCAL_LLM_N_BATCH,
    LOCAL_LLM_N_CTX,
    LOCAL_LLM_N_THREADS,
    LOCAL_LLM_TEXT_MAX_CHARS,
    LOCAL_LLM_TEMPERATURE,
)
from src.device_utils import gpu_status_label, llm_gpu_layers, llm_on_gpu
from src.llm_assets import ensure_gguf_model, gguf_path, model_ready
from src.memory_guard import free_memory
from src.text_utils import sanitize_russian

class LocalLLM:
    def __init__(self, *, batch_size: int | None = None) -> None:
        self.batch_size = batch_size or LOCAL_LLM_BATCH_SIZE
        self._model: Any = None
        self.model_path = gguf_path()

    @property
    def ready(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str:
        return self.model_path.name

    def load(self) -> None:
        if self.ready:
            return
        path = ensure_gguf_model()
        self.model_path = path
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ImportError("LLM недоступна: pip install llama-cpp-python") from exc

        n_gpu = llm_gpu_layers()
        n_threads = 1 if llm_on_gpu() else LOCAL_LLM_N_THREADS
        n_batch = LOCAL_LLM_N_BATCH if llm_on_gpu() else 128
        logger.info(
            "Загрузка GGUF с диска: {} ({}, n_gpu_layers={}, n_batch={})",
            path,
            gpu_status_label(),
            n_gpu,
            n_batch,
        )
        self._model = Llama(
            model_path=str(path),
            n_ctx=LOCAL_LLM_N_CTX,
            n_threads=n_threads,
            n_gpu_layers=n_gpu,
            n_batch=n_batch,
            verbose=False,
        )
        logger.info("LLM готова (llama.cpp, {})", gpu_status_label())

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            free_memory(deep=True)
            logger.info("LLM выгружена")

    def _generate_one(self, prompt: str, *, max_new_tokens: int) -> str:
        if not self.ready:
            raise RuntimeError("LocalLLM.load() не вызван")
        snippet = prompt[:LOCAL_LLM_TEXT_MAX_CHARS]
        response = self._model.create_chat_completion(
            messages=[{"role": "user", "content": snippet}],
            max_tokens=max_new_tokens,
            temperature=LOCAL_LLM_TEMPERATURE,
        )
        return sanitize_russian(response["choices"][0]["message"]["content"])

    def generate_batch(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int | None = None,
    ) -> list[str]:
        if not prompts:
            return []
        limit = max_new_tokens or LOCAL_LLM_MAX_NEW_TOKENS
        outputs: list[str] = []
        for i in range(0, len(prompts), self.batch_size):
            chunk = prompts[i : i + self.batch_size]
            for prompt in chunk:
                outputs.append(self._generate_one(prompt, max_new_tokens=limit))
            free_memory()
        return outputs
