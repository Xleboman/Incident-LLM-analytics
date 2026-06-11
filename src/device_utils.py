from __future__ import annotations

from config import LOCAL_LLM_N_GPU_LAYERS, USE_GPU

def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False

def gpu_device_name() -> str:
    if not cuda_available():
        return ""
    try:
        import torch

        return str(torch.cuda.get_device_name(0))
    except Exception:
        return "CUDA"

def ml_device() -> str:
    if USE_GPU and cuda_available():
        return "cuda"
    return "cpu"

def llm_gpu_layers() -> int:
    if USE_GPU and cuda_available():
        return LOCAL_LLM_N_GPU_LAYERS
    return 0

def gpu_status_label() -> str:
    if not USE_GPU:
        return "CPU (GPU отключён в config)"
    if cuda_available():
        name = gpu_device_name()
        return f"GPU: {name}" if name else "GPU"
    return "CPU (CUDA недоступна)"
