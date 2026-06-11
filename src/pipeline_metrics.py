from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from src.device_utils import gpu_status_label, llm_gpu_layers, ml_device
from src.memory_guard import available_ram_gb

@dataclass
class PipelineMetrics:
    total_sec: float = 0.0
    load_sec: float = 0.0
    sla_sec: float = 0.0
    ml_load_sec: float = 0.0
    llm_load_sec: float = 0.0
    classify_sec: float = 0.0
    llm_summaries_sec: float = 0.0
    analytics_sec: float = 0.0
    rows_loaded: int = 0
    rows_processed: int = 0
    problems_found: int = 0
    critical_found: int = 0
    rows_per_sec: float = 0.0
    device_ml: str = "cpu"
    llm_gpu_layers: int = 0
    gpu_label: str = ""
    ram_gb_start: float = 0.0
    ram_gb_end: float = 0.0
    stages: dict[str, float] = field(default_factory=dict)

    def finalize(self) -> None:
        self.device_ml = ml_device()
        self.llm_gpu_layers = llm_gpu_layers()
        self.gpu_label = gpu_status_label()
        if self.total_sec > 0 and self.rows_processed > 0:
            self.rows_per_sec = self.rows_processed / self.total_sec

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def snapshot_ram() -> float:
    return available_ram_gb()
