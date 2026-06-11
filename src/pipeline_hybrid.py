from __future__ import annotations

import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, BinaryIO, Callable

import pandas as pd
import polars as pl
from loguru import logger

from config import BUILD_SEMANTIC_INDEX_IN_PIPELINE
from src.anomalies import detect_anomalies
from src.analytics import build_analytics
from src.data_polars import load_excel_polars
from src.device_utils import gpu_status_label
from src.llm_assets import model_ready
from src.llm_tasks import generate_district_summaries
from src.memory_guard import free_memory
from src.ml_analysis import analyze_dataframe
from src.ml_classifier import MLClassifierBackend
from src.pipeline_metrics import PipelineMetrics, snapshot_ram
from src.report import build_excel
from src.semantic_search import SemanticIndex
from src.sla import calculate_sla_metrics
from src.summary import build_executive_report

_DROP_FOR_SESSION = (
    "text_ai", "text_aj", "text_ak", "text_g",
)

@dataclass
class PipelineResult:
    enriched: Any = None
    analytics: dict = field(default_factory=dict)
    executive_summary: str = ""
    excel_bytes: bytes | None = None
    executive_excel_bytes: bytes | None = None
    executive_docx_bytes: bytes | None = None
    logs: list[str] = field(default_factory=list)
    metrics: PipelineMetrics | None = None

    def slim_for_session(self) -> PipelineResult:
        slim_enriched = self.enriched
        if isinstance(slim_enriched, pl.DataFrame):
            drop = [c for c in _DROP_FOR_SESSION if c in slim_enriched.columns]
            if drop:
                slim_enriched = slim_enriched.drop(drop)
        slim_analytics = dict(self.analytics)
        if self.metrics is not None:
            slim_analytics["pipeline_metrics"] = self.metrics.to_dict()
        return PipelineResult(
            enriched=slim_enriched,
            analytics=slim_analytics,
            executive_summary=self.executive_summary,
            excel_bytes=self.excel_bytes,
            executive_excel_bytes=self.executive_excel_bytes,
            executive_docx_bytes=self.executive_docx_bytes,
            logs=list(self.logs),
            metrics=self.metrics,
        )

def _mark_stage(metrics: PipelineMetrics, name: str, elapsed: float) -> None:
    metrics.stages[name] = elapsed
    mapping = {
        "Загрузка Excel": "load_sec",
        "Расчёт SLA": "sla_sec",
        "Загрузка ML-моделей": "ml_load_sec",
        "Загрузка GGUF LLM": "llm_load_sec",
        "Классификация обращений": "classify_sec",
        "Суммаризация топ-районов (LLM)": "llm_summaries_sec",
        "Аналитика и отчёты": "analytics_sec",
    }
    attr = mapping.get(name)
    if attr:
        setattr(metrics, attr, elapsed)

def run_hybrid_pipeline(
    source: str | BytesIO | BinaryIO | bytes,
    *,
    region_name: str = "Омская область",
    progress: Callable[[float, str], None] | None = None,
    enable_llm: bool = True,
) -> PipelineResult:
    result = PipelineResult()
    metrics = PipelineMetrics(ram_gb_start=snapshot_ram())
    t0 = time.perf_counter()
    ml = MLClassifierBackend()
    local_llm = None

    def report(frac: float, msg: str) -> None:
        if progress:
            progress(frac, msg)
        logger.info(msg)

    def run_stage(name: str, frac_start: float, frac_end: float, fn) -> Any:
        report(frac_start, name)
        t_stage = time.perf_counter()
        try:
            return fn()
        finally:
            _mark_stage(metrics, name, time.perf_counter() - t_stage)
            report(frac_end, name)

    try:
        result.logs.append(gpu_status_label())

        df = run_stage("Загрузка Excel", 0.05, 0.10, lambda: load_excel_polars(source))
        metrics.rows_loaded = len(df)
        result.logs.append(f"Загружено {len(df)} строк")

        df = run_stage("Расчёт SLA", 0.10, 0.15, lambda: calculate_sla_metrics(df))

        run_stage("Загрузка ML-моделей", 0.15, 0.18, ml.load)
        result.logs.append("Бэкенд: ML (MiniLM + LogReg/XGBoost)")

        if enable_llm:
            try:
                from src.local_llm import LocalLLM

                local_llm = LocalLLM()
                if not model_ready():
                    report(0.18, "Скачивание GGUF-модели на диск (~1 ГБ)…")

                def _load_llm() -> None:
                    local_llm.load()

                run_stage("Загрузка GGUF LLM", 0.18, 0.22, _load_llm)
                result.logs.append(f"LLM: {local_llm.model_name} (llama.cpp) ✓")
            except Exception as exc:
                logger.warning("LLM отключена: {}", exc)
                result.logs.append(f"LLM пропущена: {exc}")
                local_llm = None

        def _classify():
            return analyze_dataframe(df, ml, llm=local_llm)

        df = run_stage("Классификация обращений", 0.35, 0.70, _classify)
        ml.unload_encoder()
        metrics.rows_processed = len(df)

        summaries: dict[str, str] = {}
        if local_llm and local_llm.ready:
            def _summarize() -> dict[str, str]:
                problems_pl = df.filter(pl.col("is_problem"))
                out = generate_district_summaries(problems_pl, local_llm)
                del problems_pl
                return out

            summaries = run_stage(
                "Суммаризация топ-районов (LLM)",
                0.75,
                0.82,
                _summarize,
            )

        def _analytics() -> tuple[pd.DataFrame, dict]:
            pdf = df.to_pandas()
            built = build_analytics(pdf, slim=False)
            built["anomalies"] = detect_anomalies(pdf)
            return pdf, built

        pdf, analytics = run_stage("Аналитика и отчёты", 0.85, 0.92, _analytics)

        if BUILD_SEMANTIC_INDEX_IN_PIPELINE:
            try:
                ml.load()
                index = SemanticIndex.build(df, ml)
                index_path = index.save()
                analytics["semantic_index_path"] = str(index_path)
                result.logs.append(f"Semantic index: {index_path.name}")
                ml.unload_encoder()
            except Exception as exc:
                logger.warning("Semantic index: {}", exc)

        if summaries:
            analytics["llm_summaries"] = summaries

        metrics.problems_found = int(analytics.get("problems_count", 0))
        metrics.critical_found = int(analytics.get("critical_count", 0))

        result.enriched = df
        slim_analytics = dict(analytics)
        if isinstance(analytics.get("problems"), pd.DataFrame) and not analytics["problems"].empty:
            counts = analytics["problems"]["category"].astype(str).value_counts()
            slim_analytics["category_stats"] = [
                {"category": str(k), "count": int(v)} for k, v in counts.items()
            ]
            slim_analytics.pop("problems", None)
            slim_analytics.pop("rankings", None)
        result.analytics = slim_analytics
        result.executive_summary = build_executive_report(analytics, region_name=region_name)

        top10 = analytics.get("top10", pd.DataFrame())
        top3 = analytics.get("top3", pd.DataFrame())
        critical = analytics.get("critical", pd.DataFrame())
        if top10 is not None and not top10.empty:
            result.excel_bytes = build_excel(top10, top3, critical)
        del pdf

        metrics.total_sec = time.perf_counter() - t0
        metrics.ram_gb_end = snapshot_ram()
        metrics.finalize()
        result.metrics = metrics
        result.logs.append(
            f"Готово за {metrics.total_sec:.1f} сек "
            f"({metrics.rows_per_sec:.0f} стр/с)"
        )
        report(1.0, "Анализ завершён")
        return result.slim_for_session()

    finally:
        if local_llm is not None and local_llm.ready:
            local_llm.unload()
        ml.dispose()
        free_memory(deep=True)
