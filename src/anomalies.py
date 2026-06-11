
from __future__ import annotations

from typing import Any

import pandas as pd
from loguru import logger

ANOMALY_RECENT_DAYS = 3
ANOMALY_BASELINE_DAYS = 30
ANOMALY_STD_THRESHOLD = 2.0
ANOMALY_MIN_RECENT = 3

def detect_anomalies(
    df: pd.DataFrame,
    *,
    recent_days: int = ANOMALY_RECENT_DAYS,
    baseline_days: int = ANOMALY_BASELINE_DAYS,
    std_threshold: float = ANOMALY_STD_THRESHOLD,
    min_recent: int = ANOMALY_MIN_RECENT,
) -> list[dict[str, Any]]:
    if df.empty or "creation_dt" not in df.columns:
        return []

    work = df.copy()
    if "is_problem" in work.columns:
        work = work[work["is_problem"].astype(bool)]

    work["creation_dt"] = pd.to_datetime(work["creation_dt"], errors="coerce")
    work = work.dropna(subset=["creation_dt", "municipality", "category"])
    if work.empty:
        return []

    max_dt = work["creation_dt"].max()
    recent_start = max_dt - pd.Timedelta(days=recent_days)
    baseline_start = max_dt - pd.Timedelta(days=baseline_days + recent_days)

    alerts: list[dict[str, Any]] = []
    for (muni, cat), grp in work.groupby(["municipality", "category"], observed=True):
        recent = grp[grp["creation_dt"] >= recent_start]
        baseline = grp[(grp["creation_dt"] >= baseline_start) & (grp["creation_dt"] < recent_start)]
        if len(recent) < min_recent or baseline.empty:
            continue

        daily = baseline.groupby(baseline["creation_dt"].dt.date).size()
        if len(daily) < 3:
            continue

        mean = float(daily.mean())
        std = float(daily.std()) or 1.0
        recent_rate = len(recent) / recent_days
        threshold = mean + std_threshold * std

        if recent_rate <= threshold:
            continue

        alerts.append(
            {
                "municipality": str(muni),
                "category": str(cat),
                "recent_count": int(len(recent)),
                "recent_days": recent_days,
                "baseline_mean": round(mean, 2),
                "ratio": round(recent_rate / max(mean, 0.1), 2),
                "message": (
                    f"Внимание! Обнаружена вспышка инцидентов по категории «{cat}» "
                    f"в районе «{muni}»! За {recent_days} дн.: {len(recent)} обращений "
                    f"(норма ~{mean:.1f}/день)."
                ),
            }
        )

    alerts.sort(key=lambda a: (-a["ratio"], -a["recent_count"]))
    logger.info("Аномалий обнаружено: {}", len(alerts))
    return alerts
