import pandas as pd
import polars as pl

from src.analytics import build_analytics
from src.data_polars import _coalesce_incident_text
from src.severity import clamp_severity
from src.text_utils import sanitize_russian


def test_coalesce_text_polars():
    df = pl.DataFrame(
        {
            "text_ak": ["", "x"],
            "text_ai": ["реальная жалоба на дорогу", ""],
            "text_aj": ["", ""],
            "text_g": ["", ""],
        }
    )
    out = _coalesce_incident_text(df)
    assert out["incident_text"][0] == "реальная жалоба на дорогу"


def test_severity_clamp():
    assert clamp_severity(99) == 5
    assert clamp_severity(0) == 1


def test_analytics_empty_problems():
    df = pd.DataFrame(
        {
            "municipality": ["А"],
            "settlement": ["с1"],
            "incident_text": ["t1"],
            "is_problem": [False],
            "severity": [1],
            "category": ["Прочее"],
        }
    )
    r = build_analytics(df)
    assert r["problems_count"] == 0
    assert list(r["chart"].columns) == ["municipality", "problem_count", "mean_severity"]
    assert r["chart"].empty


def test_sanitize_russian():
    assert "不清" not in sanitize_russian("дорога не чистится, 不清除将影响儿童安全, снег")
    assert "снег" in sanitize_russian("дорога не чистится, 不清除将影响儿童安全, снег")
    assert sanitize_russian("нет воды") == "нет воды"


def test_analytics_critical_without_core_issue_column():
    df = pd.DataFrame(
        {
            "municipality": ["А", "Б"],
            "settlement": ["с1", "с2"],
            "incident_text": ["мост рушится", "спасибо"],
            "is_problem": [True, False],
            "severity": [5, 1],
            "category": ["Дороги", "Прочее"],
            "incident_id": ["1", "2"],
        }
    )
    r = build_analytics(df)
    assert r["critical_count"] == 1
    assert "core_issue" in r["critical"].columns
    assert r["critical"]["core_issue"].iloc[0] == "Дороги"


def test_analytics_top_with_category():
    df = pd.DataFrame(
        {
            "municipality": ["А", "А", "Б"],
            "settlement": ["с1", "с1", "с2"],
            "incident_text": ["t1", "t2", "t3"],
            "is_problem": [True, True, False],
            "severity": [3, 5, 1],
            "category": ["Дороги", "Дороги", "Прочее"],
        }
    )
    r = build_analytics(df)
    assert r["problems_count"] == 2
    assert r["top10"]["municipality"].iloc[0] == "А"
    assert not r["critical"].empty
