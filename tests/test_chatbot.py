import pandas as pd

from src.chatbot import try_rule_based_reply

def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
{
"municipality": (
["Омск г.о."] * 32
+ ["Называевский район"] * 1
+ ["Тарский район"] * 1
+ ["Одесский район"] * 3
),
"severity": [2] * 32 + [3] + [2] + [5, 4, 4],
"is_problem": [True] * 37,
"category": (
["ЖКХ"] * 32
+ ["ЖКХ"]
+ ["Дороги"]
+ ["ЖКХ", "ЖКХ", "ЖКХ"]
),
"theme": ["Уборка снега"] * 37,
}
)

def test_rule_based_leader_by_count():
    analytics = {
    "chart": pd.DataFrame(
    {
    "municipality": ["Омск г.о.", "Называевский район"],
    "problem_count": [32, 1],
    "mean_severity": [2.8, 3.0],
    }
    )
    }
    reply = try_rule_based_reply("в каком районе больше всего обращений", analytics, df=_sample_df())
    assert reply is not None
    assert "Омск г.о." in reply
    assert "32" in reply

def test_rule_based_severity_by_category():
    df = _sample_df()
    reply = try_rule_based_reply("где самые тяжелые проблемы с ЖКХ", {}, df=df)
    assert reply is not None
    assert "Одесский" in reply
    assert "5" in reply or "4" in reply or "тяж" in reply.lower()
    assert "Омск г.о." not in reply.split("Далее")[0] or "Одесский" in reply.split("Далее")[0]
