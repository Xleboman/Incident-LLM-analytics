
from __future__ import annotations

import math
import re

OBLAST_BOUNDS = {"lat_min": 53.2, "lat_max": 58.2, "lon_min": 69.5, "lon_max": 76.5}
REGION_CENTER = (54.9893, 73.3682)

MUNICIPALITY_COORDS: dict[str, tuple[float, float]] = {
"Омск": (54.9893, 73.3682),
"г. Омск": (54.9893, 73.3682),
"город Омск": (54.9893, 73.3682),
"Тара": (56.9028, 74.3686),
"Исилькуль": (54.9108, 71.2815),
"Калачинск": (55.0528, 74.5831),
"Называевск": (55.5692, 71.3503),
"Тюкалинск": (55.8706, 72.1953),
"Черлак": (54.1586, 74.8047),
"Большеречье": (56.0936, 74.6272),
"Муромцево": (56.3728, 71.7669),
"Полтавка": (54.3667, 71.7833),
"Саргацкое": (55.6111, 73.4944),
"Любино": (55.1542, 74.5167),
"Кормиловка": (54.6833, 73.7667),
"Москаленки": (54.9333, 71.9333),
"Одесское": (54.2167, 72.9667),
"Павлоградка": (54.2000, 73.5500),
"Русская Поляна": (54.7667, 73.8833),
"Большеук": (56.9333, 74.6333),
"Знаменское": (57.1333, 73.8167),
"Колосовка": (56.4667, 73.6167),
"Нижняя Омка": (55.4167, 74.9333),
"Оконешниково": (54.8333, 75.0000),
"Первомайский": (54.8667, 73.7167),
"Седельниково": (56.9500, 75.3167),
"Тевриз": (57.5167, 73.7000),
"Усть-Ишим": (57.6833, 71.1667),
"Азово": (54.3583, 73.2833),
"Баган": (53.7833, 77.3167),
"Болхов": (56.3500, 73.7667),
"Входная": (54.3500, 74.1167),
"Горьковское": (55.3833, 74.0167),
"Красногорское": (53.4833, 75.1833),
"Крутинка": (56.0167, 71.5167),
"Любинский": (55.1542, 74.5167),
"Марьяновка": (54.9500, 72.6000),
"Москаленский": (54.9333, 71.9333),
"Нововаршавка": (54.1667, 74.6833),
"Одесский": (54.2167, 72.9667),
"Оконешниковский": (54.8333, 75.0000),
"Омский": (54.9893, 73.3682),
"Павлоградский": (54.2000, 73.5500),
"Полковниково": (54.4167, 74.2500),
"Ростовка": (55.4167, 73.4833),
"Саргацкий": (55.6111, 73.4944),
"Седельниковский": (56.9500, 75.3167),
"Таврическое": (54.5833, 73.6333),
"Тарский": (56.9028, 74.3686),
"Тюкалинский": (55.8706, 72.1953),
"Черлакский": (54.1586, 74.8047),
"Шербакуль": (54.6333, 72.4000),
"Лузино": (54.8500, 73.2500),
}

OMSK_DISTRICTS: dict[str, tuple[float, float]] = {
"Кировский": (55.0450, 73.2850),
"Ленинский": (54.9200, 73.4200),
"Октябрьский": (54.9800, 73.4800),
"Советский": (55.0100, 73.3200),
"Центральный": (54.9900, 73.3700),
}

def _normalize(name: str) -> str:
    s = (name or "").strip().lower()
    s = re.sub(r"^(г\.|город|муниципальный|район|р-н)\s*", "", s)
    s = re.sub(r"\s+(район|р-н|г\.о\.|муниципальный округ)$", "", s)
    return s.strip()

def _hash_to_oblast(name: str) -> tuple[float, float]:
    h = abs(hash(_normalize(name))) % 10_000
    lat_rng = OBLAST_BOUNDS["lat_max"] - OBLAST_BOUNDS["lat_min"]
    lon_rng = OBLAST_BOUNDS["lon_max"] - OBLAST_BOUNDS["lon_min"]
    lat = OBLAST_BOUNDS["lat_min"] + (h % 100) / 100 * lat_rng
    lon = OBLAST_BOUNDS["lon_min"] + (h // 100) / 100 * lon_rng
    return lat, lon

def resolve_coords(municipality: str, settlement: str = "") -> tuple[float, float]:
    muni = _normalize(municipality)
    settle = _normalize(settlement)

    for key, coords in MUNICIPALITY_COORDS.items():
        kn = _normalize(key)
        if kn == muni or kn in muni or muni in kn:
            return coords

        for key, coords in OMSK_DISTRICTS.items():
            kn = _normalize(key)
            if kn in settle or kn in muni:
                return coords

            if muni and "omsk" not in muni:
                for key, coords in MUNICIPALITY_COORDS.items():
                    if _normalize(key)[:5] == muni[:5]:
                        return coords

                    if muni:
                        return _hash_to_oblast(muni)
                    return REGION_CENTER

def spread_within_muni(
base_lat: float,
base_lon: float,
index: int,
total: int,
*,
muni_key: str = "",
) -> tuple[float, float]:
    if total <= 1:
        h = abs(hash(muni_key)) % 360
        return base_lat + 0.015 * math.cos(math.radians(h)), base_lon + 0.025 * math.sin(math.radians(h))
    angle = 2 * math.pi * index / total
    ring = 0.04 + 0.06 * (index // 8)
    return base_lat + ring * math.cos(angle), base_lon + ring * math.sin(angle) * 1.4
