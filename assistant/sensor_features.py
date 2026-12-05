"""Sensor-to-Language Abstraction.

Chuỗi thời gian thô (hàng nghìn mẫu) được rút gọn thành vài đặc trưng có ý nghĩa với ngưỡng của loài,
để LLM chỉ phải diễn giải chứ không phải tự tính toán trên số liệu thô.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from statistics import mean

from .config import settings

# metric -> (trường giá trị, cờ hợp lệ, khoá min/max trong species.threshold, đơn vị, tên tiếng Việt)
METRICS = {
    "soilMoisture": ("soilMoisturePct", "soilValid", "soilMoisture", "%", "độ ẩm đất"),
    "temperature": ("temperatureC", "temperatureValid", "temperature", "°C", "nhiệt độ"),
    "airHumidity": ("airHumidityPct", "airHumidityValid", "airHumidity", "%", "độ ẩm không khí"),
    "light": ("lightLux", "lightValid", "light", "lux", "ánh sáng"),
}

# Khoảng trống giữa hai mẫu lớn hơn mức này không được tính là thời gian "nằm ngoài ngưỡng"
_MAX_GAP_MS = 10 * 60 * 1000


@dataclass
class Range:
    min: float | None
    max: float | None


def species_ranges(species: dict | None, plant: dict | None) -> dict[str, Range]:
    """Ngưỡng tối ưu: lấy từ loài, cây có customThreshold và useSpeciesThresholds=false thì ghi đè."""
    th = dict((species or {}).get("threshold") or {})
    if plant and not plant.get("useSpeciesThresholds", True) and isinstance(plant.get("customThreshold"), dict):
        th.update({k: v for k, v in plant["customThreshold"].items() if v is not None})
    return {m: Range(th.get(f"{key}Min"), th.get(f"{key}Max")) for m, (_, _, key, _, _) in METRICS.items()}


def _slope_per_hour(points: list[tuple[int, float]]) -> float | None:
    """Hồi quy tuyến tính đơn giản, đơn vị: giá trị/giờ."""
    if len(points) < 3:
        return None
    xs = [(t - points[0][0]) / 3_600_000 for t, _ in points]
    ys = [v for _, v in points]
    mx, my = mean(xs), mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def summarize_metric(rows: list[dict], metric: str, rng: Range, now_ms: int | None = None) -> dict:
    field, valid_flag, _, unit, label = METRICS[metric]
    now_ms = now_ms or int(time.time() * 1000)
    pts = [(r["capturedAtMs"], float(r[field])) for r in rows
           if r.get(field) is not None and r.get(valid_flag, True) and r.get("capturedAtMs")]
    out: dict = {"metric": metric, "label": label, "unit": unit,
                 "optimalRange": {"min": rng.min, "max": rng.max},
                 "samples": len(rows), "validSamples": len(pts)}
    if not pts:
        out["available"] = False
        out["note"] = "không có mẫu hợp lệ (cảm biến chưa lắp, lỗi hoặc chưa hiệu chỉnh)"
        return out

    vals = [v for _, v in pts]
    last_t, last_v = pts[-1]
    out.update({
        "available": True,
        "validRatio": round(len(pts) / max(1, len(rows)), 2),
        "latest": round(last_v, 1),
        "latestAgeMinutes": round((now_ms - last_t) / 60000, 1),
        "mean": round(mean(vals), 1), "min": round(min(vals), 1), "max": round(max(vals), 1),
    })

    recent = [p for p in pts if p[0] >= last_t - 6 * 3_600_000]
    slope = _slope_per_hour(recent)
    if slope is not None:
        out["trendPerHour6h"] = round(slope, 2)
        out["trend"] = "tăng" if slope > 0.3 else "giảm" if slope < -0.3 else "ổn định"

    below = above = 0
    for (t0, v0), (t1, _) in zip(pts, pts[1:]):
        dt = t1 - t0
        if dt > _MAX_GAP_MS:
            continue
        if rng.min is not None and v0 < rng.min:
            below += dt
        if rng.max is not None and v0 > rng.max:
            above += dt
    out["hoursBelowRange"] = round(below / 3_600_000, 1)
    out["hoursAboveRange"] = round(above / 3_600_000, 1)
    if rng.min is not None and last_v < rng.min:
        out["status"] = "dưới ngưỡng"
    elif rng.max is not None and last_v > rng.max:
        out["status"] = "trên ngưỡng"
    elif rng.min is None and rng.max is None:
        out["status"] = "không có ngưỡng tham chiếu"
    else:
        out["status"] = "trong ngưỡng"
    return out


def forecast_hours_to(value: float, slope_per_hour: float | None, target: float) -> float | None:
    """Ước lượng số giờ để giá trị (đang giảm) chạm `target`."""
    if slope_per_hour is None or slope_per_hour >= -0.05 or value <= target:
        return None
    return round((value - target) / -slope_per_hour, 1)


def summarize_sensors(rows: list[dict], species: dict | None, plant: dict | None,
                      watering_thresholds: dict | None, hours: int) -> dict:
    ranges = species_ranges(species, plant)
    now_ms = int(time.time() * 1000)
    metrics = {m: summarize_metric(rows, m, ranges[m], now_ms) for m in METRICS}
    out = {"windowHours": hours, "sampleCount": len(rows), "metrics": metrics}
    stale = True
    if rows:
        out["lastSampleAgeMinutes"] = round((now_ms - rows[-1]["capturedAtMs"]) / 60000, 1)
        stale = out["lastSampleAgeMinutes"] > settings.stale_minutes
    if stale:
        out["dataFreshness"] = "CŨ: thiết bị không gửi dữ liệu gần đây, các giá trị chỉ phản ánh thời điểm mẫu cuối, không phải hiện tại"

    soil = metrics["soilMoisture"]
    if watering_thresholds:
        out["autoWateringThresholds"] = watering_thresholds
        if soil.get("available") and not stale:  # dự báo trên số liệu cũ là sai
            eta = forecast_hours_to(soil["latest"], soil.get("trendPerHour6h"),
                                    float(watering_thresholds.get("waterBelowPct", 0)))
            if eta is not None:
                out["soilForecast"] = f"với tốc độ hiện tại, đất chạm ngưỡng tưới ({watering_thresholds.get('waterBelowPct')}%) sau khoảng {eta} giờ"
    return out
