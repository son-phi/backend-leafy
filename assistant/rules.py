"""Rule engine xác định: sinh vấn đề kèm mã lý do (reason code) và điểm ưu tiên.

LLM KHÔNG tự quyết cây có vấn đề hay không: nó đọc kết quả ở đây và giải thích lại.
Nhờ vậy kết luận nhất quán, kiểm chứng được, và đánh giá được tách bạch với phần ngôn ngữ.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime

from .config import settings

SEVERITY_WEIGHT = {"CRITICAL": 40, "WARNING": 20, "WATCH": 8, "INFO": 0}
SEVERITY_ORDER = ["INFO", "WATCH", "WARNING", "CRITICAL"]


@dataclass
class Issue:
    code: str
    severity: str
    message: str
    evidence: dict = field(default_factory=dict)
    suggestedAction: str | None = None
    score: float = 0.0


def _fmt_time(ms: int | None) -> str | None:
    if not ms:
        return None
    return datetime.fromtimestamp(ms / 1000, settings.timezone).strftime("%H:%M %d/%m/%Y")


def _to_ms(v) -> int | None:
    if isinstance(v, datetime):
        return int(v.timestamp() * 1000)
    if isinstance(v, (int, float)):
        return int(v)
    return None


def _duration_factor(hours: float) -> float:
    return 0.5 + min(1.0, hours / 12)


def _env_issue(m: dict, high_code: str, low_code: str, low_action: str, high_action: str) -> Issue | None:
    if not m.get("available"):
        return None
    rng = m["optimalRange"]
    if m["status"] == "dưới ngưỡng":
        hrs = m.get("hoursBelowRange", 0)
        sev = "WARNING" if hrs >= 3 else "WATCH"
        return Issue(low_code, sev,
                     f"{m['label']} hiện {m['latest']}{m['unit']}, thấp hơn mức tối ưu {rng['min']}{m['unit']} (đã {hrs} giờ dưới ngưỡng)",
                     {"latest": m["latest"], "optimalMin": rng["min"], "hoursBelowRange": hrs, "trend": m.get("trend")},
                     low_action, SEVERITY_WEIGHT[sev] * _duration_factor(hrs))
    if m["status"] == "trên ngưỡng":
        hrs = m.get("hoursAboveRange", 0)
        sev = "WARNING" if hrs >= 3 else "WATCH"
        return Issue(high_code, sev,
                     f"{m['label']} hiện {m['latest']}{m['unit']}, cao hơn mức tối ưu {rng['max']}{m['unit']} (đã {hrs} giờ trên ngưỡng)",
                     {"latest": m["latest"], "optimalMax": rng["max"], "hoursAboveRange": hrs, "trend": m.get("trend")},
                     high_action, SEVERITY_WEIGHT[sev] * _duration_factor(hrs))
    return None


def assess_plant(ctx: dict) -> dict:
    """ctx: dict do tools.build_plant_context tạo ra."""
    issues: list[Issue] = []
    now_ms = int(time.time() * 1000)
    sensors = ctx.get("sensors")

    # --- IoT ---
    if not ctx.get("iot"):
        issues.append(Issue("NO_SENSOR", "INFO", "Cây chưa gắn node cảm biến, chỉ đánh giá được theo lịch chăm sóc và chẩn đoán."))
    elif not sensors or not sensors.get("sampleCount"):
        last = (ctx.get("iot") or {}).get("lastKnownTelemetry") or {}
        since = f" Mẫu cuối cùng lúc {_fmt_time(last.get('capturedAtMs'))}." if last.get("capturedAtMs") else ""
        issues.append(Issue("SENSOR_NO_DATA", "WARNING",
                            f"Node đã gắn nhưng không có mẫu cảm biến trong {(sensors or {}).get('windowHours')} giờ qua.{since}",
                            {"windowHours": (sensors or {}).get("windowHours"), "deviceOnline": ctx["iot"].get("deviceOnline"),
                             "lastSampleAt": _fmt_time(last.get("capturedAtMs"))},
                            "Kiểm tra nguồn và Wi-Fi của thiết bị.", 15))
    else:
        age = sensors.get("lastSampleAgeMinutes", 0)
        if age > settings.stale_minutes:
            issues.append(Issue("SENSOR_OFFLINE", "WARNING", f"Mẫu cảm biến mới nhất đã cũ {age} phút, node có thể mất kết nối.",
                                {"lastSampleAgeMinutes": age}, "Kiểm tra nguồn và kết nối mạng của thiết bị.", 15))
        m = sensors["metrics"]
        soil = m["soilMoisture"]
        wt = sensors.get("autoWateringThresholds") or {}
        if not soil.get("available"):
            issues.append(Issue("SOIL_SENSOR_INVALID", "WARNING", "Cảm biến độ ẩm đất không trả về giá trị hợp lệ.",
                                {"samples": soil.get("samples"), "validSamples": soil.get("validSamples")},
                                "Kiểm tra dây và vị trí cắm cảm biến đất; tạm thời kiểm tra đất bằng tay.", 18))
        else:
            v = soil["latest"]
            crit, low, wet = wt.get("criticalLowPct"), wt.get("waterBelowPct"), wt.get("tooWetPct")
            if crit is not None and v < crit:
                issues.append(Issue("SOIL_CRITICAL_LOW", "CRITICAL", f"Độ ẩm đất {v}% dưới mức nguy hiểm {crit}%.",
                                    {"latest": v, "criticalLowPct": crit, "trend": soil.get("trend")}, "Tưới ngay.", 45))
            elif low is not None and v < low:
                issues.append(Issue("SOIL_BELOW_WATERING_THRESHOLD", "WARNING", f"Độ ẩm đất {v}% dưới ngưỡng tưới {low}%.",
                                    {"latest": v, "waterBelowPct": low, "trend": soil.get("trend")}, "Tưới nước trong hôm nay.", 25))
            elif wet is not None and v > wet:
                issues.append(Issue("SOIL_TOO_WET", "WARNING", f"Độ ẩm đất {v}% vượt mức quá ướt {wet}%, nguy cơ úng rễ.",
                                    {"latest": v, "tooWetPct": wet, "hoursAboveRange": soil.get("hoursAboveRange")},
                                    "Ngừng tưới, kiểm tra lỗ thoát nước.", 25))
            else:
                it = _env_issue(soil, "SOIL_ABOVE_OPTIMAL", "SOIL_BELOW_OPTIMAL", "Theo dõi và tưới khi đất khô.", "Giãn lịch tưới.")
                if it:
                    issues.append(it)
        for metric, hi, lo, lo_a, hi_a in [
            ("temperature", "TEMP_HIGH", "TEMP_LOW", "Chuyển cây vào nơi ấm hơn, tránh gió lạnh.", "Che nắng, tăng thông gió, tránh nắng gắt buổi trưa."),
            ("airHumidity", "AIR_HUMIDITY_HIGH", "AIR_HUMIDITY_LOW", "Phun sương hoặc đặt khay nước quanh chậu.", "Tăng thông gió, hạn chế phun sương."),
            ("light", "LIGHT_HIGH", "LIGHT_LOW", "Đưa cây tới chỗ sáng hơn.", "Che bớt nắng trực tiếp."),
        ]:
            it = _env_issue(m[metric], hi, lo, lo_a, hi_a)
            if it:
                issues.append(it)

    for a in ctx.get("openAlerts", []):
        sev = a.get("severity", "WARNING")
        sev = sev if sev in SEVERITY_WEIGHT else "WARNING"
        issues.append(Issue("DEVICE_ALERT_OPEN", sev, f"Thiết bị đang có cảnh báo {a.get('type')} từ {_fmt_time(a.get('openedAtMs'))}.",
                            {"type": a.get("type"), "nodeId": a.get("nodeId")}, None, SEVERITY_WEIGHT[sev] * 0.5))

    for w in ctx.get("recentWatering", [])[:3]:
        if w.get("result") and str(w["result"]).upper() not in {"SUCCESS", "SUCCEEDED", "COMPLETED", "OK", "DONE"}:
            issues.append(Issue("WATERING_NOT_COMPLETED", "WATCH", f"Lần tưới lúc {_fmt_time(w.get('startedAtMs'))} kết thúc với trạng thái {w['result']}.",
                                {"result": w["result"], "reason": w.get("reason")}, "Kiểm tra bơm và nguồn nước.", 8))
            break

    # --- lịch chăm sóc ---
    for s in ctx.get("schedules", []):
        due = _to_ms(s.get("nextDueAt"))
        if s.get("active", True) and due and due < now_ms:
            days = round((now_ms - due) / 86_400_000, 1)
            sev = "WARNING" if days >= 2 else "WATCH"
            issues.append(Issue("CARE_OVERDUE", sev, f"Việc '{s.get('title')}' ({s.get('taskType')}) quá hạn {days} ngày.",
                                {"scheduleId": s.get("id"), "taskType": s.get("taskType"), "dueAt": _fmt_time(due), "overdueDays": days},
                                f"Thực hiện '{s.get('title')}'.", SEVERITY_WEIGHT[sev] * min(2.0, 0.5 + days / 4)))

    # --- bệnh ---
    d = ctx.get("latestDiagnosis")
    if d and not (d.get("treatmentSnapshot") or {}).get("isNormalCondition"):
        age_days = (now_ms - (_to_ms(d.get("createdAt")) or now_ms)) / 86_400_000
        if age_days <= 14:
            sev_map = {"Nặng": "CRITICAL", "SEVERE": "CRITICAL", "Trung bình": "WARNING", "MODERATE": "WARNING"}
            sev = sev_map.get(str(d.get("severity")), "WATCH")
            issues.append(Issue("DISEASE_DETECTED", sev,
                                f"Chẩn đoán gần nhất ({round(age_days, 1)} ngày trước): {d.get('diseaseName') or d.get('diseaseId')}, mức {d.get('severity')}, vùng bệnh {d.get('lesionAreaPercent')}%.",
                                {"diseaseId": d.get("diseaseId"), "severity": d.get("severity"), "confidence": d.get("confidence"),
                                 "lesionAreaPercent": d.get("lesionAreaPercent")},
                                "Làm theo phác đồ điều trị đã lưu và chụp lại ảnh sau vài ngày.", SEVERITY_WEIGHT[sev] * 1.2))

    issues.sort(key=lambda i: i.score, reverse=True)
    worst = max((i.severity for i in issues), key=SEVERITY_ORDER.index, default="INFO")
    status = {"INFO": "OK", "WATCH": "CẦN THEO DÕI", "WARNING": "CẦN CHĂM SÓC", "CRITICAL": "KHẨN CẤP"}[worst]
    return {"status": status, "priorityScore": round(sum(i.score for i in issues), 1),
            "issues": [asdict(i) | {"score": round(i.score, 1)} for i in issues]}
