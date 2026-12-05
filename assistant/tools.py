"""Các tool mà LLM được phép gọi. Mỗi ToolBox gắn với một uid, nên không truy cập chéo người dùng."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable

from .config import settings
from .firebase_repo import FirebaseRepo
from .rules import assess_plant
from .sensor_features import summarize_sensors

_WORKERS = 8
_DROP = {"searchPrefixes", "searchName", "imagePath", "imageUrl", "coverImage", "coverImageId", "imageCount",
         "imageSchemaVersion", "updatedBy", "fcmTokens", "dedupeKey", "transitions", "eventIds"}


def clean(v: Any) -> Any:
    """Chuẩn hoá dữ liệu Firestore thành JSON gọn: thời gian theo giờ VN, bỏ trường vô nghĩa với LLM."""
    if isinstance(v, datetime):
        return v.astimezone(settings.timezone).strftime("%H:%M %d/%m/%Y")
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            if k in _DROP:
                continue
            if k.endswith("AtMs") and isinstance(x, (int, float)):
                out[k.removesuffix("Ms")] = datetime.fromtimestamp(x / 1000, settings.timezone).strftime("%H:%M %d/%m/%Y")
            else:
                out[k] = clean(x)
        return out
    if isinstance(v, list):
        return [clean(x) for x in v]
    if isinstance(v, float):
        return round(v, 2)
    return v


class ToolError(Exception):
    pass


class ToolBox:
    def __init__(self, uid: str):
        self.repo = FirebaseRepo(uid)
        self.proposals: list[dict] = []
        self.evidence: list[dict] = []  # dấu vết tool đã gọi, trả về cho client và dùng khi đánh giá
        self._ctx_cache: dict[tuple, dict] = {}

    # ---------- helpers ----------
    def _plant(self, plant_id: str) -> dict:
        p = self.repo.get_plant(plant_id)
        if p:
            return p
        matches = self.repo.find_plants(plant_id)
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ToolError(f"Có {len(matches)} cây khớp '{plant_id}': "
                            + ", ".join(f"{m['name']} (id={m['id']})" for m in matches) + ". Hãy hỏi lại người dùng.")
        raise ToolError(f"Không tìm thấy cây '{plant_id}'. Gọi list_my_plants để lấy đúng plant_id.")

    def build_plant_context(self, plant_id: str, hours: int | None = None) -> dict:
        hours = hours or settings.sensor_default_hours
        key = (plant_id, hours)
        if key in self._ctx_cache:
            return self._ctx_cache[key]
        plant = self._plant(plant_id)
        pid = plant["id"]
        species = self.repo.get_species(plant.get("speciesId"))
        ctx: dict = {"plant": plant, "species": species, "schedules": self.repo.care_schedules(pid)}

        diags = self.repo.diagnoses(pid, limit=1)
        if diags:
            d = diags[0]
            d["diseaseName"] = (d.get("treatmentSnapshot") or {}).get("diseaseName")
            ctx["latestDiagnosis"] = d

        link = self.repo.plant_link(pid)
        if link:
            node = link.get("node") or {}
            wt = (node.get("desiredConfig") or {}).get("thresholds")
            rows = self.repo.sensor_readings(link["deviceId"], link["nodeId"], hours)
            ctx["iot"] = {"deviceId": link["deviceId"], "nodeId": link["nodeId"],
                          "wateringMode": (node.get("desiredConfig") or {}).get("wateringMode")}
            ctx["sensors"] = summarize_sensors(rows, species, plant, wt, hours)
            ctx["recentWatering"] = self.repo.watering_logs(link["deviceId"], pid, limit=10)
            alerts = self.repo.device_alerts(link["deviceId"], link["nodeId"], limit=10)
            ctx["openAlerts"] = [a for a in alerts if not a.get("resolvedAtMs")]
            ctx["recentAlerts"] = alerts
            shadow = self.repo.shadow(link["deviceId"]) or {}
            ctx["iot"]["deviceOnline"] = (shadow.get("status") or {}).get("online")
            ctx["iot"]["deviceLastSeenAtMs"] = (shadow.get("status") or {}).get("lastSeenAtMs")
            tele = ((shadow.get("nodes") or {}).get(link["nodeId"]) or {}).get("telemetry")
            if tele:  # số liệu biết gần nhất, hữu ích khi node đã offline quá cửa sổ thời gian
                ctx["iot"]["lastKnownTelemetry"] = {k: tele.get(k) for k in (
                    "capturedAtMs", "soilMoisturePct", "soilValid", "temperatureC", "airHumidityPct", "lightLux")}
        ctx["assessment"] = assess_plant(ctx)
        self._ctx_cache[key] = ctx
        return ctx

    @staticmethod
    def _species_brief(sp: dict | None) -> dict | None:
        if not sp:
            return None
        return {"speciesId": sp["id"], "commonName": sp.get("commonName"), "scientificName": sp.get("scientificName"),
                "lightNeed": sp.get("lightNeed"), "wateringCycleDays": sp.get("wateringCycleDays"),
                "fertilizingCycleDays": sp.get("fertilizingCycleDays"), "optimalThreshold": sp.get("threshold")}

    def plant_roster(self) -> str:
        """Danh sách cây gọn đưa vào system prompt, để LLM nhận ra tên cây mà không cần hỏi lại."""
        rows = []
        for p in self.repo.list_plants():
            sp = self.repo.get_species(p.get("speciesId"))
            rows.append(f"{p['id']} | {p.get('name')} | {(sp or {}).get('commonName') or '?'} ({p.get('speciesId')})")
        return "\n".join(rows)

    # ---------- tools ----------
    def list_my_plants(self) -> dict:
        def row(p):
            sp = self.repo.get_species(p.get("speciesId"))
            return {"plant_id": p["id"], "name": p.get("name"), "species": (sp or {}).get("commonName") or p.get("speciesId"),
                    "healthStatus": p.get("healthStatus"), "plantedDate": p.get("plantedDate"),
                    "hasSensor": self.repo.plant_link(p["id"]) is not None}

        with ThreadPoolExecutor(_WORKERS) as ex:
            out = list(ex.map(row, self.repo.list_plants()))
        return {"count": len(out), "plants": out}

    def get_plant_overview(self, plant_id: str) -> dict:
        ctx = self.build_plant_context(plant_id)
        p = ctx["plant"]
        return {"plant": {k: p.get(k) for k in ("id", "name", "speciesId", "healthStatus", "plantedDate", "lastCheckAt",
                                                 "useSpeciesThresholds", "customThreshold")},
                "species": self._species_brief(ctx["species"]),
                "careSchedules": [{k: s.get(k) for k in ("id", "title", "taskType", "repeatIntervalDays", "nextDueAt", "active", "note")}
                                  for s in ctx["schedules"]],
                "latestDiagnosis": ctx.get("latestDiagnosis") and {k: ctx["latestDiagnosis"].get(k) for k in
                                    ("diseaseId", "diseaseName", "severity", "confidence", "lesionAreaPercent", "createdAt")},
                "iot": ctx.get("iot") or "chưa gắn cảm biến"}

    def get_sensor_summary(self, plant_id: str, hours: int | None = None) -> dict:
        ctx = self.build_plant_context(plant_id, hours)
        if not ctx.get("iot"):
            return {"plant": ctx["plant"].get("name"), "message": "Cây chưa gắn node cảm biến IoT."}
        return {"plant": ctx["plant"].get("name"), "iot": ctx["iot"], "sensors": ctx["sensors"]}

    def get_care_history(self, plant_id: str, limit: int = 10) -> dict:
        plant = self._plant(plant_id)
        ctx = self.build_plant_context(plant["id"])
        logs = self.repo.care_logs(plant["id"], limit=min(limit, 30))
        return {"plant": plant.get("name"),
                "careLogs": [{k: l.get(k) for k in ("title", "taskType", "performedAt", "note")} for l in logs],
                "autoWateringLogs": [{k: w.get(k) for k in ("startedAtMs", "durationMs", "reason", "result",
                                                             "moistureBefore", "moistureAfter")} for w in ctx.get("recentWatering", [])]}

    def assess_plant_health(self, plant_id: str) -> dict:
        ctx = self.build_plant_context(plant_id)
        out = {"plant": ctx["plant"].get("name"), "plant_id": ctx["plant"]["id"], **ctx["assessment"]}
        if ctx.get("sensors"):
            out["sensorSnapshot"] = {m: {k: v[k] for k in ("latest", "status", "trend", "optimalRange") if k in v}
                                     for m, v in ctx["sensors"]["metrics"].items() if v.get("available")}
            if ctx["sensors"].get("soilForecast"):
                out["soilForecast"] = ctx["sensors"]["soilForecast"]
        return out

    def rank_plants_by_priority(self, top_k: int = 5) -> dict:
        def row(p):
            try:
                a = self.build_plant_context(p["id"])["assessment"]
            except Exception as e:  # một cây lỗi không làm hỏng cả bảng xếp hạng
                return {"plant_id": p["id"], "name": p.get("name"), "error": str(e)}
            return {"plant_id": p["id"], "name": p.get("name"), "status": a["status"], "priorityScore": a["priorityScore"],
                    "topIssues": [{k: i[k] for k in ("code", "severity", "message")} for i in a["issues"][:3]]}

        with ThreadPoolExecutor(_WORKERS) as ex:
            ranked = list(ex.map(row, self.repo.list_plants()))
        # Mức nghiêm trọng nhất quyết định trước (bệnh nặng không bị nhiều việc quá hạn nhỏ vượt mặt), rồi mới tới điểm.
        sev_rank = {"KHẨN CẤP": 3, "CẦN CHĂM SÓC": 2, "CẦN THEO DÕI": 1, "OK": 0}
        ranked.sort(key=lambda r: (sev_rank.get(r.get("status"), -1), r.get("priorityScore", -1)), reverse=True)
        return {"method": "Xếp theo mức nghiêm trọng cao nhất (KHẨN CẤP > CẦN CHĂM SÓC > CẦN THEO DÕI), cùng mức thì theo priorityScore = tổng (trọng số × hệ số thời gian kéo dài) của các vấn đề",
                "ranking": ranked[:max(1, top_k)]}

    def get_species_care_guide(self, species_id: str) -> dict:
        sp = self.repo.get_species(species_id)
        if not sp:  # plant_id của người dùng
            p = self.repo.get_plant(species_id)
            sp = p and self.repo.get_species(p.get("speciesId"))
        if not sp:  # tên loài (tên thường, tên khoa học, tên khác)
            found = self.repo.find_species(species_id)
            if len(found) > 1:
                exact = [s for s in found if (s.get("commonName") or "").lower() == species_id.strip().lower()]
                found = exact or found
            sp = found[0] if len(found) == 1 else None
            if len(found) > 1:
                raise ToolError("Có nhiều loài khớp: " + ", ".join(f"{s.get('commonName')} (id={s['id']})" for s in found))
        if not sp:  # tên cây của người dùng, kể cả khi nhiều cây cùng loài
            ids = {p.get("speciesId") for p in self.repo.find_plants(species_id)} - {None}
            sp = self.repo.get_species(ids.pop()) if len(ids) == 1 else None
        if not sp:
            raise ToolError(f"Không tìm thấy loài '{species_id}'.")
        return {**self._species_brief(sp), "careGuide": sp.get("careGuide"), "careTemplates": sp.get("careTemplates"),
                "treatmentCautions": sp.get("treatmentCautions"), "description": sp.get("description")}

    def get_disease_info(self, disease_id: str) -> dict:
        d = self.repo.get_disease(disease_id)
        if not d:
            raise ToolError(f"Không có bệnh '{disease_id}' trong danh mục.")
        return {k: d.get(k) for k in ("id", "nameVi", "scientificName", "symptoms", "causes", "treatmentMild",
                                       "treatmentModerate", "treatmentSevere", "prevention", "safetyNote", "requiresPesticide")}

    def get_device_alerts(self, plant_id: str) -> dict:
        ctx = self.build_plant_context(plant_id)
        if not ctx.get("iot"):
            return {"message": "Cây chưa gắn thiết bị IoT nên không có cảnh báo thiết bị."}
        return {"plant": ctx["plant"].get("name"), "iot": ctx["iot"],
                "alerts": [{k: a.get(k) for k in ("type", "severity", "nodeId", "openedAtMs", "resolvedAtMs")} for a in ctx["recentAlerts"]],
                "systemIssues": ctx["assessment"]["issues"]}

    def propose_care_action(self, plant_id: str, task_type: str, title: str, reason: str,
                            due_in_hours: float = 0, repeat_interval_days: int | None = None) -> dict:
        plant = self._plant(plant_id)
        prop = {"proposalId": f"p{len(self.proposals) + 1}", "plant_id": plant["id"], "plantName": plant.get("name"),
                "taskType": task_type, "title": title, "reason": reason,
                "dueAtMs": int(time.time() * 1000 + due_in_hours * 3_600_000), "repeatIntervalDays": repeat_interval_days,
                "requiresUserConfirmation": True}
        self.proposals.append(prop)
        return {"ok": True, "note": "Đã tạo đề xuất; app sẽ hiển thị để người dùng xác nhận, CHƯA ghi vào lịch.", "proposal": prop}

    # ---------- dispatch ----------
    def registry(self) -> dict[str, Callable[..., dict]]:
        return {name: getattr(self, name) for name in TOOL_NAMES}

    def call(self, name: str, args_json: str) -> str:
        t0 = time.time()
        try:
            args = json.loads(args_json or "{}")
            fn = self.registry().get(name)
            if not fn:
                raise ToolError(f"Tool '{name}' không tồn tại.")
            result = clean(fn(**args))
            ok = True
        except ToolError as e:
            result, ok = {"error": str(e)}, False
        except TypeError as e:
            result, ok = {"error": f"Tham số không hợp lệ: {e}"}, False
        self.evidence.append({"tool": name, "args": args_json, "ok": ok, "ms": int((time.time() - t0) * 1000)})
        return json.dumps(result, ensure_ascii=False, default=str)


def _fn(name: str, desc: str, props: dict | None = None, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props or {}, "required": required or [], "additionalProperties": False}}}


_PID = {"plant_id": {"type": "string", "description": "plant_id lấy từ list_my_plants (hoặc tên cây nếu chắc chắn duy nhất)"}}

TOOL_SPECS = [
    _fn("list_my_plants", "Liệt kê tất cả cây của người dùng: plant_id, tên, loài, tình trạng, có cảm biến hay không."),
    _fn("get_plant_overview", "Hồ sơ một cây: loài, ngưỡng tối ưu, lịch chăm sóc, chẩn đoán bệnh gần nhất, thiết bị IoT.", _PID, ["plant_id"]),
    _fn("get_sensor_summary", "Tóm tắt dữ liệu cảm biến IoT (độ ẩm đất, nhiệt độ, độ ẩm không khí, ánh sáng) so với ngưỡng của loài: giá trị mới nhất, xu hướng, số giờ ngoài ngưỡng, dự báo.",
        {**_PID, "hours": {"type": "integer", "description": "Số giờ gần nhất cần xét (1-168), mặc định 24"}}, ["plant_id"]),
    _fn("get_care_history", "Lịch sử chăm sóc thủ công và lịch sử tưới tự động của một cây.",
        {**_PID, "limit": {"type": "integer", "description": "Số bản ghi, tối đa 30"}}, ["plant_id"]),
    _fn("assess_plant_health", "Đánh giá tình trạng cây bằng rule engine của hệ thống: trạng thái, điểm ưu tiên, danh sách vấn đề kèm mã lý do và bằng chứng.", _PID, ["plant_id"]),
    _fn("rank_plants_by_priority", "Xếp hạng các cây cần được ưu tiên chăm sóc theo điểm của rule engine.",
        {"top_k": {"type": "integer", "description": "Số cây trả về, mặc định 5"}}),
    _fn("get_species_care_guide", "Hướng dẫn chăm sóc chuẩn của một loài (tưới, ánh sáng, đất, phân bón, nhiệt độ, độc tính).",
        {"species_id": {"type": "string", "description": "speciesId, hoặc plant_id để lấy loài của cây đó"}}, ["species_id"]),
    _fn("get_disease_info", "Thông tin bệnh trong danh mục: triệu chứng, nguyên nhân, cách xử lý theo mức độ, phòng ngừa.",
        {"disease_id": {"type": "string"}}, ["disease_id"]),
    _fn("get_device_alerts", "Cảnh báo của thiết bị IoT gắn với cây và các vấn đề hệ thống phát hiện (để giải thích cảnh báo).", _PID, ["plant_id"]),
    _fn("propose_care_action", "Tạo ĐỀ XUẤT hành động chăm sóc để người dùng xác nhận trong app (không tự thực hiện).",
        {**_PID,
         # Khớp enum CareTaskType của app Android để app ghi thẳng vào careSchedules
         "task_type": {"type": "string", "enum": ["WATERING", "FERTILIZING", "PRUNING", "SPRAYING", "HEALTH_CHECK", "OTHER"],
                       "description": "SPRAYING = phun sương/phun thuốc; HEALTH_CHECK = kiểm tra cây; OTHER = chuyển chỗ, thay chậu..."},
         "title": {"type": "string", "description": "Tiêu đề ngắn bằng tiếng Việt"},
         "reason": {"type": "string", "description": "Lý do, dẫn số liệu/mã lý do làm căn cứ"},
         "due_in_hours": {"type": "number", "description": "Thực hiện sau bao nhiêu giờ, 0 = ngay"},
         "repeat_interval_days": {"type": ["integer", "null"], "description": "Lặp lại mỗi n ngày, null nếu làm một lần"}},
        ["plant_id", "task_type", "title", "reason", "due_in_hours", "repeat_interval_days"]),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOL_SPECS]
