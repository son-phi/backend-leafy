"""Truy cập Firestore (production leafyapp-cf95a), chỉ đọc, luôn giới hạn theo uid.

Cấu trúc dữ liệu (khảo sát trực tiếp 05/12/2026):
- users/{uid}/plants/{plantId}: name, speciesId, healthStatus, plantedDate, customThreshold, useSpeciesThresholds
    ├─ careSchedules/{id}: title, taskType, repeatIntervalDays, nextDueAt, active, note
    ├─ careLogs/{id}: title, taskType, performedAt, careScheduleId, note
    └─ diagnoses/{id}: diseaseId, severity, confidence, lesionAreaPercent, createdAt, treatmentSnapshot
- species/{speciesId}: commonName, threshold{soilMoisture/temperature/airHumidity/light Min/Max}, careGuide, ...
- diseases/{aiLabel}: nameVi, symptoms, causes, treatmentMild/Moderate/Severe, prevention, ...
- iotPlantLinks/{sha256(plantPath)}: deviceId, nodeId, linkVersion
- devices/{deviceId}: ownerId
    ├─ nodes/{nodeId}: plantRef, desiredConfig.thresholds (ngưỡng tưới tự động)
    ├─ sensorData/{id}: nodeId, capturedAtMs, soilMoisturePct, temperatureC, airHumidityPct, lightLux, *Valid
    ├─ wateringLogs/{id}: plantRef.userPlantId, startedAtMs, durationMs, reason, result
    └─ alerts/{id}: nodeId, type, severity, openedAtMs, resolvedAtMs
- iotShadows/{deviceId}: status.online/lastSeenAtMs, nodes.{nodeId}.telemetry/state
"""
from __future__ import annotations

import hashlib
import threading
import time
from datetime import datetime
from typing import Any

import firebase_admin
from firebase_admin import auth, credentials, firestore
from google.cloud.firestore_v1.base_query import FieldFilter

from .config import settings

_lock = threading.Lock()
_db = None


def get_db():
    global _db
    with _lock:
        if _db is None:
            if not firebase_admin._apps:
                firebase_admin.initialize_app(credentials.Certificate(settings.firebase_credentials))
            _db = firestore.client()
    return _db


def verify_id_token(id_token: str) -> str:
    """Trả về uid từ Firebase ID token do app Android gửi lên."""
    get_db()
    return auth.verify_id_token(id_token)["uid"]


def _ms(v: Any) -> int | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    if isinstance(v, datetime):
        return int(v.timestamp() * 1000)
    return None


def _doc(snap) -> dict | None:
    if not snap.exists:
        return None
    d = snap.to_dict() or {}
    d["id"] = snap.id
    return d


class _TTLCache:
    """Cache nhỏ cho danh mục ít đổi (species, diseases)."""

    def __init__(self, ttl: float = 600):
        self.ttl, self.data = ttl, {}

    def get(self, key, loader):
        hit = self.data.get(key)
        if hit and time.time() - hit[0] < self.ttl:
            return hit[1]
        val = loader()
        self.data[key] = (time.time(), val)
        return val


_catalog_cache = _TTLCache()


class FirebaseRepo:
    """Mọi truy vấn dữ liệu cá nhân đều đi qua uid, nên người dùng không đọc được cây của người khác."""

    def __init__(self, uid: str):
        self.uid = uid
        self.db = get_db()

    # ---------- cây ----------
    def _plants_ref(self):
        return self.db.collection("users").document(self.uid).collection("plants")

    def list_plants(self) -> list[dict]:
        return [_doc(s) for s in self._plants_ref().stream()]

    def get_plant(self, plant_id: str) -> dict | None:
        return _doc(self._plants_ref().document(plant_id).get())

    def find_plants(self, query: str) -> list[dict]:
        q = query.strip().lower()
        out = []
        for p in self.list_plants():
            names = [p.get("name", ""), p.get("speciesId", "")]
            sp = self.get_species(p.get("speciesId")) if p.get("speciesId") else None
            if sp:
                names += [sp.get("commonName", ""), sp.get("scientificName", "")]
            if any(q in (n or "").lower() for n in names):
                out.append(p)
        return out

    def care_schedules(self, plant_id: str) -> list[dict]:
        ref = self._plants_ref().document(plant_id).collection("careSchedules")
        return [_doc(s) for s in ref.stream()]

    def care_logs(self, plant_id: str, limit: int = 20) -> list[dict]:
        ref = self._plants_ref().document(plant_id).collection("careLogs")
        q = ref.order_by("performedAt", direction=firestore.Query.DESCENDING).limit(limit)
        return [_doc(s) for s in q.stream()]

    def diagnoses(self, plant_id: str, limit: int = 5) -> list[dict]:
        ref = self._plants_ref().document(plant_id).collection("diagnoses")
        q = ref.order_by("createdAt", direction=firestore.Query.DESCENDING).limit(limit)
        return [_doc(s) for s in q.stream()]

    # ---------- danh mục ----------
    def get_species(self, species_id: str | None) -> dict | None:
        if not species_id:
            return None
        return _catalog_cache.get(
            ("species", species_id), lambda: _doc(self.db.collection("species").document(species_id).get())
        )

    def all_species(self) -> list[dict]:
        return _catalog_cache.get(("species", "*"), lambda: [_doc(s) for s in self.db.collection("species").stream()])

    def find_species(self, query: str) -> list[dict]:
        q = query.strip().lower()
        out = []
        for sp in self.all_species():
            guide = sp.get("careGuide") or {}
            names = [sp["id"], sp.get("commonName"), sp.get("scientificName"), guide.get("englishName"),
                     *(guide.get("otherNames") or [])]
            if any(n and (q == n.lower() or q in n.lower()) for n in names):
                out.append(sp)
        return out

    def get_disease(self, disease_id: str | None) -> dict | None:
        if not disease_id:
            return None
        return _catalog_cache.get(
            ("disease", disease_id), lambda: _doc(self.db.collection("diseases").document(disease_id).get())
        )

    # ---------- IoT ----------
    def plant_link(self, plant_id: str) -> dict | None:
        """Node IoT đang gắn với cây (iotPlantLinks/{sha256(plantPath)})."""
        path = f"users/{self.uid}/plants/{plant_id}"
        link = _doc(self.db.collection("iotPlantLinks").document(hashlib.sha256(path.encode()).hexdigest()).get())
        if not link or link.get("plantPath") != path:
            return None
        # Quyền đọc dựa trên link trỏ đúng cây của uid (thiết bị có thể thuộc vườn dùng chung).
        device = _doc(self.db.collection("devices").document(link["deviceId"]).get())
        node = _doc(
            self.db.collection("devices").document(link["deviceId"]).collection("nodes").document(link["nodeId"]).get()
        )
        return {"deviceId": link["deviceId"], "nodeId": link["nodeId"], "linkVersion": link.get("linkVersion"),
                "device": device, "node": node}

    def shadow(self, device_id: str) -> dict | None:
        return _doc(self.db.collection("iotShadows").document(device_id).get())

    def sensor_readings(self, device_id: str, node_id: str, hours: int) -> list[dict]:
        """Mẫu cảm biến của node trong `hours` giờ gần nhất, cũ → mới.

        Chỉ lọc theo capturedAtMs trên server (index đơn trường có sẵn) rồi lọc nodeId ở client,
        để không phụ thuộc composite index chưa được tạo.
        """
        hours = max(1, min(hours, settings.sensor_max_hours))
        since = int(time.time() * 1000) - hours * 3600 * 1000
        ref = self.db.collection("devices").document(device_id).collection("sensorData")
        q = (ref.where(filter=FieldFilter("capturedAtMs", ">=", since))
             .order_by("capturedAtMs", direction=firestore.Query.DESCENDING)
             .limit(settings.sensor_max_docs))
        rows = [s.to_dict() for s in q.stream()]
        rows = [r for r in rows if r.get("nodeId") == node_id]
        rows.reverse()
        return rows

    def watering_logs(self, device_id: str, plant_id: str, limit: int = 20) -> list[dict]:
        ref = self.db.collection("devices").document(device_id).collection("wateringLogs")
        q = ref.order_by("startedAtMs", direction=firestore.Query.DESCENDING).limit(limit * 3)
        out = []
        for s in q.stream():
            d = s.to_dict()
            refs = [d.get("plantRef") or {}] + list(d.get("plantRefs") or [])
            if any((r or {}).get("userPlantId") == plant_id for r in refs):
                out.append(d)
            if len(out) >= limit:
                break
        return out

    def device_alerts(self, device_id: str, node_id: str | None, limit: int = 20) -> list[dict]:
        ref = self.db.collection("devices").document(device_id).collection("alerts")
        q = ref.order_by("openedAtMs", direction=firestore.Query.DESCENDING).limit(limit * 3)
        rows = [s.to_dict() for s in q.stream()]
        if node_id:
            rows = [r for r in rows if r.get("nodeId") in (node_id, None)]
        return rows[:limit]


__all__ = ["FirebaseRepo", "verify_id_token", "get_db", "_ms"]
