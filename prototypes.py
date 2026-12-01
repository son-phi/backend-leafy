# Nhận diện LOÀI MỚI không cần huấn luyện lại (few-shot theo nguyên mẫu).
from __future__ import annotations
#
# Ý tưởng: backbone DINOv2 (giữ nguyên) biến mỗi ảnh thành 1 vector đặc trưng 1024 chiều. Với loài mới, admin gửi
# vài ảnh mẫu (5–20 ảnh) → lưu vector đã chuẩn hoá của từng ảnh; "nguyên mẫu" = trung bình các vector đó.
# Khi nhận diện: so cosine vector ảnh với từng nguyên mẫu, đổi điểm tương đồng thành xác suất rồi gộp với
# kết quả của lớp phân loại 47 loài. Không cập nhật trọng số nào → không phải train lại trên Kaggle.
#
# Lưu trữ: D:\DATN\prototypes\<tên>.npy (ma trận N×1024 float32) + index.json (thông tin từng loài).
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np

# Điểm cosine (với nguyên mẫu) để coi là "giống loài mới". DINOv2 ViT-L: cùng loài thường 0,6–0,85; khác loài 0,2–0,5.
# Chỉnh bằng biến môi trường sau khi chạy eval_prototypes.py trên ảnh thật.
MIN_SIM = float(os.environ.get("PROTO_MIN_SIM", "0.55"))     # tại ngưỡng này xác suất = 50 %
TEMPERATURE = float(os.environ.get("PROTO_TEMP", "0.04"))    # càng nhỏ chuyển 0 → 1 càng gắt
MIN_SHOTS = int(os.environ.get("PROTO_MIN_SHOTS", "3"))
MAX_SHOTS = int(os.environ.get("PROTO_MAX_SHOTS", "50"))
LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-'()]{1,79}$")


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8, None)


def sim_to_prob(sim: float) -> float:
    return float(1.0 / (1.0 + np.exp(-(sim - MIN_SIM) / TEMPERATURE)))


def _file_name(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_") + ".npy"


class PrototypeStore:
    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        self.lock = threading.Lock()
        self.meta: dict[str, dict] = {}
        self.samples: dict[str, np.ndarray] = {}     # label → N×D (đã chuẩn hoá)
        self.labels: list[str] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)   # K×D nguyên mẫu (đã chuẩn hoá)
        self._load()

    # ---------- đọc / ghi ----------
    def _load(self) -> None:
        if self.index_path.is_file():
            self.meta = json.loads(self.index_path.read_text(encoding="utf-8"))
        for label, info in list(self.meta.items()):
            path = self.dir / info["file"]
            if path.is_file():
                self.samples[label] = _normalize(np.load(path))
            else:
                self.meta.pop(label)
        self._rebuild()

    def _save_index(self) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.index_path)

    def _rebuild(self) -> None:
        self.labels = sorted(self.samples)
        if self.labels:
            self.matrix = _normalize(np.stack([self.samples[l].mean(0) for l in self.labels]))
        else:
            self.matrix = np.zeros((0, 0), dtype=np.float32)

    # ---------- quản lý ----------
    def enroll(self, label: str, embeddings: np.ndarray, replace: bool = False, source: str = "") -> dict:
        emb = _normalize(embeddings)
        with self.lock:
            if not replace and label in self.samples:
                emb = np.concatenate([self.samples[label], emb])
            emb = emb[-MAX_SHOTS:]
            info = {"file": _file_name(label), "shots": int(len(emb)), "updatedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "source": source or self.meta.get(label, {}).get("source", "")}
            np.save(self.dir / info["file"], emb.astype(np.float32))
            self.samples[label] = emb
            self.meta[label] = info
            self._save_index()
            self._rebuild()
            return self.describe(label)

    def remove(self, label: str) -> bool:
        with self.lock:
            info = self.meta.pop(label, None)
            if info is None:
                return False
            self.samples.pop(label, None)
            (self.dir / info["file"]).unlink(missing_ok=True)
            self._save_index()
            self._rebuild()
            return True

    def describe(self, label: str) -> dict:
        emb = self.samples[label]
        proto = _normalize(emb.mean(0))
        # độ "chặt" của tập mẫu: cosine trung bình mẫu ↔ nguyên mẫu (thấp < 0,6 → ảnh mẫu lẫn lộn/kém)
        cohesion = float((emb @ proto).mean())
        return {"label": label, **self.meta[label], "cohesion": round(cohesion, 3)}

    def all(self) -> list[dict]:
        with self.lock:
            return [self.describe(l) for l in self.labels]

    # ---------- nhận diện ----------
    def match(self, feature: np.ndarray) -> list[tuple[str, float, float]]:
        """→ [(label, cosine, xác suất)] giảm dần theo cosine."""
        with self.lock:
            if not self.labels:
                return []
            sims = self.matrix @ _normalize(feature.reshape(-1))
            labels = list(self.labels)
        order = np.argsort(-sims)
        return [(labels[i], float(sims[i]), sim_to_prob(float(sims[i]))) for i in order]


def merge(head_probs: np.ndarray, head_labels: list[str], matches: list[tuple[str, float, float]],
          top_k: int) -> list[tuple[str, float, str]]:
    """Gộp xác suất lớp phân loại (47 loài) với loài mới.
    p_new = xác suất cao nhất của loài mới; xác suất loài cũ nhân (1 − p_new) để tổng vẫn ≈ 1.
    → [(label, xác suất, nguồn 'model' | 'prototype')] top_k."""
    p_new = matches[0][2] if matches else 0.0
    items = [(head_labels[i], float(p) * (1.0 - p_new), "model") for i, p in enumerate(head_probs)]
    if matches:
        rest = 1.0 - p_new
        # loài mới đứng nhì trở đi: chia phần còn lại theo xác suất của chúng (không vượt quá loài mới đứng đầu)
        items.append((matches[0][0], p_new, "prototype"))
        for label, _, p in matches[1:]:
            items.append((label, min(p, p_new) * rest, "prototype"))
    total = sum(p for _, p, _ in items) or 1.0
    items = [(l, p / total, s) for l, p, s in items]
    items.sort(key=lambda t: -t[1])
    return items[:top_k]
