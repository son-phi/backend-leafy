# Leafy Assistant — trợ lý chăm sóc cây dùng LLM

Server riêng (không cần torch), đọc dữ liệu **trực tiếp từ Firestore production** (`leafyapp-cf95a`) qua Firebase Admin SDK, chỉ đọc.

## Kiến trúc

```
App Android ──(Firebase ID token)──► chat_server.py /chat
                                         │
                                  assistant/agent.py      vòng lặp OpenAI function calling
                                         │ gọi tool
                                  assistant/tools.py      10 tool, gắn với uid người hỏi
                     ┌───────────────────┼──────────────────────┐
     assistant/firebase_repo.py   assistant/sensor_features.py   assistant/rules.py
     truy vấn Firestore           tóm tắt chuỗi cảm biến          rule engine: mã lý do
                                  theo ngưỡng của loài            + điểm ưu tiên
```

- **LLM không tự tính toán hay tự kết luận.** Tình trạng cây và thứ tự ưu tiên do `rules.py` quyết định (xác định, kiểm chứng được); LLM gọi tool, rồi giải thích mã lý do và bằng chứng.
- **Sensor-to-Language Abstraction** (`sensor_features.py`): hàng nghìn mẫu `devices/{id}/sensorData` được rút gọn thành giá trị mới nhất, trung bình/min/max, xu hướng 6h, số giờ ngoài ngưỡng tối ưu của loài, và dự báo thời điểm chạm ngưỡng tưới.
- **Hành động chỉ là đề xuất**: `propose_care_action` trả về `proposals` để app hiển thị nút xác nhận; server không ghi gì vào Firestore.

## Dữ liệu Firestore được dùng

| Dữ liệu | Đường dẫn |
|---|---|
| Cây | `users/{uid}/plants/{plantId}` (+ `careSchedules`, `careLogs`, `diagnoses`) |
| Loài, bệnh | `species/{id}` (threshold, careGuide), `diseases/{aiLabel}` |
| Cây ↔ node | `iotPlantLinks/{sha256("users/{uid}/plants/{pid}")}` → deviceId, nodeId |
| Cảm biến | `devices/{deviceId}/sensorData` (lọc theo nodeId) |
| Tưới, cảnh báo | `devices/{deviceId}/wateringLogs`, `devices/{deviceId}/alerts` |
| Trạng thái thiết bị | `iotShadows/{deviceId}` |

## Cài đặt và chạy

```powershell
cd D:\DATN\backend-leafy
python -m venv .venv-chat
.venv-chat\Scripts\python -m pip install -r requirements_assistant.txt
copy .env.example .env    # điền OPENAI_API_KEY
.venv-chat\Scripts\python chat_server.py --port 8001
```

Thử nhanh không qua HTTP (cần `OPENAI_API_KEY`):

```powershell
.venv-chat\Scripts\python -m assistant.agent <uid> "Cây nào cần được chăm sóc trước?"
```

## API

Header bắt buộc: `Authorization: Bearer <Firebase ID token>` (trong app: `FirebaseAuth.getInstance().currentUser.getIdToken(false)`).
Khi `ASSISTANT_DEV_MODE=1` có thể dùng `X-Debug-Uid: <uid>` để thử.

| Method | Path | Mô tả |
|---|---|---|
| POST | `/chat` | `{"message": "...", "history": [{"role":"user","content":"..."}, ...]}` → `answer`, `proposals`, `toolTrace`, `usage`, `latencyMs` |
| GET | `/plants/priority?top_k=5` | Xếp hạng cây cần ưu tiên (không dùng LLM) |
| GET | `/plants/{plantId}/assessment` | Đánh giá một cây (không dùng LLM) |
| GET | `/health` | Kiểm tra kết nối Firebase và cấu hình LLM |

Server không lưu hội thoại; app gửi lại tối đa 12 lượt gần nhất trong `history`.
`toolTrace` và `usage` được trả về để phục vụ phần đánh giá (độ chính xác gọi tool, token, độ trễ).

## Tool cho LLM

`list_my_plants`, `get_plant_overview`, `get_sensor_summary`, `get_care_history`, `assess_plant_health`,
`rank_plants_by_priority`, `get_species_care_guide`, `get_disease_info`, `get_device_alerts`, `propose_care_action`.

## Giới hạn hiện tại

- Chỉ đọc cây cá nhân `users/{uid}/plants`; cây trong vườn chung (`gardens`) chưa hỗ trợ.
- `sensorData` chưa có composite index `(nodeId, capturedAtMs)` nên server lọc theo thời gian rồi lọc node phía client (tối đa `SENSOR_MAX_DOCS` mẫu). Nếu tạo index đó thì có thể đổi sang truy vấn thẳng.
- Chưa có RAG trên tài liệu ngoài; kiến thức chăm sóc lấy từ `species.careGuide` và `diseases`.
