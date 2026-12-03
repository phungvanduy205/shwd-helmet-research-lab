# SHWD — Hệ thống nhận diện mũ bảo hộ (YOLOv8n & YOLO11n)

Ứng dụng web nhận diện và đối chiếu trực tiếp hai mô hình **YOLOv8n** và **YOLO11n** trong bài toán phát hiện đội mũ bảo hộ lao động (`0: hat` — có mũ, `1: person` — không mũ) trên ảnh tĩnh, webcam và video.

- **Frontend:** React, TypeScript, Vite (`frontend/`)
- **Backend & Inference:** Python, FastAPI, PyTorch, Ultralytics (`backend/`)
- **Scripts huấn luyện & đánh giá:** (`scripts/`)

---

## 1. Cấu trúc thư mục chính

```text
├── backend/              # API FastAPI (/api/predict, /api/dataset, /api/experiments, /api/quality)
│   ├── app.py            # Máy chủ suy luận & phục vụ dữ liệu đánh giá
│   ├── dataset.py        # Đọc và phân trang dữ liệu SHWD
│   ├── quality_metrics.py# Chuẩn hóa chỉ số đánh giá Val / Test
│   └── test_app.py       # Bộ kiểm thử đơn vị API backend (67 test)
├── frontend/             # Giao diện web React + TypeScript
│   ├── src/screens/      # 5 màn hình: Tổng quan, Nhận diện, Dữ liệu, Thực nghiệm, So sánh
│   ├── src/components/   # Biểu đồ 100 epoch, ma trận nhầm lẫn, bảng đối chiếu, modal xem mẫu
│   └── scripts/          # Kiểm tra dữ liệu & regression test frontend
├── scripts/              # Script huấn luyện, đánh giá COCO/Ultralytics và kiểm chứng dữ liệu
├── setup.ps1             # Cài đặt môi trường Python (.venv) & thư viện
├── start.ps1             # Khởi chạy nhanh backend + frontend
└── train_models.ps1      # Quy trình huấn luyện & đánh giá chuẩn hóa
```

*(Lưu ý: Dữ liệu ảnh `datasets/`, trọng số/kết quả `runs/`, `weights/` và môi trường `.venv/`, `node_modules/` được loại trừ khỏi Git theo `.gitignore`.)*

---

## 2. Các chức năng trên giao diện Web

1. **Tổng quan:** Giới thiệu bài toán, mẫu trực quan SHWD kèm bounding box ground-truth và thống kê tổng số ảnh/nhãn (`Train / Val / Test`).
2. **Nhận diện (Camera / Ảnh / Video):**
   - So sánh song song kết quả **YOLOv8** và **YOLO11** cạnh nguồn gốc (`1. Gốc | 2. YOLOv8 | 3. YOLO11`).
   - Hỗ trợ webcam trực tiếp, kéo-thả/dán ảnh từ clipboard (`Ctrl+V`) và phân tích từng khung hình video MP4/WebM tại trình duyệt.
   - Ảnh tĩnh hỗ trợ suy luận cắt lưới 2×2 chồng lấn theo batch (`tiling=true`) giúp cải thiện khả năng phát hiện người ở xa.
3. **Dữ liệu:** Duyệt thư viện ảnh SHWD theo tập (`Train / Val / Test`), lọc theo nhãn (`Có mũ`, `Không mũ`, `Cả hai`) và phóng to kiểm tra ground-truth.
4. **Thực nghiệm:** Hiển thị thông số huấn luyện 100 epoch, biểu đồ đường cong học tương tác (`mAP@50`, `Loss`) và bảng lịch sử từng epoch.
5. **So sánh:** Đối chiếu chi tiết **YOLOv8n** và **YOLO11n** trên tập `TEST` / `VAL` kèm bảng mục tiêu, ma trận nhầm lẫn, đường cong F1 và tải báo cáo.

---

## 3. Cài đặt & Khởi chạy

### Bước 1: Tải dữ liệu & trọng số mô hình (bắt buộc để chạy đủ web & suy luận)

- Tải gói `SHWD_Data_And_Models.zip` (gồm `datasets/`, `runs/` và `backend/models/`) từ Google Drive:
  https://drive.google.com/drive/folders/1RNbDO88MHB9MngC6Iz1rRSqBAKeYY7af?usp=sharing
- Giải nén trực tiếp vào **thư mục gốc của dự án** sao cho các thư mục `datasets/`, `runs/` và `backend/models/` nằm ngang hàng với `backend/`, `frontend/`.

### Bước 2: Cài đặt nhanh (Windows PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

- Máy không có GPU NVIDIA dùng `.\setup.ps1 -Cpu`.
- Chạy ép suy luận trên CPU nếu cần: `.\start.ps1 -InferenceDevice cpu`.

### Khởi chạy thủ công (Backend + Frontend)

```powershell
# 1. Backend FastAPI (http://127.0.0.1:8000)
$env:PYTHONUTF8='1'
$env:SHWD_INFERENCE_DEVICE='auto'
$env:SHWD_HELMET_VERIFIER='off'
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

# 2. Frontend Vite (http://127.0.0.1:5173)
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

---

## 4. Kiểm thử & Build

```powershell
# Kiểm thử Backend (67 tests)
.\.venv\Scripts\python.exe -m unittest backend.test_app -q

# Kiểm thử dữ liệu, regression & build Production Frontend
node frontend/scripts/check-data.cjs
cd frontend
npm run test:metrics
npm run test:comparison
npm run build
```

---

## 5. Quy ước nhãn & đọc kết quả

- `0 = hat`: Đầu đội mũ bảo hộ.
- `1 = person`: Đầu không đội mũ bảo hộ (tập trung vùng đầu, không phải toàn thân).
- Số lượng đếm hiển thị theo từng khung hình (`frame`), không theo dõi ID người xuyên suốt video.
