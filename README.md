# SHWD - Nhận diện mũ bảo hộ

Ứng dụng của Phùng Văn Duy và thực nghiệm mô hình của Triệu Tiến Đạt: **YOLOv8n / YOLO11n**, camera, ảnh, video, train/val/test, so sánh và báo cáo. React + TypeScript cho giao diện; Python + FastAPI + PyTorch/Ultralytics cho ML. Không đăng nhập.

## Tìm nhanh

- Bộ 10k bàn giao: `datasets/Official/SHWD_10K/Train`, `Val`, `Test` (mỗi tập có `images`, `labels`).
- Mở nhanh: `datasets/Official/Train`, `Val`, `Test`; ảnh có nhãn vẽ sẵn ở `datasets/Official/SHWD_10K/Preview`.
- Chỉ mở dữ liệu chính thức trong `datasets/Official/SHWD_10K`; các bản thử nghiệm/lịch sử đã đưa vào `Archive/2026-11-12/Datasets`.
- Ứng dụng: `backend`, `frontend`; công cụ kiểm tra/huấn luyện: `scripts`.
- Kết quả huấn luyện: `runs`; báo cáo tổng hợp: `docs/reports/PROJECT_HISTORY_MASTER_20261112.md`.
- Tệp thử nghiệm cũ: `Archive`; đã chuyển ra khỏi thư mục dữ liệu chính thức, không xóa vĩnh viễn.
- Lịch sử báo cáo trung gian và manifest SHA-256: `Archive/2026-11-12/Reports_History_Consolidated`.

## Mở ứng dụng

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Mở `http://127.0.0.1:5173`. Backend ở `127.0.0.1:8000`. Setup cần Internet và tạo môi trường GPU `.venv`; máy không có NVIDIA dùng `setup.ps1 -Cpu`. Nếu đã cài môi trường, chỉ chạy `start.ps1`. Launcher không thay dịch vụ đang chiếm cổng; Ctrl+C dừng dịch vụ do launcher tạo.

Nếu đang huấn luyện trên GPU hoặc GPU phản hồi chậm khi chạy pin, có thể mở ứng dụng bằng `start.ps1 -InferenceDevice cpu`. Giao diện ghi rõ CPU; model/trọng số giữ nguyên. Mặc định `auto` để Ultralytics chọn thiết bị; `-InferenceDevice 0` chọn GPU 0. Khi chạy backend trực tiếp, cấu hình tương ứng là biến môi trường `SHWD_INFERENCE_DEVICE=cpu`. Đây là lựa chọn thiết bị suy luận, không đổi thiết bị huấn luyện hoặc benchmark trong báo cáo.

- **Nhận diện / Camera / Ảnh:** bật camera và cấp quyền, hoặc tải JPEG/PNG/WebP tối đa 5 MB/16 MP. Không thu âm. Backend nhận các frame JPEG; kết quả nằm trên đúng ảnh đã phân tích, bên cạnh live preview.
- **Nhận diện / Tệp video:** chọn video MP4/WebM, bấm phát hoặc Phân tích video. Video phát tại trình duyệt, tối đa 250 MB; chỉ gửi frame được lấy mẫu, không gửi cả video lên backend. Dừng/đổi nguồn hủy request. Kết quả giữ đúng timestamp của frame, không phủ lên sai frame đang chạy.
- **Dữ liệu:** thư viện ảnh phân trang kèm nhãn ground truth; đây không phải kết quả model. Phiên bản dữ liệu và giới hạn đánh giá xem `docs/reports/PROJECT_HISTORY_MASTER_20261112.md`.
- **Thực nghiệm:** mở Công cụ → Thực nghiệm. Tự đọc tiến độ thật và kết quả đã đánh giá; có loss curves, confusion matrix, ảnh lỗi và tải báo cáo Word khi hoàn tất. Kết quả JSON nhập thêm được lưu riêng trong trình duyệt.
- **So sánh:** mặc định bản n; chọn train/val/test. Chưa có số liệu thì hiển thị trống, không thay bằng benchmark COCO hay số giả.

## Huấn luyện trên bộ chính thức 10k

Bộ bàn giao chính thức nằm ở `datasets/Official/SHWD_10K` với `Train` (7.000 ảnh), `Val` (1.500 ảnh), `Test` (1.500 ảnh).
Mỗi tập có `images` và `labels`. Cấu hình YOLO nằm trong `data.yaml` cùng thư mục.
Đường dẫn đang dùng trong code vẫn là `datasets/shwd_reviewed_v11`; ảnh, nhãn và phân tập được giữ nguyên, không trộn ảnh thử nghiệm.
Manifest bàn giao chỉ đổi đường dẫn thư mục; bản nguồn được giữ trong `Provenance`. Kiểm tra toàn bộ cặp ảnh-nhãn, mã băm và hình học YOLO bằng `scripts/verify_official_dataset.py`.

```powershell
powershell -ExecutionPolicy Bypass -File .\train_models.ps1 -Epochs 100 -Batch 8 -IncludeTest
```

Đây là quy trình chốt cấu hình và đánh giá cuối: audit → train YOLOv8n → đánh giá train/val/test → phân tích lỗi/tốc độ → đăng ký camera → tương tự YOLO11n → xuất Word/CSV/PNG → kiểm tra nhận diện thật. Chạy lần lượt trên GPU, cùng 640 px, batch 8, AdamW lr0=0.001, seed 42. Tối đa 100 epoch, early stopping patience 25; best.pt chọn bằng validation. Không dùng test để chọn checkpoint hay tinh chỉnh tiếp cấu hình. `-IncludeTest` được giữ để tương thích; quy trình hoàn chỉnh luôn đánh giá tập test đã giữ lại.

Giữ máy hoạt động trong lúc huấn luyện. Tiến độ ở `runs/workflow.json`, `runs/<run>/status.json`; log phiên đang chạy ở `docs/training-yolov8n-full.log` và `docs/full-workflow-final.log`. Không mở thêm một workflow trong lúc lượt hiện tại còn chạy.

Nếu bị gián đoạn, sau khi tiến trình cũ đã dừng, chạy tiếp đúng tiền tố/cấu hình:

```powershell
.venv\Scripts\python.exe -X utf8 scripts/full_workflow.py --prefix shwd_full_20261019 --epochs 100 --batch 8 --workers 4 --device 0
```

Script dùng `last.pt` để resume, giữ nguyên các bước đã hoàn tất, dừng khi có lỗi. Muốn thí nghiệm mới dùng tiền tố mới. Không được coi file best.pt của một lượt đang học là kết quả cuối.

## Kết quả và bằng chứng

- `runs/<run>/shwd-run.json`, `args.yaml`: môi trường và cấu hình thực tế; `results.csv/png`: lịch sử học.
- `metrics-train.json`, `metrics-val.json`, `metrics-test.json`: P/R/mAP/timing và SHA256 checkpoint nguồn.
- `evaluation_test/`: confusion matrix, PR/F1 curves và đồ thị của evaluator.
- `error-analysis/`: TP/FP/FN ở confidence 0.35, dự đoán test, ảnh đối chiếu GT/dự đoán có nhiều lỗi nhất; benchmark 10 warmup + 100 lượt batch=1, đồng bộ GPU.
- `runs/reports/`: bảng CSV, hình so sánh, báo cáo Markdown và `bao-cao-thuc-nghiem.docx`, chỉ tạo khi hai mô hình đã có đủ kết quả.
- `runs/reports/du-lieu-dien-docx.docx` (kèm `.md`): dữ liệu đối chiếu từng đề mục Chương 2–3 của DOCX gốc, gồm bảng số liệu, ma trận nhầm lẫn dạng số, đường dẫn hình và nội dung gợi ý để sao chép. Mục tốc độ video ghi rõ khi chưa có phép đo đầu-cuối trên video thực.
- `backend/models/<model>/best.pt` và `best.json`: trọng số SHWD đã đăng ký; backend kiểm tra SHA256, task và nhãn trước khi dùng.
- `docs/completion-verification.json`: kiểm chứng suy luận thật qua API bằng hai trọng số đã đăng ký, chỉ tạo khi kiểm tra cuối thành công.

Báo cáo Word dùng thư viện Node `docx` có sẵn trong Codex runtime tại máy. Khi chuyển dự án sang máy khác, cài công cụ xuất Word bằng `npm install --prefix scripts/report docx@9.6.1`; phần ứng dụng và huấn luyện vẫn dùng môi trường ở trên. Không sửa DOCX phân công gốc.

Trước khi xuất báo cáo, `generate_report.py` mặc định đo lại benchmark predict của hai model liên tiếp sau khi huấn luyện xong, ghi trạng thái cắm sạc/chạy pin và cập nhật kết quả công bố. Nếu chỉ muốn xuất lại tài liệu từ số liệu hiện có mà không dùng GPU, thêm `--reuse-timings`. Các độ trễ trong `metrics-*.json` vẫn là phép đo của lần đánh giá tương ứng; bảng benchmark trong báo cáo là phép đo predict riêng.

Chi tiết phương pháp và phân công: `docs/phan-viec-trieu-tien-dat.md`.

## Đọc kết quả đúng

`0=hat`: đầu có mũ bảo hộ; `1=person`: đầu không mũ, không phải toàn thân. Số đếm theo frame, không phải người duy nhất. Không có detection không có nghĩa hiện trường an toàn.

mAP@50 và mAP@50–95 là AP trung bình trên lớp; P/R của evaluator và bảng lỗi tại confidence 0.35 có cách chọn điểm vận hành khác nhau. FPS của evaluator là nghịch đảo preprocess+inference+postprocess, không gồm loss/giải mã ảnh/camera/HTTP. Benchmark predict bổ sung tính từ ảnh đã giải mã đến hộp trên CPU; latency API và FPS camera là các phép đo khác.

Dữ liệu mất cân bằng, chỉ một seed mỗi kiến trúc; cần xem riêng từng lớp và ảnh lỗi. Chưa loại trừ toàn bộ ảnh gần trùng hoặc xác nhận trong mọi cảnh công trường. Thử camera thật với mũ bảo hộ, khoảng cách/ánh sáng khác nhau để đánh giá phạm vi sử dụng.

## Kiểm tra kỹ thuật

### Bảng mục tiêu đánh giá

Trong **So sánh**, chọn VAL hoặc TEST để xem bảng thực đo, mục tiêu và trạng thái
cho từng checkpoint. Bảng có P/R/F1 tổng hợp và từng lớp, ma trận nhầm lẫn,
chênh lệch Val–Test, AP vật thể nhỏ, thời gian suy luận và FPS. FPS camera được
giữ riêng; chưa đo thì hiển thị “Chưa đo”. Có tải Word, CSV và Markdown.

Các ngưỡng là mục tiêu của nhóm, không phải chuẩn chung cho mọi công trường:
P/R tổng hợp ≥90%, mAP50 ≥90%, mAP50–95 ≥60%, F1 ≥90%, Recall Không mũ ≥95%,
Precision Không mũ và P/R Mũ bảo hộ ≥90%, nhầm chéo <5%, chênh Val–Test ≤3 điểm %,
độ trễ <30 ms, FPS ≥15 và AP nhỏ ≥50%. Không nâng số đo để đánh dấu đạt.

```powershell
.venv\Scripts\python.exe -X utf8 -m pip install -r scripts/requirements-evaluation.txt
.venv\Scripts\python.exe -X utf8 scripts/build_quality_report.py --docx
# Dùng cache YOLOv8; chờ YOLO11 baseline đủ 100 epoch, đánh giá best.pt đã đóng băng.
.venv\Scripts\python.exe -X utf8 scripts/complete_quality_evaluation.py --wait-for-baseline --device 0
```

Không mở thêm tác vụ đánh giá khi tác vụ hiện tại đang chờ/chạy.
Trạng thái ở `runs/quality/evaluation-status.json`. Mỗi đầu ra chi tiết chỉ tạo
trong thư mục mới; không ghi đè dataset, checkpoint hoặc đăng ký model camera.
Confidence chọn trên validation, khóa cùng SHA256 trước khi đánh giá test;
ngưỡng chẩn đoán chưa đạt được ghi rõ và không tự áp dụng cho camera.

AP nhỏ dùng COCOeval trên diện tích nhãn theo pixel ảnh gốc (ngưỡng 32×32),
IoU 0,50:0,95, maxDets=300. Không dùng AP của tập ảnh lọc nhỏ thay AP nhỏ.
AP COCO và AP Ultralytics được lưu riêng do cách tích phân/ghép hộp có thể khác.
Tham khảo: https://docs.ultralytics.com/guides/yolo-performance-metrics/
và https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py.

Repository không chứa dataset, môi trường `.venv`, checkpoint hoặc ảnh camera riêng.
Các file này vẫn được giữ trên máy huấn luyện. Xem trạng thái dữ liệu, hạn chế
đánh giá và quy trình làm việc trong `docs/reports/PROJECT_HISTORY_MASTER_20261112.md`.
GitHub Actions kiểm tra build và hợp đồng API; huấn luyện GPU là tác vụ riêng.

### Theo dõi thay đổi chỉ số

Lịch sử epoch so với epoch liền trước trong cùng lượt chạy. So sánh các đợt
huấn luyện dùng mốc trước/sau được chọn rõ ràng; số epoch bổ sung không biểu thị
thứ tự thời gian. Xanh lá là cải thiện, đỏ là giảm chất lượng, xám là không đổi
hoặc thiếu mốc so sánh. Màu luôn đi kèm dấu chênh lệch và nhãn mô tả.

P/R/F1/mAP/FPS càng cao càng tốt; loss, độ trễ, tỷ lệ nhầm chéo và chênh lệch
Val–Test càng thấp càng tốt. Chênh lệch các tỷ lệ được ghi bằng điểm phần trăm:
90% lên 91% là +1 điểm %, không phải +1% tương đối. Thay đổi tốt hơn vẫn có thể
chưa đạt mục tiêu. Không suy ra mô hình tốt hơn toàn diện từ một chỉ số.

F1 và tổng loss được tính từ số đã có trong CSV; thiếu thành phần thì giữ trống.
Thời gian mỗi epoch chỉ tính khi đồng hồ tích lũy liên tục; sau resume có thể
thiếu tại mốc đồng hồ đặt lại. Chênh loss Val–Train chỉ là phép trừ, không tự
chứng minh overfitting. P/R từng lớp theo epoch cần được ghi trong lúc validation;
không lấy kết quả cuối hoặc chỉ số tổng hợp điền ngược cho lịch sử chưa đo.

```powershell
.venv\Scripts\python.exe -X utf8 -m unittest backend.test_app scripts.test_analysis -v
node frontend/scripts/check-data.cjs
cd frontend
npm run build
```

Các kiểm thử hợp đồng API/giao diện không thay cho kết quả đánh giá SHWD. Chưa có trọng số đã đăng ký thì camera/video vẫn xem được nhưng API không tạo dự đoán thay thế.

