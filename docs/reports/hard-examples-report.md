# Báo cáo học lại bằng dữ liệu hiện có

## Dữ liệu và cách huấn luyện

Giữ nguyên các tập: train 5125, validation 1205, test 1514 ảnh.
Hai model dùng cùng danh sách ưu tiên. Ảnh che mạnh được tạo tổng hợp ngay lúc train, chỉ trên đầu có nhãn không mũ và tránh vùng mũ thật.
Đây là lượt học bổ sung 20 epoch mỗi model; không phải hoàn thành lượt YOLO11 cũ từ 70 lên 100 epoch.

## Kết quả test YOLO gốc

Precision/recall dưới đây lấy từ bộ đánh giá Ultralytics; không phải số đo camera tại confidence 0,35.

| Model / thời điểm | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| yolov8 / trước | 0.928429 | 0.868811 | 0.927513 | 0.600070 |
| yolov8 / sau | 0.928559 | 0.862671 | 0.920521 | 0.582885 |
| yolo11 / trước | 0.921778 | 0.869447 | 0.927290 | 0.596076 |
| yolo11 / sau | 0.922843 | 0.871625 | 0.927590 | 0.590379 |

## Báo nhầm và giữ lại mũ thật

Kiểm tra giới hạn ở confidence 0,35 và ghép IoU 0,5 trên 64 ảnh validation. Đây không phải mAP toàn tập.

| Model | Mũ thật YOLO tìm / GT | Còn sau CLIP | Mũ báo sai gốc / sau CLIP trên 16 ảnh hồi quy |
|---|---:|---:|---:|
| yolov8 | 89/108 | 83 | 2 / 0 |
| yolo11 | 91/108 | 83 | 1 / 0 |

yolov8: đã áp dụng 17465 lần che tổng hợp; mức che trung bình đo được 0.7785.
yolo11: đã áp dụng 17465 lần che tổng hợp; mức che trung bình đo được 0.7785.

## Giới hạn và trạng thái nghiệm thu

Chưa tự động thay model phục vụ. Cần xem đồng thời báo nhầm và bỏ sót; không kết luận hết mọi lỗi từ bộ kiểm tra nhỏ.
Ảnh lỗi khung xanh trên tường đã có nhãn vẽ sẵn, chưa có JPEG camera gốc để tái hiện chính xác.
Các ảnh hồi quy và mẫu validation đã được quan sát ở các lượt trước; không được trình bày như một tập độc lập mới.
Hai baseline lịch sử có thời lượng khác nhau (YOLOv8 100, YOLO11 70 epoch). So sánh trước/sau ở đây dùng chính trọng số nguồn của từng model.
Không đo camera vật lý và không dùng FPS ảnh tĩnh thay cho FPS camera.

Bằng chứng đầy đủ: evaluation.json, train-yolov8.json, train-yolo11.json, mining.json, pipeline-audit/result.json.
