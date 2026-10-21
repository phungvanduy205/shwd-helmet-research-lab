# Đánh giá mục tiêu mô hình

2026-10-21T13:36:18.513757+00:00

Mục tiêu nghiệm thu do nhóm đề xuất, không phải tiêu chuẩn pháp lý hoặc chuẩn chung cho mọi công trường.

- Test SHWD lịch sử đã được đánh giá ở các lượt trước; không phải tập kiểm thử công trường mới chưa từng quan sát.
- Mũ lưỡi trai, mũ len và mũ xe máy thuộc nhóm không có mũ bảo hộ công trường; đầu bị che hoàn toàn không được tự coi là an toàn.
- P/R của evaluator và P/R tại confidence camera là hai phép đo khác nhau. F1 từ macro-P/R không phải trung bình F1 từng lớp.
- FPS suy luận ảnh tĩnh không bao gồm camera, JPEG, HTTP, verifier và hiển thị. FPS camera chưa đo không được thay bằng nghịch đảo thời gian suy luận.
- Không dùng kết quả test để chọn checkpoint hoặc confidence. Mục tiêu chưa đạt vẫn phải ghi chưa đạt.

## quality_yolo11_100_20261021-val

Checkpoint SHA256: `afa88858c65bbcf8423d8c3314e9c9c8adb37157fdbbeb44403bf7b709ecc242`

Baseline SHWD lịch sử; checkpoint đã hoàn thành

| Chỉ số | Thực đo | Mục tiêu | Trạng thái |
|---|---:|---|---|
| Precision tổng hợp | 93.35% | >= 90% | Đạt |
| Recall tổng hợp | 88.26% | >= 90% | Chưa đạt |
| mAP@50 | 94.03% | >= 90% | Đạt |
| mAP@50–95 | 60.77% | >= 60% | Đạt |
| F1 từ P/R tổng hợp | 90.74% | >= 90% | Đạt |
| Precision Mũ bảo hộ · evaluator | 93.33% | >= 90% | Đạt |
| Recall Mũ bảo hộ · evaluator | 88.38% | >= 90% | Chưa đạt |
| F1 Mũ bảo hộ · evaluator | 90.79% | >= 90% | Đạt |
| Precision Không mũ · evaluator | 93.37% | >= 90% | Đạt |
| Recall Không mũ · evaluator | 88.14% | >= 95% | Chưa đạt |
| F1 Không mũ · evaluator | 90.68% | >= 90% | Đạt |
| Nhầm chéo Mũ ↔ Không mũ | 0.17% | < 5% | Đạt |
| AP vật thể nhỏ · COCO | 43.28% | >= 50% | Chưa đạt |
| Độ trễ suy luận | 15.40 ms | < 30 | Đạt |
| FPS tính toán | 64.93 fps | >= 15 | Đạt |
| FPS camera thực tế | Chưa đo | >= 15 | Chưa đo |
| Chênh lệch Val–Test | Chưa đo | ≤ 3 điểm % | Chưa đo |
| Recall Không mũ · confidence cố định | 91.18% | ≥ 95% | Chưa đạt |
| Precision Không mũ · confidence cố định | 89.10% | ≥ 90% | Chưa đạt |
| Recall Mũ bảo hộ · confidence cố định | 89.94% | ≥ 90% | Chưa đạt |
| Precision Mũ bảo hộ · confidence cố định | 89.94% | ≥ 90% | Chưa đạt |

- Precision tổng hợp: Precision tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall tổng hợp: Recall tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50: mAP tại ngưỡng IoU 0.50. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50–95: mAP trung bình trên các ngưỡng IoU từ 0.50 đến 0.95. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 từ P/R tổng hợp: F1 được tính trực tiếp từ Macro-Precision và Macro-Recall. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Mũ bảo hộ · evaluator: Precision lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Mũ bảo hộ · evaluator: Recall lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Mũ bảo hộ · evaluator: F1-score lớp Mũ bảo hộ (trung bình điều hòa P và R). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Không mũ · evaluator: Precision lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Không mũ · evaluator: Recall lớp Không mũ bảo hộ (yêu cầu phát hiện nguy cơ cao). Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Không mũ · evaluator: F1-score lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Nhầm chéo Mũ ↔ Không mũ: Tử số nhầm lẫn chéo (33), mẫu số tổng số đầu người (19249, gồm cả bỏ sót vào nền). Tỷ lệ: 0.0017. Ngưỡng tin cậy (confidence): 0.30, matching IoU: 0.50. Giải thích: Chỉ số này loại trừ FP nền và không chứng nhận mức độ an toàn tin cậy tuyệt đối. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- AP vật thể nhỏ · COCO: AP_S đạt chuẩn COCO (COCOeval bbox AP@[.50:.95], maxDets=300, original image area <=32^2), số mẫu nhỏ (support): 13273. Giá trị AP: 0.4328. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Độ trễ suy luận: Tổng độ trễ: 15.40 ms (preprocess: 0.79 ms, inference: 12.89 ms, postprocess: 1.72 ms). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- FPS tính toán: Tốc độ xử lý tính toán (nghịch đảo độ trễ phần cứng: 1000/15.40 ms): 64.9 fps. Khác biệt rõ ràng với camera FPS. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- FPS camera thực tế: Không đo được hoặc thiếu dữ liệu FPS từ camera thực tế.
- Chênh lệch Val–Test: Cần đủ bốn chỉ số Val/Test cùng SHA256 checkpoint; tập train/val không có kết luận test cuối.
- Recall Không mũ · confidence cố định: Confidence: 0.3; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Không mũ · confidence cố định: Confidence: 0.3; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Recall Mũ bảo hộ · confidence cố định: Confidence: 0.3; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Mũ bảo hộ · confidence cố định: Confidence: 0.3; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.

## quality_yolo11_100_20261021-test

Checkpoint SHA256: `afa88858c65bbcf8423d8c3314e9c9c8adb37157fdbbeb44403bf7b709ecc242`

Baseline SHWD lịch sử; checkpoint đã hoàn thành

| Chỉ số | Thực đo | Mục tiêu | Trạng thái |
|---|---:|---|---|
| Precision tổng hợp | 92.41% | >= 90% | Đạt |
| Recall tổng hợp | 87.62% | >= 90% | Chưa đạt |
| mAP@50 | 92.75% | >= 90% | Đạt |
| mAP@50–95 | 59.88% | >= 60% | Chưa đạt |
| F1 từ P/R tổng hợp | 89.95% | >= 90% | Chưa đạt |
| Precision Mũ bảo hộ · evaluator | 92.43% | >= 90% | Đạt |
| Recall Mũ bảo hộ · evaluator | 86.57% | >= 90% | Chưa đạt |
| F1 Mũ bảo hộ · evaluator | 89.40% | >= 90% | Chưa đạt |
| Precision Không mũ · evaluator | 92.39% | >= 90% | Đạt |
| Recall Không mũ · evaluator | 88.67% | >= 95% | Chưa đạt |
| F1 Không mũ · evaluator | 90.49% | >= 90% | Đạt |
| Nhầm chéo Mũ ↔ Không mũ | 0.19% | < 5% | Đạt |
| AP vật thể nhỏ · COCO | 43.13% | >= 50% | Chưa đạt |
| Độ trễ suy luận | 19.27 ms | < 30 | Đạt |
| FPS tính toán | 51.88 fps | >= 15 | Đạt |
| FPS camera thực tế | Chưa đo | >= 15 | Chưa đo |
| Chênh lệch Val–Test | 1.28 điểm % | ≤ 3 điểm % | Đạt |
| Recall Không mũ · confidence cố định | 91.23% | ≥ 95% | Chưa đạt |
| Precision Không mũ · confidence cố định | 88.34% | ≥ 90% | Chưa đạt |
| Recall Mũ bảo hộ · confidence cố định | 87.79% | ≥ 90% | Chưa đạt |
| Precision Mũ bảo hộ · confidence cố định | 88.55% | ≥ 90% | Chưa đạt |

- Precision tổng hợp: Precision tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall tổng hợp: Recall tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50: mAP tại ngưỡng IoU 0.50. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50–95: mAP trung bình trên các ngưỡng IoU từ 0.50 đến 0.95. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 từ P/R tổng hợp: F1 được tính trực tiếp từ Macro-Precision và Macro-Recall. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Mũ bảo hộ · evaluator: Precision lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Mũ bảo hộ · evaluator: Recall lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Mũ bảo hộ · evaluator: F1-score lớp Mũ bảo hộ (trung bình điều hòa P và R). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Không mũ · evaluator: Precision lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Không mũ · evaluator: Recall lớp Không mũ bảo hộ (yêu cầu phát hiện nguy cơ cao). Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Không mũ · evaluator: F1-score lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Nhầm chéo Mũ ↔ Không mũ: Tử số nhầm lẫn chéo (47), mẫu số tổng số đầu người (24414, gồm cả bỏ sót vào nền). Tỷ lệ: 0.0019. Ngưỡng tin cậy (confidence): 0.30, matching IoU: 0.50. Giải thích: Chỉ số này loại trừ FP nền và không chứng nhận mức độ an toàn tin cậy tuyệt đối. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- AP vật thể nhỏ · COCO: AP_S đạt chuẩn COCO (COCOeval bbox AP@[.50:.95], maxDets=300, original image area <=32^2), số mẫu nhỏ (support): 16636. Giá trị AP: 0.4313. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Độ trễ suy luận: Tổng độ trễ: 19.27 ms (preprocess: 0.88 ms, inference: 16.38 ms, postprocess: 2.02 ms). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- FPS tính toán: Tốc độ xử lý tính toán (nghịch đảo độ trễ phần cứng: 1000/19.27 ms): 51.9 fps. Khác biệt rõ ràng với camera FPS. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- FPS camera thực tế: Không đo được hoặc thiếu dữ liệu FPS từ camera thực tế.
- Chênh lệch Val–Test: Độ lệch lớn nhất giữa Val và Test: 1.28 điểm % (Precision: 0.94, Recall: 0.64, mAP50: 1.28, mAP50-95: 0.89). Checkpoint SHA256 khớp tuyệt đối (afa88858...). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Không mũ · confidence cố định: Confidence: 0.3; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Không mũ · confidence cố định: Confidence: 0.3; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Recall Mũ bảo hộ · confidence cố định: Confidence: 0.3; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Mũ bảo hộ · confidence cố định: Confidence: 0.3; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.

## yolov8n_shwd_full_20261019-train

Checkpoint SHA256: `40f4d2f645f71919872e6519808363ee3b3b65f026e003f1f016de61c88e00b5`

Baseline SHWD lịch sử; checkpoint đã hoàn thành

| Chỉ số | Thực đo | Mục tiêu | Trạng thái |
|---|---:|---|---|
| Precision tổng hợp | 94.97% | >= 90% | Đạt |
| Recall tổng hợp | 90.66% | >= 90% | Đạt |
| mAP@50 | 95.33% | >= 90% | Đạt |
| mAP@50–95 | 64.47% | >= 60% | Đạt |
| F1 từ P/R tổng hợp | 92.76% | >= 90% | Đạt |
| Precision Mũ bảo hộ · evaluator | 96.33% | >= 90% | Đạt |
| Recall Mũ bảo hộ · evaluator | 90.91% | >= 90% | Đạt |
| F1 Mũ bảo hộ · evaluator | 93.54% | >= 90% | Đạt |
| Precision Không mũ · evaluator | 93.61% | >= 90% | Đạt |
| Recall Không mũ · evaluator | 90.41% | >= 95% | Chưa đạt |
| F1 Không mũ · evaluator | 91.98% | >= 90% | Đạt |
| Nhầm chéo Mũ ↔ Không mũ | 1.49% | < 5% | Đạt |
| AP vật thể nhỏ · COCO | Chưa đo | >= 50% | Chưa đo |
| Độ trễ suy luận | 7.77 ms | < 30 | Đạt |
| FPS tính toán | 128.76 fps | >= 15 | Đạt |
| FPS camera thực tế | Chưa đo | >= 15 | Chưa đo |
| Chênh lệch Val–Test | Chưa đo | ≤ 3 điểm % | Chưa đo |
| Recall Không mũ · confidence cố định | Chưa đo | ≥ 95% | Chưa đo |
| Precision Không mũ · confidence cố định | Chưa đo | ≥ 90% | Chưa đo |
| Recall Mũ bảo hộ · confidence cố định | Chưa đo | ≥ 90% | Chưa đo |
| Precision Mũ bảo hộ · confidence cố định | Chưa đo | ≥ 90% | Chưa đo |

- Precision tổng hợp: Precision tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall tổng hợp: Recall tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50: mAP tại ngưỡng IoU 0.50. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50–95: mAP trung bình trên các ngưỡng IoU từ 0.50 đến 0.95. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 từ P/R tổng hợp: F1 được tính trực tiếp từ Macro-Precision và Macro-Recall. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Mũ bảo hộ · evaluator: Precision lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Mũ bảo hộ · evaluator: Recall lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Mũ bảo hộ · evaluator: F1-score lớp Mũ bảo hộ (trung bình điều hòa P và R). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Không mũ · evaluator: Precision lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Không mũ · evaluator: Recall lớp Không mũ bảo hộ (yêu cầu phát hiện nguy cơ cao). Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Không mũ · evaluator: F1-score lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Nhầm chéo Mũ ↔ Không mũ: Tử số nhầm lẫn chéo (1138), mẫu số tổng số đầu người (76619, gồm cả bỏ sót vào nền). Tỷ lệ: 0.0149. Ngưỡng tin cậy (confidence): 0.00, matching IoU: 0.45. Giải thích: Chỉ số này loại trừ FP nền và không chứng nhận mức độ an toàn tin cậy tuyệt đối. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- AP vật thể nhỏ · COCO: Không có dữ liệu đánh giá vật thể nhỏ (smallObjects).
- Độ trễ suy luận: Tổng độ trễ: 7.77 ms (preprocess: 0.50 ms, inference: 6.10 ms, postprocess: 1.16 ms). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- FPS tính toán: Tốc độ xử lý tính toán (nghịch đảo độ trễ phần cứng: 1000/7.77 ms): 128.8 fps. Khác biệt rõ ràng với camera FPS. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- FPS camera thực tế: Không đo được hoặc thiếu dữ liệu FPS từ camera thực tế.
- Chênh lệch Val–Test: Cần đủ bốn chỉ số Val/Test cùng SHA256 checkpoint; tập train/val không có kết luận test cuối.
- Recall Không mũ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Không mũ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Recall Mũ bảo hộ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Mũ bảo hộ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.

## yolov8n_shwd_full_20261019-val

Checkpoint SHA256: `40f4d2f645f71919872e6519808363ee3b3b65f026e003f1f016de61c88e00b5`

Baseline SHWD lịch sử; checkpoint đã hoàn thành

| Chỉ số | Thực đo | Mục tiêu | Trạng thái |
|---|---:|---|---|
| Precision tổng hợp | 93.07% | >= 90% | Đạt |
| Recall tổng hợp | 88.14% | >= 90% | Chưa đạt |
| mAP@50 | 93.86% | >= 90% | Đạt |
| mAP@50–95 | 60.43% | >= 60% | Đạt |
| F1 từ P/R tổng hợp | 90.53% | >= 90% | Đạt |
| Precision Mũ bảo hộ · evaluator | 93.15% | >= 90% | Đạt |
| Recall Mũ bảo hộ · evaluator | 87.44% | >= 90% | Chưa đạt |
| F1 Mũ bảo hộ · evaluator | 90.20% | >= 90% | Đạt |
| Precision Không mũ · evaluator | 92.99% | >= 90% | Đạt |
| Recall Không mũ · evaluator | 88.83% | >= 95% | Chưa đạt |
| F1 Không mũ · evaluator | 90.86% | >= 90% | Đạt |
| Nhầm chéo Mũ ↔ Không mũ | 0.22% | < 5% | Đạt |
| AP vật thể nhỏ · COCO | 43.04% | >= 50% | Chưa đạt |
| Độ trễ suy luận | 13.52 ms | < 30 | Đạt |
| FPS tính toán | 73.94 fps | >= 15 | Đạt |
| FPS camera thực tế | Chưa đo | >= 15 | Chưa đo |
| Chênh lệch Val–Test | Chưa đo | ≤ 3 điểm % | Chưa đo |
| Recall Không mũ · confidence cố định | 92.24% | ≥ 95% | Chưa đạt |
| Precision Không mũ · confidence cố định | 86.92% | ≥ 90% | Chưa đạt |
| Recall Mũ bảo hộ · confidence cố định | 89.94% | ≥ 90% | Chưa đạt |
| Precision Mũ bảo hộ · confidence cố định | 88.15% | ≥ 90% | Chưa đạt |

- Precision tổng hợp: Precision tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall tổng hợp: Recall tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50: mAP tại ngưỡng IoU 0.50. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50–95: mAP trung bình trên các ngưỡng IoU từ 0.50 đến 0.95. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 từ P/R tổng hợp: F1 được tính trực tiếp từ Macro-Precision và Macro-Recall. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Mũ bảo hộ · evaluator: Precision lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Mũ bảo hộ · evaluator: Recall lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Mũ bảo hộ · evaluator: F1-score lớp Mũ bảo hộ (trung bình điều hòa P và R). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Không mũ · evaluator: Precision lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Không mũ · evaluator: Recall lớp Không mũ bảo hộ (yêu cầu phát hiện nguy cơ cao). Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Không mũ · evaluator: F1-score lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Nhầm chéo Mũ ↔ Không mũ: Tử số nhầm lẫn chéo (42), mẫu số tổng số đầu người (19249, gồm cả bỏ sót vào nền). Tỷ lệ: 0.0022. Ngưỡng tin cậy (confidence): 0.25, matching IoU: 0.50. Giải thích: Chỉ số này loại trừ FP nền và không chứng nhận mức độ an toàn tin cậy tuyệt đối. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- AP vật thể nhỏ · COCO: AP_S đạt chuẩn COCO (COCOeval bbox AP@[.50:.95], maxDets=300, original image area <=32^2), số mẫu nhỏ (support): 13273. Giá trị AP: 0.4304. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Độ trễ suy luận: Tổng độ trễ: 13.52 ms (preprocess: 0.74 ms, inference: 10.95 ms, postprocess: 1.84 ms). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- FPS tính toán: Tốc độ xử lý tính toán (nghịch đảo độ trễ phần cứng: 1000/13.52 ms): 73.9 fps. Khác biệt rõ ràng với camera FPS. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- FPS camera thực tế: Không đo được hoặc thiếu dữ liệu FPS từ camera thực tế.
- Chênh lệch Val–Test: Cần đủ bốn chỉ số Val/Test cùng SHA256 checkpoint; tập train/val không có kết luận test cuối.
- Recall Không mũ · confidence cố định: Confidence: 0.25; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Không mũ · confidence cố định: Confidence: 0.25; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Recall Mũ bảo hộ · confidence cố định: Confidence: 0.25; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Mũ bảo hộ · confidence cố định: Confidence: 0.25; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.

## yolov8n_shwd_full_20261019-test

Checkpoint SHA256: `40f4d2f645f71919872e6519808363ee3b3b65f026e003f1f016de61c88e00b5`

Baseline SHWD lịch sử; checkpoint đã hoàn thành

| Chỉ số | Thực đo | Mục tiêu | Trạng thái |
|---|---:|---|---|
| Precision tổng hợp | 91.72% | >= 90% | Đạt |
| Recall tổng hợp | 87.01% | >= 90% | Chưa đạt |
| mAP@50 | 92.54% | >= 90% | Đạt |
| mAP@50–95 | 59.98% | >= 60% | Chưa đạt |
| F1 từ P/R tổng hợp | 89.30% | >= 90% | Chưa đạt |
| Precision Mũ bảo hộ · evaluator | 90.88% | >= 90% | Đạt |
| Recall Mũ bảo hộ · evaluator | 85.61% | >= 90% | Chưa đạt |
| F1 Mũ bảo hộ · evaluator | 88.17% | >= 90% | Chưa đạt |
| Precision Không mũ · evaluator | 92.56% | >= 90% | Đạt |
| Recall Không mũ · evaluator | 88.41% | >= 95% | Chưa đạt |
| F1 Không mũ · evaluator | 90.43% | >= 90% | Đạt |
| Nhầm chéo Mũ ↔ Không mũ | 0.23% | < 5% | Đạt |
| AP vật thể nhỏ · COCO | 43.42% | >= 50% | Chưa đạt |
| Độ trễ suy luận | 7.46 ms | < 30 | Đạt |
| FPS tính toán | 134.12 fps | >= 15 | Đạt |
| FPS camera thực tế | Chưa đo | >= 15 | Chưa đo |
| Chênh lệch Val–Test | 1.35 điểm % | ≤ 3 điểm % | Đạt |
| Recall Không mũ · confidence cố định | 92.11% | ≥ 95% | Chưa đạt |
| Precision Không mũ · confidence cố định | 86.25% | ≥ 90% | Chưa đạt |
| Recall Mũ bảo hộ · confidence cố định | 87.90% | ≥ 90% | Chưa đạt |
| Precision Mũ bảo hộ · confidence cố định | 85.75% | ≥ 90% | Chưa đạt |

- Precision tổng hợp: Precision tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall tổng hợp: Recall tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50: mAP tại ngưỡng IoU 0.50. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50–95: mAP trung bình trên các ngưỡng IoU từ 0.50 đến 0.95. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 từ P/R tổng hợp: F1 được tính trực tiếp từ Macro-Precision và Macro-Recall. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Mũ bảo hộ · evaluator: Precision lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Mũ bảo hộ · evaluator: Recall lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Mũ bảo hộ · evaluator: F1-score lớp Mũ bảo hộ (trung bình điều hòa P và R). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Không mũ · evaluator: Precision lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Không mũ · evaluator: Recall lớp Không mũ bảo hộ (yêu cầu phát hiện nguy cơ cao). Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Không mũ · evaluator: F1-score lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Nhầm chéo Mũ ↔ Không mũ: Tử số nhầm lẫn chéo (57), mẫu số tổng số đầu người (24414, gồm cả bỏ sót vào nền). Tỷ lệ: 0.0023. Ngưỡng tin cậy (confidence): 0.25, matching IoU: 0.50. Giải thích: Chỉ số này loại trừ FP nền và không chứng nhận mức độ an toàn tin cậy tuyệt đối. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- AP vật thể nhỏ · COCO: AP_S đạt chuẩn COCO (COCOeval bbox AP@[.50:.95], maxDets=300, original image area <=32^2), số mẫu nhỏ (support): 16636. Giá trị AP: 0.4342. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Độ trễ suy luận: Tổng độ trễ: 7.46 ms (preprocess: 0.48 ms, inference: 5.84 ms, postprocess: 1.13 ms). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- FPS tính toán: Tốc độ xử lý tính toán (nghịch đảo độ trễ phần cứng: 1000/7.46 ms): 134.1 fps. Khác biệt rõ ràng với camera FPS. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- FPS camera thực tế: Không đo được hoặc thiếu dữ liệu FPS từ camera thực tế.
- Chênh lệch Val–Test: Độ lệch lớn nhất giữa Val và Test: 1.35 điểm % (Precision: 1.35, Recall: 1.13, mAP50: 1.32, mAP50-95: 0.45). Checkpoint SHA256 khớp tuyệt đối (40f4d2f6...). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Không mũ · confidence cố định: Confidence: 0.25; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Không mũ · confidence cố định: Confidence: 0.25; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Recall Mũ bảo hộ · confidence cố định: Confidence: 0.25; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Mũ bảo hộ · confidence cố định: Confidence: 0.25; ghép cùng lớp IoU ≥ 0,5; nguồn: diagnostic_unmet. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.

## hard_hard_examples_20261021_yolov8-test

Checkpoint SHA256: `f8f1857e37c5fcfdd707c93d57affacc5eeab0f9b0c48842d7dc854659e6ea1c`

Học bổ sung 20 epoch; test SHWD đã dùng trước đây; chưa thay model camera

| Chỉ số | Thực đo | Mục tiêu | Trạng thái |
|---|---:|---|---|
| Precision tổng hợp | 92.86% | >= 90% | Đạt |
| Recall tổng hợp | 86.27% | >= 90% | Chưa đạt |
| mAP@50 | 92.05% | >= 90% | Đạt |
| mAP@50–95 | 58.29% | >= 60% | Chưa đạt |
| F1 từ P/R tổng hợp | 89.44% | >= 90% | Chưa đạt |
| Precision Mũ bảo hộ · evaluator | 92.14% | >= 90% | Đạt |
| Recall Mũ bảo hộ · evaluator | 85.34% | >= 90% | Chưa đạt |
| F1 Mũ bảo hộ · evaluator | 88.61% | >= 90% | Chưa đạt |
| Precision Không mũ · evaluator | 93.57% | >= 90% | Đạt |
| Recall Không mũ · evaluator | 87.19% | >= 95% | Chưa đạt |
| F1 Không mũ · evaluator | 90.27% | >= 90% | Đạt |
| Nhầm chéo Mũ ↔ Không mũ | Chưa đo | < 5% | Chưa đo |
| AP vật thể nhỏ · COCO | Chưa đo | >= 50% | Chưa đo |
| Độ trễ suy luận | Chưa đo | < 30 | Chưa đo |
| FPS tính toán | Chưa đo | >= 15 | Chưa đo |
| FPS camera thực tế | Chưa đo | >= 15 | Chưa đo |
| Chênh lệch Val–Test | 1.60 điểm % | ≤ 3 điểm % | Đạt |
| Recall Không mũ · confidence cố định | Chưa đo | ≥ 95% | Chưa đo |
| Precision Không mũ · confidence cố định | Chưa đo | ≥ 90% | Chưa đo |
| Recall Mũ bảo hộ · confidence cố định | Chưa đo | ≥ 90% | Chưa đo |
| Precision Mũ bảo hộ · confidence cố định | Chưa đo | ≥ 90% | Chưa đo |

- Precision tổng hợp: Precision tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall tổng hợp: Recall tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50: mAP tại ngưỡng IoU 0.50. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50–95: mAP trung bình trên các ngưỡng IoU từ 0.50 đến 0.95. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 từ P/R tổng hợp: F1 được tính trực tiếp từ Macro-Precision và Macro-Recall. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Mũ bảo hộ · evaluator: Precision lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Mũ bảo hộ · evaluator: Recall lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Mũ bảo hộ · evaluator: F1-score lớp Mũ bảo hộ (trung bình điều hòa P và R). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Không mũ · evaluator: Precision lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Không mũ · evaluator: Recall lớp Không mũ bảo hộ (yêu cầu phát hiện nguy cơ cao). Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Không mũ · evaluator: F1-score lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Nhầm chéo Mũ ↔ Không mũ: Không có dữ liệu ma trận nhầm lẫn (confusion matrix).
- AP vật thể nhỏ · COCO: Không có dữ liệu đánh giá vật thể nhỏ (smallObjects).
- Độ trễ suy luận: Không có thông tin độ trễ xử lý (speed).
- FPS tính toán: Không có dữ liệu tính toán throughput.
- FPS camera thực tế: Không đo được hoặc thiếu dữ liệu FPS từ camera thực tế.
- Chênh lệch Val–Test: Độ lệch lớn nhất giữa Val và Test: 1.60 điểm % (Precision: 0.03, Recall: 1.60, mAP50: 1.60, mAP50-95: 0.80). Checkpoint SHA256 khớp tuyệt đối (f8f1857e...). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Không mũ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Không mũ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Recall Mũ bảo hộ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Mũ bảo hộ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.

## hard_hard_examples_20261021_yolo11-test

Checkpoint SHA256: `45ba832281e452e89707d01175c3687367c4e056503578d2ef2a421eea76d6af`

Học bổ sung 20 epoch; test SHWD đã dùng trước đây; chưa thay model camera

| Chỉ số | Thực đo | Mục tiêu | Trạng thái |
|---|---:|---|---|
| Precision tổng hợp | 92.28% | >= 90% | Đạt |
| Recall tổng hợp | 87.16% | >= 90% | Chưa đạt |
| mAP@50 | 92.76% | >= 90% | Đạt |
| mAP@50–95 | 59.04% | >= 60% | Chưa đạt |
| F1 từ P/R tổng hợp | 89.65% | >= 90% | Chưa đạt |
| Precision Mũ bảo hộ · evaluator | 91.74% | >= 90% | Đạt |
| Recall Mũ bảo hộ · evaluator | 85.98% | >= 90% | Chưa đạt |
| F1 Mũ bảo hộ · evaluator | 88.77% | >= 90% | Chưa đạt |
| Precision Không mũ · evaluator | 92.83% | >= 90% | Đạt |
| Recall Không mũ · evaluator | 88.34% | >= 95% | Chưa đạt |
| F1 Không mũ · evaluator | 90.53% | >= 90% | Đạt |
| Nhầm chéo Mũ ↔ Không mũ | Chưa đo | < 5% | Chưa đo |
| AP vật thể nhỏ · COCO | Chưa đo | >= 50% | Chưa đo |
| Độ trễ suy luận | Chưa đo | < 30 | Chưa đo |
| FPS tính toán | Chưa đo | >= 15 | Chưa đo |
| FPS camera thực tế | Chưa đo | >= 15 | Chưa đo |
| Chênh lệch Val–Test | 1.08 điểm % | ≤ 3 điểm % | Đạt |
| Recall Không mũ · confidence cố định | Chưa đo | ≥ 95% | Chưa đo |
| Precision Không mũ · confidence cố định | Chưa đo | ≥ 90% | Chưa đo |
| Recall Mũ bảo hộ · confidence cố định | Chưa đo | ≥ 90% | Chưa đo |
| Precision Mũ bảo hộ · confidence cố định | Chưa đo | ≥ 90% | Chưa đo |

- Precision tổng hợp: Precision tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall tổng hợp: Recall tổng thể trên tập dữ liệu. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50: mAP tại ngưỡng IoU 0.50. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- mAP@50–95: mAP trung bình trên các ngưỡng IoU từ 0.50 đến 0.95. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 từ P/R tổng hợp: F1 được tính trực tiếp từ Macro-Precision và Macro-Recall. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Mũ bảo hộ · evaluator: Precision lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Mũ bảo hộ · evaluator: Recall lớp Mũ bảo hộ. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Mũ bảo hộ · evaluator: F1-score lớp Mũ bảo hộ (trung bình điều hòa P và R). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Precision Không mũ · evaluator: Precision lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Điểm vận hành của bộ đánh giá (evaluator operating point) khác với ngưỡng tin cậy triển khai thực tế trừ khi metadata chỉ định cụ thể. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Không mũ · evaluator: Recall lớp Không mũ bảo hộ (yêu cầu phát hiện nguy cơ cao). Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- F1 Không mũ · evaluator: F1-score lớp Không mũ bảo hộ. Mũ lưỡi trai, mũ len, mũ bảo hiểm xe máy thuộc ontology Không mũ bảo hộ công trường; đầu bị che hoàn toàn là chưa xác định, không được coi là an toàn. Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Nhầm chéo Mũ ↔ Không mũ: Không có dữ liệu ma trận nhầm lẫn (confusion matrix).
- AP vật thể nhỏ · COCO: Không có dữ liệu đánh giá vật thể nhỏ (smallObjects).
- Độ trễ suy luận: Không có thông tin độ trễ xử lý (speed).
- FPS tính toán: Không có dữ liệu tính toán throughput.
- FPS camera thực tế: Không đo được hoặc thiếu dữ liệu FPS từ camera thực tế.
- Chênh lệch Val–Test: Độ lệch lớn nhất giữa Val và Test: 1.08 điểm % (Precision: 1.08, Recall: 0.18, mAP50: 0.94, mAP50-95: 0.78). Checkpoint SHA256 khớp tuyệt đối (45ba8322...). Mục tiêu do người dùng định nghĩa, KHÔNG PHẢI tiêu chuẩn pháp lý công nghiệp.
- Recall Không mũ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Không mũ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Recall Mũ bảo hộ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
- Precision Mũ bảo hộ · confidence cố định: Confidence: None; ghép cùng lớp IoU ≥ 0,5; nguồn: chưa đo. Ngưỡng chẩn đoán chưa đạt không tự áp dụng cho camera.
