# PROJECT HISTORY MASTER — 2026-11-12

> Bản tổng hợp duy nhất để tra cứu lịch sử dự án. Các tệp báo cáo trung gian đã được chuyển vào kho lưu trữ có manifest SHA-256; dữ liệu dataset, trọng số, `runs` và DOCX gốc không bị xóa.

## 1. Trạng thái và phạm vi

- Ngày tổng hợp: **12/11/2026**.
- Trạng thái model active: **giữ nguyên**; không kích hoạt checkpoint thử nghiệm mới trong lượt dọn này.
- Phân biệt bằng chứng: `VERIFIED` = có tệp kết quả/đối soát; `DEVELOPMENT` = kiểm tra phát triển; `UNVERIFIED` = chưa đủ giao thức độc lập; `NOT_ACCEPTED` = chưa đủ điều kiện nghiệm thu.
- Lịch sử epoch đầy đủ: `Archive/2026-11-12/Reports_History_Consolidated/training_history_all_runs.csv`.

## 2. Dòng dữ liệu

| Mốc | Số ảnh | Ý nghĩa | Trạng thái |
|---|---:|---|---|
| Dataset ban đầu | 7.542 | Bộ dữ liệu gốc được ghi nhận trong hồ sơ dự án | Lịch sử |
| Bản cân chỉnh 70/15/15 | 9.000 | Mốc trung gian theo yêu cầu phân chia | Lịch sử |
| `datasets/Official/SHWD_10K` | 10.000 | 7.000 train / 1.500 val / 1.500 test | VERIFIED kỹ thuật |
| Pilot small/distant | 197 ảnh staging | Lô ảnh nhỏ/xa từng được staging để rà soát; không đưa vào bộ chính thức | DEVELOPMENT, đã loại khỏi bộ cuối |

### Dataset 10.000 ảnh hiện hành

| Tập | Ảnh | Nhãn | Hat boxes | Person boxes |
|---|---:|---:|---:|---:|
| train | 7000 | 7000 | 11850 | 78184 |
| val | 1500 | 1500 | 3105 | 19686 |
| test | 1500 | 1500 | 2807 | 16014 |
| Tổng | 10000 | — | 17762 | 113884 |

- Audit: `status=PASS`; kiểm tra 20000 ảnh + nhãn bằng SHA-256; không thiếu nhãn, không nhãn mồ côi theo audit.
- Giới hạn: audit kiểm tra tính toàn vẹn và hình học nhãn, không phải duyệt trực quan độc lập từng đối tượng.

### Nguồn bổ sung đã đối chiếu

- **SHEL5K (khoảng 5.000 ảnh):** Otgonbold et al., *SHEL5K: An Extended Dataset and Benchmarking for Safety Helmet Detection*, Sensors 22(6), 2315 (2022); trang dữ liệu Mendeley [10.17632/9rcv8mm682.4](https://data.mendeley.com/datasets/9rcv8mm682), giấy phép CC BY 4.0. Bản ghi cục bộ: `datasets/supplement_sources/shel5k_official/`.
- **Hard Hats Dataset (nguồn khoảng 19K):** Roboflow Hard Hats Dataset v2, gồm 13.782 train + 3.962 valid + 2.001 test = **19.745 ảnh**; trang nguồn [Roboflow Hard Hats Dataset](https://universe.roboflow.com/roboflow-universe-projects/hard-hats-fhbh5/dataset/2), mirror [Hugging Face hard-hat-detection](https://huggingface.co/datasets/keremberke/hard-hat-detection), giấy phép CC BY 4.0. Bản ghi cục bộ: `datasets/supplement_sources/roboflow_hard_hats_v2/`.
- **Nguồn SH17 dùng cho một số mẫu công trường đã rà:** [SH17dataset](https://github.com/ahmadmughees/SH17dataset) và bản mirror [Hugging Face SH-17-Dataset](https://huggingface.co/datasets/fathansanum/SH-17-Dataset); các mẫu được chọn có provenance riêng trong `datasets/supplement_sources/curation_construction_v1/`.
- Các nguồn 5K/19K ở trên là nguồn đã kiểm tra để bổ sung/đối chiếu; không được cộng cơ học vào tổng số ảnh cuối. **Bộ chính thức hiện hành chỉ là 10.000 ảnh** ở `datasets/Official/SHWD_10K` theo tỷ lệ 7.000/1.500/1.500.
- **Lô 197 ảnh small/distant không được đưa vào bộ cuối:** chỉ là lô staging/development, không thuộc Train/Val/Test chính thức và không dùng để công bố kết quả chất lượng.
- Việc có nguồn và nhãn không tự động chứng minh mô hình tốt hơn; mọi thay đổi phải được train/evaluate đối chứng trước khi xem xét kích hoạt.

## 3. So sánh model trên giao thức đã lưu

| Model / báo cáo | Tập | Hat P | Hat R | Person P | Person R | mAP50 | mAP50-95 | Trạng thái |
|---|---|---:|---:|---:|---:|---:|---:|---|
| YOLOv8n v14 official | test | 90.18% | 87.53% | 93.71% | 89.47% | 93.74% | 59.56% | NOT_ACCEPTED; old/new HTTP/web and baseline comparison remain required |
| YOLO11n v14 official | test | 91.18% | 87.68% | 92.27% | 89.83% | 93.64% | 59.74% | NOT_ACCEPTED; old/new HTTP/web and baseline comparison remain required |

- Không dùng aggregate mAP để thay cho P/R từng lớp.
- Các bản ghi v14 đều nêu rõ chưa nghiệm thu nếu thiếu kiểm thử HTTP/web và ảnh khó độc lập.
- Nhóm đầu rất nhỏ/xa là điểm yếu chính; không được ghi là đã giải quyết nếu chưa có evidence mới.

## 4. Kiểm thử thực tế và serving

| Bằng chứng gần nhất | Kết quả | Phạm vi | Kết luận |
|---|---|---|---|
| `Archive/2026-11-12/Reports_History_Consolidated/serving-small-head-fix-20261112.md` | 67 + 3 test backend; metrics/comparison build pass | HTTP local, ảnh khó mới | VERIFIED cho thay đổi serving; không phải benchmark P/R toàn cục |
| `Archive/2026-11-12/Reports_History_Consolidated/new-image-postprocess-regression-20261112.md` | YOLOv8 16 hat/0 person; YOLO11 15 hat/0 person | 1 ảnh không nhãn | DEVELOPMENT regression evidence; không suy ra P/R |
| `Archive/2026-11-12/Reports_History_Consolidated/adaptive-small-tile-probe-20261110.md` | YOLOv8 raw 7/14; runtime 3/14; YOLO11 runtime 2/14 | distant-workers, vùng đã rà | Chưa đủ để promote; có hồi quy |
| `Archive/2026-11-12/Reports_History_Consolidated/10k-checkpoint-selection-20261101.md` | v8 P 93.11%, R 89.33%; v11 P 93.89%, R 87.72% | 10k val operating point | Chưa active vì distant-worker regression |
| YOLO11 pilot smoke | 1/1 epoch CPU | pipeline check | Không phải quality result |

- Các ảnh lỗi cũ và ảnh crowded/distant mới phải được giữ ngoài Train/Val/Test khi dùng làm regression.
- Confidence vẫn do người dùng điều khiển; toàn khung ảnh/camera phải được quét.

## 5. Lịch sử huấn luyện

Tìm thấy **47** thư mục có `results.csv`. Bảng dưới đây là tóm tắt tự động; toàn bộ hàng epoch được gom trong `training_history_all_runs.csv`.

| Run | Model | Epoch đã ghi | Best P | Best R | Best mAP50 | Best mAP50-95 | State |
|---|---|---:|---:|---:|---:|---:|---|
| `yolo11s_capacity_frozen_20261110` | yolo11 | 12/12 | 92.40% (e12) | 87.30% (e11) | 93.31% (e12) | 56.38% (e12) | unknown |
| `yolo11n_scale_matched_no_classroom_v3_20261110` | yolo11 | 12/12 | 92.27% (e11) | 90.24% (e8) | 94.65% (e10) | 59.30% (e10) | completed |
| `yolov8n_scale_matched_no_classroom_v3_20261110` | yolo11 | 12/12 | 93.31% (e5) | 89.59% (e4) | 94.53% (e11) | 59.27% (e10) | completed |
| `yolov8n_scale_matched_balanced_20261110` | yolo11 | 1/1 | 92.91% (e1) | 89.03% (e1) | 94.09% (e1) | 58.75% (e1) | interrupted |
| `p2_frozen30_640_w0_20261109` | yolo11 | 30/30 | 91.15% (e25) | 85.41% (e29) | 91.54% (e29) | 55.00% (e26) | unknown |
| `yolo11n_smallhead_pilot30_w0_20261109` | yolo11 | 30/30 | 90.47% (e22) | 88.48% (e25) | 92.45% (e29) | 57.51% (e30) | completed |
| `yolo11n_smallhead_pilot_smoke_20261109` | yolo11 | 1/1 | 60.30% (e1) | 49.99% (e1) | 50.63% (e1) | 26.95% (e1) | completed |
| `yolov8n_smallhead_pilot_smoke_v2_20261109` | yolo11 | 1/1 | 65.49% (e1) | 50.52% (e1) | 53.60% (e1) | 28.50% (e1) | completed |
| `yolo11n_recall_v14_focused_crops_20261107` | yolo11 | 50/50 | 92.25% (e48) | 88.99% (e35) | 93.66% (e48) | 58.35% (e45) | completed |
| `yolov8n_recall_v14_focused_crops_20261106` | yolo11 | 50/50 | 92.30% (e6) | 89.50% (e43) | 93.67% (e50) | 58.08% (e31) | completed |
| `yolov8n_recall_v14_fixed_tiles_20261106-2` | yolo11 | 5/5 | 91.31% (e2) | 84.85% (e1) | 91.22% (e1) | 55.31% (e1) | unknown |
| `yolov8n_recall_v14_crops_20261106_5ep_b2_fp32` | yolo11 | 5/5 | 87.52% (e5) | 76.72% (e5) | 84.57% (e5) | 48.76% (e5) | completed |
| `yolov8n_recall_v14_crops_20261106_pilot640_w0_fp32_b1` | yolo11 | 2/2 | 79.36% (e2) | 62.66% (e2) | 71.95% (e2) | 38.91% (e2) | failed |
| `p2_probe_20261106_maxdet400` | yolo11 | 3/3 | 83.72% (e3) | 73.63% (e3) | 80.61% (e3) | 43.68% (e3) | unknown |
| `yolo11n_v13_mined_balance_5ep_20261105` | yolo11 | 5/5 | 92.37% (e1) | 89.78% (e5) | 94.44% (e5) | 58.99% (e5) | completed |
| `yolov8n_v13_mined_balance_5ep_20261105` | yolo11 | 5/5 | 92.83% (e2) | 89.39% (e3) | 94.32% (e3) | 59.03% (e3) | completed |
| `yolo11n_reviewed_hard_5ep_20261105` | yolo11 | 5/5 | 92.03% (e1) | 89.61% (e5) | 94.40% (e5) | 59.02% (e5) | completed |
| `yolov8n_reviewed_hard_5ep_20261105` | yolo11 | 5/5 | 93.12% (e5) | 89.31% (e1) | 94.25% (e3) | 59.02% (e5) | completed |
| `yolov8n_corrected_balanced_15ep_20261105` | yolo11 | 6/6 | 92.82% (e1) | 89.05% (e5) | 93.98% (e5) | 58.56% (e6) | training |
| `yolo11n_context_crop_pilot_20261104` | yolo11 | 12/12 | 92.22% (e8) | 90.15% (e7) | 94.62% (e8) | 59.27% (e6) | completed |
| `yolov8n_context_crop_pilot_20261104` | yolo11 | 12/12 | 92.79% (e2) | 89.91% (e6) | 94.44% (e9) | 59.25% (e11) | completed |
| `yolo11n_balanced_pilot_11_20261104` | yolo11 | 3/3 | 92.25% (e3) | 89.80% (e2) | 94.54% (e2) | 59.02% (e3) | completed |
| `yolov8n_balanced_pilot_v8_20261104` | yolo11 | 3/3 | 92.63% (e3) | 89.42% (e2) | 94.29% (e2) | 58.88% (e2) | completed |
| `yolo11n_10k_small_20261031` | yolo11 | 60/60 | 92.84% (e49) | 89.87% (e59) | 94.51% (e55) | 59.29% (e58) | completed |
| `yolov8n_10k_small_20261031` | yolov8 | 60/60 | 92.80% (e53) | 89.65% (e44) | 94.49% (e50) | 59.04% (e60) | completed |
| `yolov8n_construction_v4_focus_20261104` | yolo11 | 18/18 | 95.43% (e8) | 92.03% (e4) | 96.59% (e18) | 62.79% (e8) | completed |
| `yolo11n_construction_v4_focus_20261104` | yolo11 | 18/18 | 94.86% (e13) | 91.72% (e10) | 96.33% (e15) | 62.68% (e8) | completed |
| `yolov8n_construction_small_trial_20261103` | yolo11 | 30/30 | 91.94% (e29) | 88.66% (e30) | 93.68% (e30) | 58.16% (e30) | completed |
| `yolov8n_shwd_v10_shel5k_20261031` | yolov8 | 30/30 | 91.91% (e23) | 85.31% (e29) | 91.74% (e30) | 55.63% (e29) | completed |
| `yolov8n_shwd_v9_fix_20261031` | yolov8 | 30/30 | 91.74% (e30) | 85.70% (e30) | 91.90% (e30) | 56.12% (e30) | completed |
| `yolo11` | yolo11 | 12/12 | 90.27% (e12) | 83.20% (e12) | 90.08% (e12) | 47.99% (e12) | completed |
| `yolov8` | yolov8 | 12/12 | 89.97% (e12) | 82.41% (e11) | 89.07% (e11) | 46.84% (e11) | completed |
| `yolov8n_optimization_v5_20261022` | yolov8 | 8/8 | 94.09% (e6) | 90.01% (e8) | 95.19% (e8) | 60.37% (e8) | unknown |
| `yolo11n_optimization_v5_20261022` | yolo11 | 8/8 | 94.02% (e7) | 90.60% (e8) | 95.33% (e8) | 60.30% (e8) | unknown |
| `yolo11n_optimization_v5_smoke_20261022` | yolo11 | 1/1 | 82.54% (e1) | 88.99% (e1) | 91.72% (e1) | 65.32% (e1) | unknown |
| `yolo11n_expansion_v4_20261021_retry1` | yolo11 | 30/30 | 93.38% (e13) | 89.07% (e25) | 93.81% (e29) | 59.00% (e20) | completed |
| `yolov8n_expansion_v4_20261021_retry1` | yolov8 | 19/19 | 93.74% (e3) | 88.41% (e19) | 93.63% (e15) | 58.73% (e9) | completed |
| `yolov8n_expansion_v4_20261021` | yolov8 | 1/1 | 93.45% (e1) | 86.83% (e1) | 93.00% (e1) | 57.33% (e1) | unknown |
| `quality_yolo11_100_20261021` | yolo11 | 100/100 | 93.89% (e81) | 88.85% (e95) | 94.23% (e90) | 60.86% (e90) | unknown |
| `yolo11n_shwd_full_20261019` | yolo11 | 100/100 | 93.89% (e81) | 88.85% (e95) | 94.23% (e90) | 60.86% (e90) | training |
| `hard_hard_examples_20261021_yolo11` | yolo11 | 20/20 | 93.96% (e7) | 88.00% (e17) | 93.78% (e17) | 59.81% (e18) | unknown |
| `hard_hard_examples_20261021_yolov8` | yolov8 | 20/20 | 93.33% (e8) | 88.21% (e12) | 93.72% (e12) | 59.11% (e15) | unknown |
| `hard_hard-strong-augmentation-smoke-20261021_yolo11` | yolo11 | 1/1 | 93.74% (e1) | 92.69% (e1) | 98.62% (e1) | 65.18% (e1) | unknown |
| `yolo11n_occlusion_20261021_cpu` | yolo11 | 12/12 | 94.17% (e4) | 87.88% (e1) | 93.78% (e7) | 60.45% (e11) | unknown |
| `yolov8n_occlusion_20261021_cpu` | yolov8 | 12/12 | 94.25% (e4) | 88.15% (e10) | 93.80% (e5) | 60.46% (e12) | unknown |
| `yolov8n_occlusion_20261020` | yolov8 | 1/1 | 93.27% (e1) | 87.14% (e1) | 93.19% (e1) | 59.59% (e1) | unknown |
| `yolov8n_shwd_full_20261019` | yolov8 | 100/100 | 93.86% (e85) | 88.37% (e92) | 93.87% (e89) | 60.43% (e89) | completed |

> Lưu ý: các giá trị `results.csv` là log trainer theo từng run; chỉ các báo cáo official/frozen có giao thức nghiệm thu mới được dùng làm kết quả chính thức.

## 6. Quyết định và việc còn mở

### Đã giữ

- Dataset Official 10K, frozen Val/Test, `runs`, `weights`, `backend/models/active.json`, các DOCX ở gốc dự án.
- Toàn bộ báo cáo cũ và tệp trung gian đã chuyển vào `Archive/2026-11-12/Reports_History_Consolidated` với manifest SHA-256.

### Chưa được tuyên bố

- Chưa có bằng chứng đủ để gọi model đạt ≥93% Precision **và** Recall cho từng lớp trên test độc lập + HTTP thực tế.
- Lô staging 197 ảnh chưa được active và đã loại khỏi bộ chính thức; smoke 1 epoch không phải kết quả chất lượng.
- Chưa có cơ sở tuyên bố nhận diện không lỗi trong mọi ảnh công trường.

### Bước tiếp theo có điều kiện

1. Train pilot hoặc bộ dữ liệu đã khóa với cùng giao thức YOLOv8n/YOLO11n.
2. Chạy frozen Val + frozen Test, báo riêng `hat`, `person`, tiny/small/large, false hardhat và background FP.
3. Chạy lại toàn bộ known-failure HTTP và một cohort crowded/distant mới chưa dùng để chọn model.
4. Chỉ khi ứng viên vượt baseline mà không tái phát lỗi mới xem xét cập nhật registry active.

## 7. Bản đồ lưu trữ

| Thành phần | Vị trí |
|---|---|
| Báo cáo master đang dùng | `docs/reports/PROJECT_HISTORY_MASTER_20261112.md` |
| Manifest tệp đã chuyển | `Archive/2026-11-12/Reports_History_Consolidated/archive_manifest.json` |
| Lịch sử epoch hợp nhất | `Archive/2026-11-12/Reports_History_Consolidated/training_history_all_runs.csv` |
| Dataset và audit | `datasets/Official/SHWD_10K`, `Archive/2026-11-12/Reports_History_Consolidated/official-dataset-audit.json` |
| Raw training runs | `runs/**/results.csv`, `runs/**/status.json` |
| DOCX gốc | thư mục gốc dự án; không thay đổi trong lượt này |



