# Báo cáo thử nghiệm cải tiến phân biệt mũ và phát hiện vùng đầu

## Mục tiêu và phạm vi

Giảm nhầm mũ thường, mũ vải và vật che đầu thành mũ bảo hộ công trường; giảm bỏ sót vùng đầu. Giao diện chỉ có hai nhãn mũ bảo hộ và không mũ bảo hộ. Chưa xác lập khả năng nhận đúng mọi loại vật che hoặc mọi bối cảnh.

## Phương pháp bổ sung

Giữ YOLOv8 và YOLO11 làm hai mô hình chính. Thử học bộ phân loại logistic có giám sát trên đặc trưng CLIP ViT-B/32 đóng băng. Bộ dò vùng đầu được huấn luyện với single_cls=True từ trọng số tiền huấn luyện chung; đây là cấu hình cải tiến riêng, không thay phép đo YOLO hai lớp. Khung mũ/đầu gốc chưa đồng nhất hoàn toàn nên cần tiếp tục kiểm tra.

## Dữ liệu và tính độc lập

Bộ gốc giữ 9.000 ảnh: 6.300 train, 1.350 validation, 1.350 test. Vùng cắt kế thừa tập của ảnh nguồn; tối đa hai vùng mỗi lớp mỗi ảnh trước khi lấy mẫu cân bằng. Ngưỡng bộ phân loại chọn trên validation. Các số đo vùng cắt không phải mAP phát hiện hay độ chính xác camera. Trọng số YOLO cũ đã nhìn thấy một phần ảnh chuyển tập nên đối chiếu của chúng trên v6 chỉ là chẩn đoán.

## Ảnh lỗi người dùng

Ảnh mũ vải gồm năm vùng đầu được giữ ngoài train/validation/test; chỉ là ca hồi quy phát triển đã được quan sát. Nhãn vùng đầu do AI kiểm tra, chưa được người độc lập duyệt. Không được trình bày kết quả ảnh này như kết quả test độc lập.

## Kết quả chưa đạt ở bước đầu

Bộ phân loại ban đầu đạt kết quả tốt hơn trên các vùng cắt nhưng vẫn nhận nhầm mũ vải màu ở ảnh lỗi. Tăng độ phủ vùng đầu chưa đồng nghĩa phân biệt đúng loại mũ. Thử nghiệm tiếp theo ưu tiên bảy vùng mũ thường từ sáu ảnh train ở công trường và thêm biến thể màu chỉ trong train. Đây không phải ảnh thật mới và không làm thay đổi tổng 9.000 ảnh.

## Thăm dò bộ dò YOLOv8 sau 12 epoch

single640: 0 khung; 0/5 đầu khớp nhãn đúng; 0 mũ bảo hộ báo sai; 0 khung thừa. tiled960: 4 khung; 1/5 đầu khớp nhãn đúng; 1 mũ bảo hộ báo sai; 2 khung thừa. Đây là phép đo phát triển của YOLOv8, không phải nghiệm thu hai mô hình. Giữ nguyên camera vì chưa có bằng chứng cải thiện toàn luồng.

## Cách đọc các lần đo

Giảm tỷ lệ chấp nhận nhầm phải đọc cùng độ thu hồi mũ thật: từ chối nhiều hơn có thể làm bỏ sót mũ thật. Test vùng cắt được đối chiếu qua nhiều biến thể nên không còn là một lần kiểm tra kín hoàn toàn mới. Việc chọn ngưỡng dùng validation, không dùng nhãn ảnh lỗi. Đánh giá toàn ảnh báo riêng tỷ lệ tìm đầu, phân loại, khung thừa và bỏ sót; không suy diễn thành mAP hay FPS camera.

## Kiểm tra toàn ảnh với bộ dò đầu

Tập val, 64 ảnh; đối chiếu cùng ảnh và ngưỡng với mô hình đang phục vụ. Checkpoint: D:\CNTT\Nam 4 Ki 1\Học máy\Project\runs\head_localization_v6_20261022\yolov8\weights\best.pt; D:\CNTT\Nam 4 Ki 1\Học máy\Project\runs\head_localization_v6_20261022\yolo11\weights\best.pt. Kết quả checkpoint giữa lượt không thay kết quả sau huấn luyện. Xem bảng định vị và tệp JSON/CSV gốc để tách Precision/Recall từng lớp, ma trận nhầm lẫn và độ trễ ảnh tĩnh.

## Test toàn ảnh

Chưa chạy test toàn ảnh của luồng mới. Chỉ chạy khi cả hai mô hình vượt qua đối chiếu validation và ca hồi quy phát triển; kết quả test vùng cắt không thay cho phép đo này.

## Nghiệm thu sau huấn luyện

Trạng thái quy trình: rejected. Chi tiết các điều kiện kiểm tra và lý do có trong runs/head_research_completion_v6_20261022/summary.json. Không tự thay mô hình camera. Điều kiện không đạt thì giữ nguyên kết quả từ chối và không chạy test để dò chỉnh ngưỡng.

## Thực thi Gemini và kiểm tra độc lập

Các worker Claude CLI được cấu hình ag/gemini-3.8-flash-high, effort max; tổng 57 thao tác Edit đã ghi nhận. Có 2 phiên kết thúc với lỗi; mã thực tế được giữ, kiểm tra và sửa tiếp độc lập. Kiểm thử phần mềm không chứng minh chất lượng nhận diện; xem log và số đo thật kèm theo.

## Tiến độ bộ dò vùng đầu

completed; yolo11; epoch 12/12. Đây là ảnh chụp trạng thái tại lúc xuất báo cáo.

## Đối chiếu DOCX gốc

Bổ sung phương pháp ở 2.4, huấn luyện ở 2.5 và thực nghiệm đối chứng ở 2.6. Chương 3 tách kết quả YOLO gốc, bộ phân loại vùng cắt và toàn bộ luồng cải tiến. FPS ảnh tĩnh không thay FPS camera. Chưa có bằng chứng đạt điều kiện nghiệm thu thì chưa thay mô hình phục vụ.

| Thử nghiệm / tập vùng cắt | Thu hồi mũ thật | Nhận nhầm không mũ thành mũ | Số vùng đầu |
|---|---|---|---|
| Ban đầu / Val | 95.07% | 2.00% | 1500 |
| Ban đầu / Test | 96.27% | 2.93% | 1500 |
| Ưu tiên mẫu mũ thường / Val | 95.07% | 0.40% | 1500 |
| Ưu tiên mẫu mũ thường / Test | 94.53% | 0.67% | 1500 |
| Tăng cường màu (train) / Val | 95.07% | 0.27% | 1500 |
| Tăng cường màu (train) / Test | 94.40% | 0.67% | 1500 |

| Mô hình / luồng | Đầu khớp nhãn đúng | Mũ bảo hộ báo sai | Khung thừa / nền |
|---|---|---|---|
| yolov8 / Trước | 0/5 | 1 | 0 |
| yolo11 / Trước | 0/5 | 1 | 0 |
| yolov8 / Ban đầu, bộ dò cũ | 1/5 | 3 | 0 |
| yolo11 / Ban đầu, bộ dò cũ | 0/5 | 7 | 2 |
| yolov8 / Bộ dò đầu hoàn tất | 1/5 | 1 | 2 |
| yolo11 / Bộ dò đầu hoàn tất | 4/5 | 0 | 1 |
| yolov8 / 12 epoch, single640 | 0/5 | 0 | 0 |
| yolov8 / 12 epoch, tiled960 | 1/5 | 1 | 2 |
| yolov8 / Tăng cường màu, bộ dò cũ | 4/5 | 0 | 0 |
| yolo11 / Tăng cường màu, bộ dò cũ | 4/5 | 3 | 2 |

| Luồng toàn ảnh / mô hình | Thu hồi vùng đầu | Precision vùng đầu | Khung mũ sai |
|---|---|---|---|
| yolov8 / Gốc | 92.26% | 90.20% | 5 |
| yolov8 / Bộ dò đầu mới | 89.83% | 79.57% | 46 |
| yolo11 / Gốc | 91.69% | 88.52% | 6 |
| yolo11 / Bộ dò đầu mới | 89.54% | 81.49% | 51 |

| Tập / luồng / mô hình | Lớp | Precision | Recall | F1 | TP / FP / FN |
|---|---|---|---|---|---|
| Val / yolov8 / Gốc | Mũ bảo hộ | 96.21% | 81.41% | 88.19% | 127 / 5 / 29 |
| Val / yolov8 / Gốc | Không mũ bảo hộ | 86.60% | 92.99% | 89.68% | 504 / 78 / 38 |
| Val / yolov8 / Bộ dò đầu | Mũ bảo hộ | 71.95% | 75.64% | 73.75% | 118 / 46 / 38 |
| Val / yolov8 / Bộ dò đầu | Không mũ bảo hộ | 77.72% | 89.48% | 83.19% | 485 / 139 / 57 |
| Val / yolo11 / Gốc | Mũ bảo hộ | 95.52% | 82.05% | 88.28% | 128 / 6 / 28 |
| Val / yolo11 / Gốc | Không mũ bảo hộ | 84.55% | 91.88% | 88.06% | 498 / 91 / 44 |
| Val / yolo11 / Bộ dò đầu | Mũ bảo hộ | 68.71% | 71.79% | 70.22% | 112 / 51 / 44 |
| Val / yolo11 / Bộ dò đầu | Không mũ bảo hộ | 79.97% | 89.11% | 84.29% | 483 / 121 / 59 |