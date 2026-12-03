import React, { useState } from 'react';
import type { LucideIcon } from 'lucide-react';
import {
  Camera,
  Maximize2,
  Cpu,
  Network,
  Target,
  SlidersHorizontal,
  ChevronDown,
  Info,
  ExternalLink,
} from 'lucide-react';
import './methodology-screen.css';
import { InteractiveIoU } from '../components/InteractiveIoU';
import { DATASET_TOTALS } from '../constants/datasetData';

interface PipelineStage {
  id: string;
  num: string;
  title: string;
  shortCaption: string;
  icon: LucideIcon;
  role: string;
  operation: string;
  v8Spec: string;
  v11Spec: string;
  contractNote: string;
}

const STAGES: PipelineStage[] = [
  {
    id: '01',
    num: '01',
    title: 'Ảnh đầu vào',
    shortCaption: 'RGB camera / ảnh hiện trường',
    icon: Camera,
    role: 'Thu nhận dữ liệu hình ảnh hiện trường công trường xây dựng qua camera giám sát hoặc ảnh tĩnh.',
    operation: 'Ảnh 3 kênh màu RGB đa kích thước và tỉ lệ khung hình (landscape, portrait), chứa công nhân và mũ bảo hộ.',
    v8Spec: 'Đầu vào RGB, tập trung phát hiện 2 lớp: hat (đầu có mũ bảo hộ) và person (đầu không mũ).',
    v11Spec: 'Đầu vào RGB tương đương, tập trung phát hiện 2 lớp hat và person.',
    contractNote: 'Quy ước nhãn: Mô hình phát hiện vùng đầu người lao động (head-level), không định vị toàn bộ cơ thể.',
  },
  {
    id: '02',
    num: '02',
    title: 'Letterbox Resize',
    shortCaption: 'Đệm viền chuẩn 640×640',
    icon: Maximize2,
    role: 'Chuẩn hóa kích thước khung hình về chuẩn mô hình mà không làm biến dạng hình học vật thể.',
    operation: 'Co giãn tỉ lệ giữ nguyên aspect ratio, bù đệm viền xám đồng nhất về kích thước cấu hình 640×640 px.',
    v8Spec: 'Tensor đầu vào (3, 640, 640), chuẩn hóa dải giá trị pixel từ [0, 255] sang [0.0, 1.0].',
    v11Spec: 'Tensor đầu vào (3, 640, 640), áp dụng cùng quy tắc letterbox và chuẩn hóa dải giá trị điểm ảnh.',
    contractNote: 'Bảo toàn tỉ lệ hình học của mũ và đầu người là yếu tố then chốt giúp tránh sai lệch bounding box.',
  },
  {
    id: '03',
    num: '03',
    title: 'Backbone trích xuất',
    shortCaption: 'C2f (v8) vs C3k2+C2PSA (v11)',
    icon: Cpu,
    role: 'Mạng nơ-ron tích chập sâu trích xuất tháp đặc trưng đa tầng từ nông đến sâu.',
    operation: 'Truyền luồng gradient qua các khối Cross-Stage Partial và khối tổng hợp không gian đa tỉ lệ.',
    v8Spec: 'Sử dụng khối C2f và kết thúc bằng khối SPPF.',
    v11Spec: 'Sử dụng khối C3k2, kết thúc bằng SPPF và khối chú ý C2PSA ở cuối Backbone.',
    contractNote: 'Khối chú ý C2PSA trong YOLO11 được đặt tại cuối Backbone (sau SPPF), không nằm trong Neck.',
  },
  {
    id: '04',
    num: '04',
    title: 'Neck hợp nhất',
    shortCaption: 'Hợp nhất đa quy mô P3–P5',
    icon: Network,
    role: 'Hợp nhất đặc trưng ngữ nghĩa mức cao với đặc trưng không gian chi tiết mức thấp qua PANet/FPN.',
    operation: 'Kết hợp thông tin từ 3 tầng: P3 (stride 8), P4 (stride 16), P5 (stride 32).',
    v8Spec: 'Hợp nhất tháp đặc trưng P3–P5 bằng các khối C2f và các tầng lấy mẫu UpSample / DownSample.',
    v11Spec: 'Hợp nhất tháp đặc trưng P3–P5 bằng các khối C3k2; khối chú ý C2PSA không nằm trong Neck.',
    contractNote: 'Neck đảm nhận hợp nhất đa tầng đặc trưng cho cả hai mô hình; C2PSA chỉ thuộc Backbone của YOLO11.',
  },
  {
    id: '05',
    num: '05',
    title: 'Decoupled Head',
    shortCaption: 'Tách phân loại & tọa độ',
    icon: Target,
    role: 'Dự đoán lớp đối tượng và tọa độ hộp bao theo cơ chế không dùng neo (Anchor-free).',
    operation: 'Tách biệt hoàn toàn hai nhánh: Nhánh phân loại dùng BCE Loss; Nhánh hộp bao dùng CIoU Loss kết hợp DFL.',
    v8Spec: 'Decoupled Head không neo; gán nhãn dương bằng Task-Aligned Assigner (TAL) kết hợp điểm phân loại và IoU.',
    v11Spec: 'Decoupled Head không neo tương tự; kiến trúc tích chập độc lập cho phân loại và hồi quy hộp bao.',
    contractNote: 'TAL phân bổ nhãn tích cực dựa trên sự kết hợp đồng thời giữa điểm phân loại và mức độ trùng khớp IoU.',
  },
  {
    id: '06',
    num: '06',
    title: 'Lọc NMS',
    shortCaption: 'Triệt tiêu hộp trùng lặp',
    icon: SlidersHorizontal,
    role: 'Lọc bỏ các hộp bao dư thừa, giữ lại phát hiện tối ưu nhất cho từng đối tượng đầu/mũ.',
    operation: 'Lọc sơ bộ theo ngưỡng Confidence, sau đó áp dụng Non-Maximum Suppression triệt tiêu hộp trùng lặp theo IoU.',
    v8Spec: 'Ngưỡng Confidence và ngưỡng IoU NMS được điều chỉnh linh hoạt theo kịch bản suy luận thực tế.',
    v11Spec: 'Cơ chế lọc NMS tương đương; ngưỡng lọc thiết lập trong cấu hình suy luận, không cố định giá trị.',
    contractNote: 'Ngưỡng lọc được xác định theo cấu hình suy luận, không gán cứng ngưỡng cố định.',
  },
];

export const MethodologyScreen: React.FC = () => {
  // Default Backbone selected so architecture differences are immediately clear
  const [selectedStageId, setSelectedStageId] = useState<string>('03');

  const activeStage = STAGES.find((s) => s.id === selectedStageId) ?? STAGES[2];

  const totalImages = DATASET_TOTALS.images.toLocaleString('vi-VN');

  return (
    <div className="rs-container method-lab">
      {/* 1. Header: Focused, concise, research-workspace tone */}
      <header className="method-lab__header">
        <h1 className="method-lab__header-title">Phương pháp &amp; Kiến trúc</h1>
        <p className="method-lab__header-subtitle">
          Đối chiếu giải pháp kiến trúc YOLOv8 và YOLO11 cùng quy trình đánh giá chuẩn hóa trên tập SHWD.
        </p>
      </header>

      <div className="method-lab__quick-summary" role="note">
        <strong>Đọc nhanh:</strong> ảnh → chuẩn hóa → đặc trưng đa tầng → dự đoán hat/person → NMS → kết quả hiển thị.
        Các bước dưới đây giải thích vai trò chính; chi tiết triển khai mở khi cần.
      </div>

      {/* 2. 6-Stage Detection Flow: Connected, interactive, educational */}
      <section className="method-lab__panel method-lab__pipeline-section" aria-label="Quy trình nhận diện">
        <div className="method-lab__panel-header">
          <div className="method-lab__panel-title-group">
            <h2 className="method-lab__panel-title">Quy trình nhận diện</h2>
            <p className="method-lab__panel-subtitle">
              Chọn một bước để tìm hiểu cách mô hình xử lý ảnh.
            </p>
          </div>
          <span className="method-lab__status-badge">6 bước</span>
        </div>

        <div className="method-lab__flow">
          <div className="method-lab__flow-grid" role="group" aria-label="Các bước quy trình suy luận">
            {STAGES.map((stage) => {
              const Icon = stage.icon;
              const isSelected = stage.id === selectedStageId;
              return (
                <button
                  key={stage.id}
                  type="button"
                  data-testid="method-stage"
                  aria-pressed={isSelected}
                  className={`method-lab__stage-btn ${isSelected ? 'is-active' : ''}`}
                  onClick={() => setSelectedStageId(stage.id)}
                >
                  <div className="method-lab__stage-top">
                    <span className="method-lab__stage-num">{stage.num}</span>
                    <Icon size={18} className="method-lab__stage-icon" aria-hidden="true" />
                  </div>
                  <span className="method-lab__stage-name">{stage.title}</span>
                  <span className="method-lab__stage-caption">{stage.shortCaption}</span>
                </button>
              );
            })}
          </div>

          {/* Explanation panel updated via useState */}
          <div className="method-lab__detail-panel" data-testid="method-detail" aria-live="polite">
            <div className="method-lab__detail-header">
              <span className="method-lab__detail-badge">
                Bước {activeStage.num} / 06
              </span>
              <h3 className="method-lab__detail-title">{activeStage.title}</h3>
            </div>

            <p className="method-lab__detail-role">{activeStage.role}</p>

            <details key={activeStage.id} className="method-lab__detail-expandable">
              <summary className="method-lab__detail-summary">
                <span>Giải thích bước này</span>
                <ChevronDown size={16} className="method-lab__detail-arrow" aria-hidden="true" />
              </summary>
              <div className="method-lab__detail-content">
                <div className="method-lab__detail-block">
                  <span className="method-lab__detail-label">Thao tác xử lý:</span>
                  <p className="method-lab__detail-text">{activeStage.operation}</p>
                </div>

                <div className="method-lab__detail-comparison">
                  <div className="method-lab__detail-col">
                    <div className="method-lab__detail-col-header">
                      <span className="method-lab__model-chip">YOLOv8</span>
                    </div>
                    <p className="method-lab__detail-spec">{activeStage.v8Spec}</p>
                  </div>

                  <div className="method-lab__detail-col">
                    <div className="method-lab__detail-col-header">
                      <span className="method-lab__model-chip method-lab__model-chip--amber">YOLO11</span>
                    </div>
                    <p className="method-lab__detail-spec">{activeStage.v11Spec}</p>
                  </div>
                </div>

                <div className="method-lab__detail-note">
                  <Info size={16} className="method-lab__detail-note-icon" aria-hidden="true" />
                  <span>{activeStage.contractNote}</span>
                </div>
              </div>
            </details>
          </div>
        </div>
      </section>

      {/* 3. Compact Architecture Comparison Table */}
      <section className="method-lab__panel method-lab__arch-panel" aria-label="So sánh kiến trúc">
        <div className="method-lab__panel-header">
          <div className="method-lab__panel-title-group">
            <h2 className="method-lab__panel-title">So sánh kiến trúc</h2>
            <p className="method-lab__panel-subtitle">
              So sánh trực diện các khối thành phần cốt lõi trong giải pháp phát hiện mũ bảo hộ SHWD
            </p>
          </div>
          <span className="method-lab__status-badge">YOLOv8 / YOLO11</span>
        </div>

        <div className="method-lab__table-wrapper">
          <table className="method-lab__arch-table">
            <caption className="method-lab__sr-only">
              Bảng so sánh chi tiết các thành phần kiến trúc giữa YOLOv8 và YOLO11
            </caption>
            <thead>
              <tr>
                <th scope="col" className="method-lab__th-feature">Đặc tính kiến trúc</th>
                <th scope="col" className="method-lab__th-model">YOLOv8</th>
                <th scope="col" className="method-lab__th-model">YOLO11</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row" className="method-lab__row-feature">Khối trích xuất chính</th>
                <td><strong className="method-lab__code-tag">C2f</strong></td>
                <td><strong className="method-lab__code-tag method-lab__code-tag--amber">C3k2</strong></td>
              </tr>
              <tr>
                <th scope="row" className="method-lab__row-feature">Khối chú ý</th>
                <td className="method-lab__text-subtle">Không</td>
                <td><strong className="method-lab__code-tag method-lab__code-tag--amber">C2PSA</strong> ở cuối Backbone</td>
              </tr>
              <tr>
                <th scope="row" className="method-lab__row-feature">Khối đa quy mô SPPF</th>
                <td>Có</td>
                <td>Có</td>
              </tr>
              <tr>
                <th scope="row" className="method-lab__row-feature">Tháp đặc trưng Neck</th>
                <td>P3, P4, P5</td>
                <td>P3, P4, P5</td>
              </tr>
              <tr>
                <th scope="row" className="method-lab__row-feature">Cấu trúc Detection Head</th>
                <td>Không neo · tách hai nhánh</td>
                <td>Không neo · tách hai nhánh</td>
              </tr>
            </tbody>
          </table>
        </div>

        {/* Short expandable explanation for C2f / C3k2 / C2PSA / TAL / Loss */}
        <details className="method-lab__expandable">
          <summary className="method-lab__expandable-summary">
            <span className="method-lab__expandable-title">
              <Info size={16} className="method-lab__inline-icon" aria-hidden="true" />
              Chi tiết kỹ thuật rút gọn: C2f, C3k2, C2PSA, TAL và hàm mất mát
            </span>
            <ChevronDown size={16} className="method-lab__expandable-arrow" aria-hidden="true" />
          </summary>
          <div className="method-lab__expandable-content">
            <div className="method-lab__term-grid">
              <div className="method-lab__term-card">
                <h4 className="method-lab__term-title">Khối C2f (YOLOv8)</h4>
                <p className="method-lab__term-desc">
                  Kiến trúc Cross-Stage Partial với 2 nhánh tích chập; mở rộng đường truyền gradient phong phú từ ELAN giúp trích xuất biểu diễn đặc trưng hiệu quả mà không làm phình to chi phí tính toán FLOPs.
                </p>
              </div>

              <div className="method-lab__term-card">
                <h4 className="method-lab__term-title">Khối C3k2 (YOLO11)</h4>
                <p className="method-lab__term-desc">
                  Biến thể cải tiến từ khối C2f với cấu trúc kernel tích chập tùy biến linh hoạt trong các tầng trích xuất đặc trưng.
                </p>
              </div>

              <div className="method-lab__term-card">
                <h4 className="method-lab__term-title">Khối chú ý C2PSA (YOLO11)</h4>
                <p className="method-lab__term-desc">
                  Tích hợp <strong>khối chú ý C2PSA</strong> tại <strong>cuối Backbone</strong> (sau SPPF) để trích xuất biểu diễn đặc trưng trước khi truyền sang Neck; Neck không chứa C2PSA.
                </p>
              </div>

              <div className="method-lab__term-card">
                <h4 className="method-lab__term-title">Gán nhãn Task-Aligned Assigner (TAL)</h4>
                <p className="method-lab__term-desc">
                  Thuật toán gán nhãn động chọn mẫu tích cực bằng cách căn chỉnh đồng thời điểm phân loại và mức độ trùng khớp hộp bao IoU với ground truth.
                </p>
              </div>

              <div className="method-lab__term-card">
                <h4 className="method-lab__term-title">Bộ hàm mất mát (Loss Formulation)</h4>
                <p className="method-lab__term-desc">
                  Nhánh phân loại sử dụng <strong>Binary Cross-Entropy (BCE)</strong>. Nhánh hồi quy hộp bao kết hợp <strong>CIoU Loss</strong> cùng <strong>Distribution Focal Loss (DFL)</strong>.
                </p>
              </div>
            </div>
          </div>
        </details>
      </section>

      {/* 4. Interactive IoU Visualizer: No transformed ancestor, fully functional */}
      <section className="method-lab__panel method-lab__iou-section" aria-label="Trực quan hóa tương tác chỉ số IoU">
        <div className="method-lab__panel-header">
          <div className="method-lab__panel-title-group">
            <h2 className="method-lab__panel-title">Trực quan hóa &amp; Thực nghiệm chỉ số IoU</h2>
            <p className="method-lab__panel-subtitle">
              Kéo thả hoặc thay đổi tọa độ hai hộp bao để quan sát trực tiếp diện tích giao trên hợp (Intersection over Union).
            </p>
          </div>
        </div>
        <div className="method-lab__iou-wrapper">
          <InteractiveIoU />
        </div>
      </section>

      {/* 5. Foundational CV Concepts & Official Ultralytics References */}
      <details className="method-lab__panel method-lab__concepts-section">
        <summary className="method-lab__concepts-summary">
          <div className="method-lab__concepts-summary-text">
            <h2 className="method-lab__panel-title method-lab__panel-title--inline">
              Nguyên tắc học máy &amp; Tài liệu tham khảo chính thức
            </h2>
            <p className="method-lab__panel-subtitle method-lab__panel-subtitle--inline">
              Chi tiết học chuyển giao, phân bổ tập SHWD thực tế, chỉ số mAP và tài liệu Ultralytics
            </p>
          </div>
          <ChevronDown size={18} className="method-lab__concepts-arrow" aria-hidden="true" />
        </summary>

        <div className="method-lab__concepts-content">
          <div className="method-lab__concepts-grid">
            <div className="method-lab__concept-card">
              <h3 className="method-lab__concept-title">Học chuyển giao &amp; Định nghĩa 2 lớp SHWD</h3>
              <p className="method-lab__concept-desc">
                Mô hình khởi tạo từ trọng số COCO pre-trained và tinh chỉnh cho 2 lớp nhãn của tập SHWD:
                <strong className="method-lab__text-graphite"> hat</strong> (đầu người có đội mũ bảo hộ) và
                <strong className="method-lab__text-graphite"> person</strong> (đầu người không đội mũ bảo hộ).
                Hệ thống phát hiện theo vùng đầu người lao động, không gán nhãn toàn bộ cơ thể.
              </p>
            </div>

            <div className="method-lab__concept-card">
              <h3 className="method-lab__concept-title">Phân chia tập dữ liệu SHWD thực tế</h3>
              <p className="method-lab__concept-desc">
                Tổng quy mô tập dữ liệu gồm {totalImages} ảnh với tỉ lệ phân chia thực tế:
                <br />• <strong className="method-lab__text-graphite">Train ({DATASET_TOTALS.trainPct}%):</strong> Tối ưu hóa gradient và cập nhật trọng số mô hình.
                <br />• <strong className="method-lab__text-graphite">Val ({DATASET_TOTALS.valPct}%):</strong> Đánh giá định kỳ theo epoch và chọn trọng số tối ưu.
                <br />• <strong className="method-lab__text-graphite">Test ({DATASET_TOTALS.testPct}%):</strong> Đánh giá kiểm thử độc lập cuối cùng.
              </p>
            </div>

            <div className="method-lab__concept-card">
              <h3 className="method-lab__concept-title">Tăng cường dữ liệu (Data Augmentation)</h3>
              <p className="method-lab__concept-desc">
                Các phép tăng cường (Mosaic, biến đổi màu HSV, lật ngẫu nhiên) được cấu hình theo tệp huấn luyện thực tế của Ultralytics.
                Không mặc định khẳng định kích hoạt MixUp. Tập Val và Test giữ nguyên ảnh thực tế, không áp dụng tăng cường ngẫu nhiên.
              </p>
            </div>

            <div className="method-lab__concept-card">
              <h3 className="method-lab__concept-title">Đánh giá Precision &amp; Recall theo lớp</h3>
              <p className="method-lab__concept-desc">
                <strong className="method-lab__text-graphite">Precision:</strong> Tỉ lệ dự đoán đúng trên tổng số phát hiện đối với từng lớp hat và person.
                <br /><strong className="method-lab__text-graphite">Recall:</strong> Tỉ lệ phát hiện thành công trên tổng số mục tiêu thực tế tại hiện trường, bảo đảm không bỏ sót vi phạm.
              </p>
            </div>

            <div className="method-lab__concept-card">
              <h3 className="method-lab__concept-title">Chỉ số mAP@0.50 và mAP@0.50:0.95</h3>
              <p className="method-lab__concept-desc">
                <strong className="method-lab__text-graphite">mAP@0.50:</strong> Độ chính xác trung bình tại ngưỡng giao IoU cố định 0.50.
                <br /><strong className="method-lab__text-graphite">mAP@0.50:0.95:</strong> Tiêu chuẩn COCO nghiêm ngặt, tính trung bình qua 10 ngưỡng IoU liên tiếp (0.50 đến 0.95 với bước 0.05), đánh giá độ khít của bounding box.
              </p>
            </div>

            <div className="method-lab__concept-card">
              <h3 className="method-lab__concept-title">Độ trễ suy luận vs Tốc độ khung hình camera</h3>
              <p className="method-lab__concept-desc">
                <strong className="method-lab__text-graphite">Inference Latency (ms):</strong> Thời gian xử lý nơ-ron thuần túy trên GPU/CPU cho mỗi ảnh 640×640.
                <br /><strong className="method-lab__text-graphite">Camera FPS:</strong> Tốc độ khung hình thực tế của hệ thống luồng video, phụ thuộc thêm vào I/O giải mã khung hình và render đồ họa.
              </p>
            </div>
          </div>

          {/* Surveyed SSD-MobileNet Note: Honest survey disclosure without fabricated claims */}
          <div className="method-lab__survey-box">
            <div className="method-lab__survey-tag">Khảo cứu cơ sở</div>
            <h4 className="method-lab__survey-title">Khảo cứu lý thuyết mô hình SSD-MobileNet</h4>
            <p className="method-lab__survey-desc">
              Trong giai đoạn khảo sát lý thuyết ban đầu, kiến trúc <strong>SSD-MobileNet</strong> được khảo cứu như một giải pháp kinh điển thuộc nhóm mạng sử dụng hộp neo (anchor-based) cho thiết bị biên.
              Hệ thống không đánh giá thực nghiệm mô hình này trên cùng quy trình chuẩn hóa SHWD mà tập trung đánh giá chuyên sâu hai đại diện anchor-free hiện đại là YOLOv8 và YOLO11.
            </p>
          </div>

          {/* 3 Official Ultralytics Reference Links */}
          <div className="method-lab__ref-section">
            <h3 className="method-lab__ref-heading">Tài liệu tham khảo chính thức (Ultralytics)</h3>
            <div className="method-lab__ref-grid">
              <a
                href="https://docs.ultralytics.com/models/yolov8/"
                target="_blank"
                rel="noopener noreferrer"
                className="method-lab__ref-card"
              >
                <div className="method-lab__ref-card-body">
                  <span className="method-lab__ref-name">YOLOv8 Documentation</span>
                  <span className="method-lab__ref-desc">Cấu trúc khối C2f, Decoupled Head và cơ chế TaskAlignedAssigner</span>
                </div>
                <ExternalLink size={15} className="method-lab__ref-icon" aria-hidden="true" />
              </a>

              <a
                href="https://docs.ultralytics.com/models/yolo11/"
                target="_blank"
                rel="noopener noreferrer"
                className="method-lab__ref-card"
              >
                <div className="method-lab__ref-card-body">
                  <span className="method-lab__ref-name">YOLO11 Documentation</span>
                  <span className="method-lab__ref-desc">Kiến trúc khối C3k2 và khối chú ý C2PSA ở cuối Backbone</span>
                </div>
                <ExternalLink size={15} className="method-lab__ref-icon" aria-hidden="true" />
              </a>

              <a
                href="https://docs.ultralytics.com/guides/yolo-architecture/"
                target="_blank"
                rel="noopener noreferrer"
                className="method-lab__ref-card"
              >
                <div className="method-lab__ref-card-body">
                  <span className="method-lab__ref-name">YOLO Architecture Guide</span>
                  <span className="method-lab__ref-desc">Nguyên lý tháp đặc trưng FPN/PANet và Anchor-Free Decoupled Head</span>
                </div>
                <ExternalLink size={15} className="method-lab__ref-icon" aria-hidden="true" />
              </a>
            </div>
          </div>
        </div>
      </details>
    </div>
  );
};
