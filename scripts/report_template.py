"""Map measured report blocks to the headings of the original group DOCX."""
import csv
import json
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


def template_blocks(root, models, report):
    template = root / "Project_Report_Machine_Learning_Group1.docx"
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    headings = []
    with ZipFile(template) as archive:
        document = ElementTree.fromstring(archive.read("word/document.xml"))
    for paragraph in document.findall(".//w:body/w:p", ns):
        style = paragraph.find("w:pPr/w:pStyle", ns)
        if style is not None and style.get(f"{{{ns['w']}}}val", "").startswith("TOC"):
            continue
        text = "".join(item.text or "" for item in paragraph.findall(".//w:t", ns)).strip()
        if re.match(r"^[23]\.\d+\.\d+\.\s", text):
            headings.append(text)
    sections = {}
    active = None
    for block in report:
        if block["kind"] == "heading":
            active = block["text"]
            sections[active] = []
        elif active:
            sections[active].append(block)

    def part(prefix):
        return next(value for title, value in sections.items() if title.startswith(prefix))

    output = []
    def p(text): output.append({"kind": "paragraph", "text": text})
    def h(text, level=2): output.append({"kind": "heading", "text": text, "level": level})
    def table(headers, rows): output.append({"kind": "table", "headers": headers, "rows": rows})
    def pct(value): return f"{value * 100:.2f}%"
    def metrics(split):
        table(["Mô hình", "Precision", "Recall", "mAP@50", "mAP@50:95"], [
            [item["splits"][split]["model"] + "n", *[pct(item["splits"][split]["metrics"][key])
             for key in ("precision", "recall", "map50", "map5095")]] for item in models])

    h("DỮ LIỆU ĐIỀN BÁO CÁO DOCX GỐC", 1)
    p("Đối chiếu trực tiếp các đề mục Chương 2 và Chương 3 trong " + template.name +
      ". Sao chép nội dung tương ứng, cập nhật đánh số bảng/hình và mục lục trong Word. "
      "Báo cáo này không sửa tài liệu gốc. Bảng phần trăm đã nhân 100; JSON/CSV lưu tỷ lệ 0–1. "
      "Nguồn đo, cấu hình và các giới hạn nằm trong bao-cao-thuc-nghiem.docx cùng thư mục.")
    p("Mỗi mô hình có một lượt huấn luyện chính; chưa có thí nghiệm quét siêu tham số hoặc nhiều seed. "
      "Không viết kết luận về tốc độ video/webcam thực khi chưa đo trên cảnh của người dùng.")
    routes = {
        "2.1": ("2.1.", "Bài toán đầu vào/đầu ra và hai trạng thái nhãn; giải thích phạm vi vùng đầu."),
        "2.2": ("2.1.", "Thống kê bộ dữ liệu và kiểm tra chất lượng; xem docs/dataset-audit.json."),
        "2.3": ("2.2.", "Lựa chọn hai kiến trúc cùng biến thể n; SSD-MobileNet chỉ là khảo sát."),
        "2.4": ("2.2.", "Kiến trúc, head, hàm mất mát và NMS; sơ đồ cấu trúc trong YAML thư viện."),
        "2.5": ("2.3.", "Cấu hình thực tế, transfer learning, augmentation và chọn best.pt theo validation."),
        "2.6": ("2.4.", "Phép đánh giá, IoU/confidence, đo độ trễ và cách diễn giải FPS."),
        "2.7": ("4.", "Luồng camera/ảnh/video và cài đặt trong README.md."),
    }
    specific = {
        "2.2.4": "Dữ liệu bàn giao đã ở định dạng YOLO; không tuyên bố đã tự chuyển XML/VOC. "
                   "Mỗi dòng nhãn: class_id x_center y_center width height; bốn tọa độ chuẩn hóa 0–1. "
                   "Ảnh/nhãn cùng stem trong images/<split> và labels/<split>; data.yaml khai báo hai lớp.",
        "2.2.5": "Giữ riêng test bàn giao; chia 20% phần không phải test làm validation với seed 42. "
                   "Bước chuẩn bị ban đầu loại 39 ảnh trùng chính xác theo RGB đã giải mã. "
                   "Kiểm tra hiện tại là trùng theo byte; chưa đánh giá ảnh gần trùng hoặc cùng cảnh.",
        "2.5.4": "results.csv ghi loss train/validation và chỉ số validation từng epoch. "
                   "Các cột metrics/* trong file này thuộc validation, không phải phép đánh giá train cuối cùng. "
                   "metrics-train.json là phép đánh giá lại train bằng best.pt, không augmentation ngẫu nhiên.",
        "2.5.5": "Chọn best.pt theo fitness validation của phiên bản Ultralytics cài đặt; last.pt dùng tiếp tục lượt bị ngắt. "
                   "Không chọn checkpoint hoặc điều chỉnh confidence bằng kết quả test.",
    }
    for title in headings:
        key = title.split(" ", 1)[0].rstrip(".")
        h(title)
        if key.startswith("2."):
            prefix, instruction = routes[".".join(key.split(".")[:2])]
            p(instruction + " Nguồn: mục " + prefix + " trong bao-cao-thuc-nghiem.docx.")
            if key in specific:
                p(specific[key])
            # Each parent section includes the corresponding measured source once.
            if key.endswith(".1"):
                output.extend(part(prefix))
            if key == "2.2.6":
                output.extend(part("2.3."))
        elif key == "3.1.1":
            for item in models:
                p(item["splits"]["test"]["model"] + "n: " + json.dumps(item["config"]["environment"], ensure_ascii=False))
            p("Nguồn: runs/<run>/shwd-run.json. Phần cứng và phiên bản nêu tại đây là môi trường thực nghiệm thực tế.")
        elif key == "3.1.2":
            output.extend(block for block in part("2.1.") if block["kind"] == "table")
            output.extend(block for block in part("2.3.") if block["kind"] == "table")
            table(["Mô hình", "Epoch hoàn thành", "Epoch tối đa"], [
                [item["splits"]["test"]["model"] + "n", str(item["config"]["epochsCompleted"]), str(item["config"]["epochs"])] for item in models])
        elif key in ("3.2.1", "3.2.3"):
            rows = []
            for item in models:
                with (item["run"] / "results.csv").open(encoding="utf-8-sig") as handle:
                    history = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(handle)]
                selected = (history[0], history[-1]) if key == "3.2.1" else (max(history, key=lambda r: float(r["metrics/mAP50-95(B)"])),)
                for row in selected:
                    rows.append([item["splits"]["test"]["model"] + "n", row["epoch"],
                                 *[row[f"train/{loss}_loss"] for loss in ("box", "cls", "dfl")],
                                 pct(float(row["metrics/mAP50-95(B)"]))])
            table(["Mô hình", "Epoch", "Box loss train", "Cls loss train", "DFL loss train", "mAP@50:95 val"], rows)
            p("Nguồn: results.csv và results.png từng run. Loss đầu/cuối đo dưới lịch augmentation thay đổi, "
              "đặc biệt mosaic tắt ở giai đoạn cuối; không dùng riêng hai điểm để chứng minh hội tụ. "
              "Ở mục 3.2.3, bảng nêu epoch đạt mAP@50:95 validation lớn nhất ghi trong CSV đã làm tròn. "
              "Xem cả đường cong loss validation, độ dao động cuối quá trình và khoảng cách train/val khi nhận xét.")
        elif key in ("3.2.2", "3.3.1", "3.4.1"):
            split = {"3.2.2": "train", "3.3.1": "val", "3.4.1": "test"}[key]
            metrics(split)
            p(f"Nguồn: metrics-{split}.json của mỗi run; đánh giá bằng best.pt, batch=1, 640×640.")
        elif key == "3.3.2":
            p("Hai kiến trúc dùng cùng cấu hình huấn luyện, mỗi kiến trúc một seed. "
              "best.pt của từng kiến trúc được chọn theo validation; không có quét cấu hình để báo cáo. "
              "Đối chiếu bảng validation tại mục 3.3.1 và đường cong results.png.")
        elif key == "3.4.2":
            for item in models:
                p(item["splits"]["test"]["model"] + "n")
                table(["Lớp", "Precision", "Recall", "AP@50", "AP@50:95"], [
                    [label, *[pct(value[k]) for k in ("precision", "recall", "map50", "map5095")]]
                    for label, value in item["splits"]["test"]["perClass"].items()])
                p("Ma trận nhầm lẫn: " + str(item["run"] / "evaluation_test/confusion_matrix_normalized.png"))
                confusion = json.loads((item["run"] / "confusion-test.json").read_text(encoding="utf-8"))
                table(["Dự đoán / Nhãn thật", *confusion["labels"]], [
                    [label, *map(str, row)] for label, row in zip(confusion["labels"], confusion["counts"])])
                p(f"Hàng=dự đoán, cột=nhãn thật; confidence>{confusion['confidence']}, "
                  f"IoU ghép hộp>{confusion['matchingIoU']}; NMS IoU={confusion['nmsIoU']}. "
                  "Ma trận số đếm chưa chuẩn hóa; biểu đồ PNG chuẩn hóa theo cột nhãn thật.")
            p("Có cả hàng/cột background; ghi rõ ngưỡng của bộ đánh giá. Không cộng bảng lỗi confidence=0.35 vào ma trận này.")
        elif key == "3.4.3":
            for item in models:
                for row in item["analysis"]["worstCases"][:3]:
                    p(str(item["run"] / "error-analysis" / row["preview"]) +
                      f" — {row['errors']} FP+FN; trái nhãn thật, phải dự đoán; xanh=có mũ, đỏ=không mũ.")
            p("Đây là mẫu chọn theo nhiều lỗi nhất, không đại diện độ chính xác trung bình; các hình đã nhúng trong báo cáo thực nghiệm.")
        elif key == "3.5.1":
            table(["Mô hình", "Mean ms", "Median ms", "p95 ms", "1000/mean (ảnh/s)"], [
                [item["splits"]["test"]["model"] + "n", *[f"{item['analysis']['benchmark'][k]:.2f}"
                 for k in ("meanMs", "medianMs", "p95Ms", "fps")]] for item in models])
            output.extend(part("2.4.")[-1:])
        elif key == "3.5.2":
            p("Chưa đo FPS đầu-cuối trên video hiện trường. Benchmark ảnh ở mục 3.5.1 không bao gồm "
              "giải mã video, lấy khung hình, truyền HTTP và hiển thị. Không điền tốc độ model vào FPS chương trình. "
              "Khi đo bổ sung, ghi tên/độ phân giải/FPS video, thời lượng, thiết bị, confidence, số khung xử lý "
              "và thời gian thực; FPS xử lý = số khung đã phân tích / thời gian đo.")
        elif key == "3.5.3":
            p("Chạy start.ps1 theo README.md, mở giao diện, chọn model đã đăng ký, bật camera hoặc "
              "tải ảnh/video. Chụp màn hình có tên model, confidence, hộp và số vùng đầu có/không mũ. "
              "Ảnh QA tổng hợp trong docs chỉ chứng minh kiểm tra phần mềm; không dùng làm bằng chứng độ chính xác hiện trường.")
        elif key == "3.6.1":
            for split in ("train", "val", "test"):
                p("Tập " + split)
                metrics(split)
            output.extend(part("3.3."))
        elif key == "3.6.2":
            for item in models:
                p(item["splits"]["test"]["model"] + "n; confidence=0.35, ghép đúng lớp tại IoU>=0.5.")
                table(["Lớp", "TP", "FP", "FN", "Precision", "Recall"], [
                    [label, str(value["tp"]), str(value["fp"]), str(value["fn"]), pct(value["precision"]), pct(value["recall"])]
                    for label, value in item["analysis"]["perClass"].items()])
            output.extend(part("3.4."))
        elif key == "3.6.3":
            p("Ứng dụng minh họa hỗ trợ phát hiện vùng đầu có/không mũ theo từng khung hình, không định danh "
              "hay đếm người duy nhất. Luồng mặc định không lưu ảnh camera lên ổ đĩa; khung hình được gửi "
              "tới backend chạy cục bộ. Khi triển khai ngoài phòng thực nghiệm cần thông báo cho người lao động, "
              "xác định mục đích/phạm vi truy cập và chính sách lưu giữ. Chưa có đánh giá độc lập trên công trường; "
              "không dùng mô hình làm căn cứ duy nhất cho quyết định an toàn hoặc xử lý cá nhân.")
        else:
            raise ValueError("Unmapped original template heading: " + title)
    h("KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", 1)
    p("Kết quả đạt được: huấn luyện và đánh giá hai mô hình YOLOv8n/YOLO11n trên ba tập SHWD; "
      "xuất chỉ số tổng, theo lớp, tốc độ và ảnh lỗi; tích hợp suy luận ảnh, camera và video với giao diện không đăng nhập. "
      "Các chỉ số cụ thể lấy từ bảng test 3.4.1 và tốc độ 3.5.1. Hạn chế và hướng phát triển lấy từ mục 3.6.2. "
      "Mức xác minh phần mềm cuối cùng xem docs/completion-verification.json và bằng chứng chạy thực tế.")
    return output


def write_markdown(path, blocks):
    result = []
    for block in blocks:
        if block["kind"] == "heading":
            result.append("#" * block["level"] + " " + block["text"])
        elif block["kind"] == "paragraph":
            result.append(block["text"])
        elif block["kind"] == "image":
            result.append(f"![{block['caption']}]({Path(block['path']).as_posix()})")
        elif block["kind"] == "table":
            result.append("\n".join(["| " + " | ".join(block["headers"]) + " |",
                                      "| " + " | ".join("---" for _ in block["headers"]) + " |",
                                      *["| " + " | ".join(map(str, row)) + " |" for row in block["rows"]]]))
    path.write_text("\n\n".join(result), encoding="utf-8")
