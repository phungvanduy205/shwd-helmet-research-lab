"""Generate measured comparison CSV/PNG and Vietnamese experiment report (Markdown + Word)."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--reuse-timings", action="store_true", help="Export existing measurements without refreshing both predict benchmarks")
    args = parser.parse_args()
    from audit_dataset import main as audit_dataset
    audit_dataset()
    output = ROOT / "runs/reports"
    output.mkdir(parents=True, exist_ok=True)
    models, records = [], []
    for run in args.runs:
        run = run.resolve()
        config = json.loads((run / "shwd-run.json").read_text(encoding="utf-8"))
        analysis = json.loads((run / "error-analysis/summary.json").read_text(encoding="utf-8"))
        splits = {}
        for split in ("train", "val", "test"):
            value = json.loads((run / f"metrics-{split}.json").read_text(encoding="utf-8"))["runs"][0]
            splits[split] = value
            records.append({"model": value["model"] + value["variant"], "split": split, **value["metrics"]})
        models.append({"run": run, "config": config, "analysis": analysis, "splits": splits})
    if len(models) != 2 or {item["config"]["model"] for item in models} != {"yolov8", "yolo11"}:
        raise ValueError("Report requires one completed YOLOv8 run and one completed YOLO11 run")
    settings = models[0]["config"]["trainingSettings"]
    matched_keys = ("batch", "imgsz", "epochs", "seed", "optimizer", "lr0", "lrf", "momentum", "weight_decay",
                    "warmup_epochs", "patience", "hsv_h", "hsv_s", "hsv_v", "scale", "translate", "fliplr",
                    "flipud", "mosaic", "close_mosaic", "mixup", "copy_paste", "box", "cls", "dfl")
    if any(settings.get(key) != models[1]["config"]["trainingSettings"].get(key) for key in matched_keys):
        raise ValueError("Training configurations differ; do not report a controlled comparison")
    if not args.reuse_timings:
        # Run both timings after all training, avoiding a comparison across power states.
        for item in models:
            subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/analyze_errors.py"),
                            "--run", str(item["run"]), "--benchmark-only", "--device",
                            str(item["config"]["device"])], cwd=ROOT, check=True)
            item["analysis"] = json.loads((item["run"] / "error-analysis/summary.json").read_text(encoding="utf-8"))
        subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/publish_results.py"),
                        "--runs", *[str(item["run"]) for item in models]], cwd=ROOT, check=True)
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    names = [item["splits"]["test"]["model"] + "n" for item in models]
    values = [[item["splits"]["test"]["metrics"][key] * 100 for item in models] for key in ("map50", "map5095")]
    values.append([item["analysis"]["benchmark"]["meanMs"] for item in models])
    for axis, title, points in zip(axes, ("Test mAP@50 (%)", "Test mAP@50-95 (%)", "Predict mean (ms/image)"), values):
        bars = axis.bar(names, points, color=["#177b66", "#b77a30"])
        axis.bar_label(bars, fmt="%.2f", padding=3)
        axis.set_title(title)
        axis.set_ylim(0, max(points) * 1.22)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output / "comparison.png", dpi=160)
    plt.close(figure)
    blocks = []
    def heading(text, level=1): blocks.append({"kind": "heading", "text": text, "level": level})
    def paragraph(text): blocks.append({"kind": "paragraph", "text": text})
    def table(headers, rows): blocks.append({"kind": "table", "headers": headers, "rows": rows})
    def image(path, caption):
        from PIL import Image
        with Image.open(path) as picture:
            width, height = picture.size
        blocks.append({"kind": "image", "path": str(path), "caption": caption, "width": width, "height": height})
    def percent(number): return f"{number * 100:.2f}%" if number is not None else "Chưa đo"
    heading("PHÁT HIỆN ĐỘI MŨ BẢO HỘ VỚI YOLOv8 VÀ YOLO11")
    paragraph("Báo cáo phần nghiên cứu mô hình và thực nghiệm của Triệu Tiến Đạt; tích hợp ứng dụng của Phùng Văn Duy. Nhóm 05. Giảng viên hướng dẫn: TS. Ngô Hữu Huy. Số liệu dưới đây được tạo từ các lượt huấn luyện SHWD tại máy, không lấy từ bảng benchmark COCO của nhà cung cấp.")
    heading("2. Cơ sở mô hình và thiết kế thực nghiệm")
    heading("2.1. Bài toán và nhãn dữ liệu", 2)
    paragraph("Đầu vào là ảnh RGB từ ảnh tĩnh, video hoặc webcam. Đầu ra là hộp bao vùng đầu, lớp và độ tin cậy. Trong bản SHWD đang dùng, 0=hat là đầu có mũ bảo hộ; 1=person là đầu không có mũ bảo hộ. Nhãn person không phải hộp toàn thân. Số hộp đếm theo một khung hình, không phải số người duy nhất theo thời gian. Ảnh không có phát hiện không đủ để kết luận hiện trường an toàn.")
    audit = json.loads((ROOT / "docs/dataset-audit.json").read_text(encoding="utf-8"))
    table(["Tập", "Ảnh", "Đầu có mũ", "Đầu không mũ"], [[row["split"], str(row["images"]), str(row["objects"].get("hat", 0)), str(row["objects"].get("person", 0))] for row in audit["splits"]])
    paragraph("Giữ nguyên tập train/val/test được bàn giao; bản chuẩn bị dữ liệu dùng seed 42 để tách validation từ phần không phải test. Kiểm tra lại cặp ảnh/nhãn, lớp, tọa độ chuẩn hóa và ảnh trùng theo byte đều đạt. Không suy ra không còn ảnh gần trùng từ phép kiểm tra này. Dấu vân tay nội dung ảnh và nhãn: " + audit["contentSha256"])
    paragraph(f"Bộ kiểm tra JPEG của Ultralytics đã khôi phục {audit.get('jpegRepairsRecorded', 0)} tệp trong bản giải nén trước khi dùng; chi tiết tại docs/jpeg-repairs.json. File ZIP bàn giao không bị sửa. Dấu vân tay trên được tính lại sau toàn bộ đánh giá, trên chính bản dữ liệu đã xử lý. Giới hạn max_det=300 có thể gây bỏ sót ở ảnh rất đông đầu; số hộp lớn nhất mỗi ảnh theo split: " + "; ".join(f"{row['split']}={row.get('maxObjectsPerImage', 'chưa đo')}" for row in audit["splits"]) + ".")
    heading("2.2. Lựa chọn và kiến trúc", 2)
    paragraph("Chọn YOLOv8n và YOLO11n để so sánh cùng kích thước n trên GPU RTX 3050 6 GB. Cả hai là bộ phát hiện một giai đoạn, head anchor-free tách nhánh phân lớp và hồi quy. YOLOv8 sử dụng C2f; YOLO11 sử dụng C3k2 và C2PSA theo YAML của phiên bản Ultralytics được cài trong môi trường. Backbone trích xuất đặc trưng, neck kết hợp nhiều tỷ lệ, head dự đoán hộp và xác suất lớp. Không giả định YOLO11 sẽ thắng trước khi đo. SSD-MobileNet chỉ thuộc phần khảo sát, không được tính là mô hình đã huấn luyện trong báo cáo này. [1][2]")
    paragraph("Hàm mất mát gồm box loss cho chất lượng hộp bao, classification loss cho lớp và Distribution Focal Loss cho hồi quy vị trí. Sau suy luận, lọc theo confidence rồi dùng NMS giảm các hộp trùng có IoU lớn. IoU bằng diện tích giao chia diện tích hợp. Các hệ số box/cls/dfl và cấu hình thực tế lưu đầy đủ trong args.yaml của từng lượt.")
    heading("2.3. Transfer learning và siêu tham số", 2)
    paragraph("Khởi tạo từ pretrained COCO chính thức, thay đầu ra phù hợp hai lớp SHWD và fine-tune toàn bộ mạng. Hai mô hình dùng cùng chia tập, optimizer, số epoch tối đa, kích thước ảnh, batch và augmentation. best.pt được Ultralytics chọn theo fitness validation (xem mã engine/trainer.py của phiên bản cài đặt); test không tham gia chọn checkpoint hoặc điều chỉnh siêu tham số. Một seed duy nhất cho mỗi kiến trúc chưa chứng minh độ ổn định thống kê.")
    table(["Tham số", "Cấu hình"], [["Mô hình", "YOLOv8n / YOLO11n"],
        ["Ảnh / batch", f"{settings['imgsz']} / {settings['batch']}"],
        ["Epoch tối đa / early stopping", f"{settings['epochs']} / patience {settings['patience']}"],
        ["Seed / deterministic", f"{settings['seed']} / {settings['deterministic']}"],
        ["Optimizer / lr0 / lrf", f"{settings['optimizer']} / {settings['lr0']} / {settings['lrf']}"],
        ["Momentum / weight decay", f"{settings['momentum']} / {settings['weight_decay']}"],
        ["Warmup / workers", f"{settings['warmup_epochs']} epoch / {settings['workers']}"],
        ["Augmentation", f"HSV {settings['hsv_h']},{settings['hsv_s']},{settings['hsv_v']}; translate {settings['translate']}; scale {settings['scale']}; flip ngang {settings['fliplr']}"],
        ["Mosaic", f"{settings['mosaic']}; tắt {settings['close_mosaic']} epoch cuối; mixup={settings['mixup']}; copy_paste={settings['copy_paste']}"],
        ["Gain box / cls / DFL", f"{settings['box']} / {settings['cls']} / {settings['dfl']}"]])
    paragraph("Augmentation chỉ áp dụng cho train; validation và test không dùng tăng cường ngẫu nhiên. Không lật dọc vì không phù hợp góc nhìn thông thường của vùng đầu. Mosaic, dịch chuyển và scale giúp đa dạng kích thước/vị trí; ảnh có nhiều đầu nhỏ hoặc che khuất vẫn có thể khó nhận diện. Các giá trị này là cấu hình đã chọn trước; chưa thực hiện ablation để chứng minh từng augmentation giúp tăng bao nhiêu.")
    paragraph(f"Batch huấn luyện ở bảng là microbatch; engine Ultralytics áp dụng gradient accumulation theo nominal batch nbs={settings.get('nbs')} và lịch warmup. Yêu cầu AMP={settings.get('amp')}; kết quả kiểm tra AMP nằm trong log huấn luyện. Model YOLO26n mà thư viện tải để kiểm tra AMP không phải mô hình SHWD được so sánh. Giá trị batch=1 trong JSON kết quả là batch đánh giá/tốc độ, khác batch huấn luyện.")
    heading("2.4. Định nghĩa phép đo", 2)
    paragraph("Precision=TP/(TP+FP), Recall=TP/(TP+FN). AP tính diện tích dưới đường precision-recall khi quét ngưỡng confidence; mAP@50 lấy trung bình AP các lớp tại IoU=0.50, mAP@50–95 lấy trung bình tại các ngưỡng 0.50 đến 0.95 bước 0.05. Các số P/R của Ultralytics tương ứng ngưỡng mà bộ đánh giá lựa chọn, không mặc định là ngưỡng giao diện 0.35. Báo cáo lỗi ở ngưỡng 0.35 được tách riêng. [3]")
    paragraph("Đánh giá cả train, val và test trên cùng best.pt: train để chẩn đoán mức khớp dữ liệu, val để theo dõi khái quát và chọn trọng số, test để báo cáo cuối. Chạy val batch=1, conf=0.001, NMS IoU=0.7, max_det=300, rect=False (đầu vào 640×640), không TTA. FPS trong JSON là 1000/(preprocess+inference+postprocess ms), không gồm loss, giải mã ảnh, camera và HTTP. Thêm benchmark predict độc lập: 10 lượt warmup và 100 lượt đo batch=1 trên ảnh test đã giải mã, đồng bộ CUDA, gồm chuyển kết quả về CPU; báo mean/median/p95. Không so trực tiếp với FPS camera hoặc benchmark A100/TensorRT.")
    heading("3. Kết quả thực nghiệm")
    for model_index, item in enumerate(models, 1):
        config, run = item["config"], item["run"]
        name = "YOLOv8n" if config["model"] == "yolov8" else "YOLO11n"
        heading(f"3.{model_index}. {name}", 2)
        paragraph(f"Lượt: {run.name}. Hoàn thành {config['epochsCompleted']} epoch trên tối đa {config['epochs']}. Môi trường: " + json.dumps(config["environment"], ensure_ascii=False) + ".")
        if config.get("resumeEvents"):
            paragraph("Lượt huấn luyện đã được tiếp tục từ checkpoint sau gián đoạn: " +
                      json.dumps(config["resumeEvents"], ensure_ascii=False) +
                      ". Trọng số và optimizer được khôi phục; không khẳng định chuỗi tăng cường ngẫu nhiên "
                      "sau khi tiếp tục giống từng bước với lượt chạy liên tục. Đây là giới hạn tái lập của thực nghiệm.")
        table(["Tập", "Precision", "Recall", "mAP@50", "mAP@50–95", "ms/ảnh (val)"], [[split, *[percent(value["metrics"][key]) for key in ("precision", "recall", "map50", "map5095")], f"{value['metrics']['latencyMs']:.2f}"] for split, value in item["splits"].items()])
        table(["Lớp test", "Precision", "Recall", "AP@50", "AP@50–95"], [[cls, *[percent(metrics[key]) for key in ("precision", "recall", "map50", "map5095")]] for cls, metrics in item["splits"]["test"]["perClass"].items()])
        image(run / "results.png", f"{name}: loss và chỉ số validation qua các epoch.")
        image(run / "evaluation_test/confusion_matrix_normalized.png", f"{name}: ma trận nhầm lẫn chuẩn hóa trên test; bao gồm background.")
        confusion = json.loads((run / "confusion-test.json").read_text(encoding="utf-8"))
        paragraph(f"Ma trận dùng confidence>{confusion['confidence']}, IoU ghép hộp>{confusion['matchingIoU']}, "
                  f"NMS IoU={confusion['nmsIoU']}; hàng=dự đoán, cột=nhãn thật. Ngưỡng confidence thấp "
                  "giữ nhiều hộp yếu nên có thể làm tăng mạnh ô background (FP); đây không phải điểm vận hành "
                  "confidence=0.35 của giao diện. Không suy ngược P/R ở bảng AP từ ma trận này. Số đếm gốc nằm "
                  "trong confusion-test.json và bản du-lieu-dien-docx.docx.")
        for filename, title in (("BoxPR_curve.png", "Precision–Recall"), ("BoxF1_curve.png", "F1 theo confidence")):
            path = run / "evaluation_test" / filename
            if path.exists(): image(path, f"{name}: {title}.")
        analysis = item["analysis"]
        bench = analysis["benchmark"]
        paragraph(f"Benchmark predict: mean {bench['meanMs']:.2f} ms, median {bench['medianMs']:.2f} ms, p95 {bench['p95Ms']:.2f} ms; nghịch đảo mean {bench['fps']:.2f} ảnh/s. Số tham số {analysis['parameters']:,}; best.pt {analysis['weightsMB']:.2f} MiB.")
        paragraph(f"Thời điểm benchmark UTC: {bench.get('measuredAt', 'chưa ghi')}; "
                  f"nguồn AC đầu/cuối: {bench.get('acPowerStart', 'chưa ghi')} / {bench.get('acPowerEnd', 'chưa ghi')}. "
                  "True=cắm sạc, False=chạy pin. Nguồn điện, tải nền và nhiệt độ có thể ảnh hưởng tốc độ; "
                  "không diễn giải chênh lệch thời gian là khác biệt kiến trúc nếu điều kiện nguồn điện khác nhau.")
        if bench.get("gpuTelemetryEnd"):
            paragraph("Trạng thái GPU sau phép đo (đọc nvidia-smi, ngoài khoảng bấm giờ): " +
                      json.dumps(bench["gpuTelemetryEnd"], ensure_ascii=False) +
                      ". Xung và giới hạn công suất của laptop có thể làm tốc độ khác khi đổi chế độ nguồn.")
        heading(f"Phân tích lỗi {name} tại confidence=0.35", 3)
        table(["Lớp", "TP", "FP", "FN", "Precision", "Recall"], [[cls, str(counts["tp"]), str(counts["fp"]), str(counts["fn"]), percent(counts["precision"]), percent(counts["recall"])] for cls, counts in analysis["perClass"].items()])
        paragraph(f"Có {analysis['imagesWithErrors']}/{analysis['images']} ảnh test chứa ít nhất một FP hoặc FN tại điểm vận hành cố định. Ghép hộp cùng lớp một-một theo confidence giảm dần, IoU>=0.5. Lỗi nhầm lớp có thể tạo cả FP lớp dự đoán và FN lớp thật. Quy tắc này khác ma trận nhầm lẫn mặc định của Ultralytics; không cộng trộn hai bảng. Các hình sau chọn theo số lỗi tuyệt đối lớn nhất, vì vậy thiên về ảnh đông đầu, không đại diện trung bình tập test.")
        for row in analysis["worstCases"][:3]:
            image(run / "error-analysis" / row["preview"], f"{row['image']}: trái ground truth, phải dự đoán; {row['errors']} hộp thừa hoặc bỏ sót. Xanh=có mũ, đỏ=không mũ.")
    heading("3.3. So sánh hai mô hình", 2)
    image(output / "comparison.png", "So sánh test và tốc độ đo trên cùng GPU, cùng phương pháp; xem trạng thái nguồn điện của từng phép đo.")
    best_accuracy = max(models, key=lambda item: item["splits"]["test"]["metrics"]["map5095"])
    fastest = min(models, key=lambda item: item["analysis"]["benchmark"]["meanMs"])
    paragraph(f"Trong hai lượt đo này, {best_accuracy['splits']['test']['model']} có mAP@50–95 test cao hơn; {fastest['splits']['test']['model']} có mean predict latency thấp hơn. Đây là so sánh mô tả tại một seed và một cấu hình, không phải kiểm định khác biệt có ý nghĩa thống kê. Lựa chọn triển khai cần cân nhắc riêng recall đầu không mũ, FP và độ trễ trên cảnh camera thực.")
    heading("3.4. Giới hạn và hướng cải thiện", 2)
    paragraph("Dữ liệu mất cân bằng mạnh về số đầu không mũ và đầu có mũ. Cần xem AP từng lớp và ảnh lỗi thay vì chỉ mAP tổng. Đầu nhỏ, chồng lấn, che khuất, nhòe chuyển động và điều kiện ánh sáng khác dataset là các giả thuyết lỗi cần kiểm tra bằng ảnh cụ thể; phép đếm FP/FN không tự chứng minh nguyên nhân. Thí nghiệm hiện chưa gán thuộc tính small/occluded cho từng lỗi nên không báo tỷ lệ nguyên nhân khi chưa đo. Các ảnh gần trùng và quan hệ cùng cảnh giữa tập có thể còn, ảnh hưởng ước lượng tổng quát.")
    paragraph("Chưa có nhiều seed, tìm kiếm siêu tham số hoặc ablation; không dùng test để tiếp tục tối ưu sau khi xem số liệu. Bước tiếp theo là đánh giá trên tập hiện trường độc lập, thu thập ảnh khó, rà soát nhãn, thử tăng độ phân giải và cân bằng lớp trên train, rồi xác nhận trên một tập test mới. Bộ phát hiện không xác nhận danh tính, không nhận biết người duy nhất và không phải căn cứ duy nhất cho quyết định an toàn.")
    heading("4. Tích hợp và tái lập")
    paragraph("Backend chỉ nạp best.pt đã được đăng ký với manifest SHA256, đúng hai lớp SHWD. Giao diện hiển thị camera/ảnh/video, hộp dự đoán và số vùng đầu có/không mũ theo khung hình. Kết quả train/val/test tự nạp từ /api/experiments; có đường cong, ma trận nhầm lẫn, ảnh lỗi và bảng so sánh. Tệp nhập thủ công của người dùng được giữ riêng trong trình duyệt. Dừng camera sẽ giải phóng track; không lưu ảnh camera lên ổ đĩa trong luồng nhận diện mặc định.")
    paragraph("Thiết bị suy luận ứng dụng được chọn riêng với thiết bị thực nghiệm: start.ps1 -InferenceDevice cpu "
              "cho phép dùng CPU khi GPU đang huấn luyện hoặc phản hồi chậm; giao diện camera ghi rõ CPU. "
              "Mặc định auto, hoặc chọn GPU 0 bằng -InferenceDevice 0. Không dùng số ms của ứng dụng chạy CPU "
              "thay cho benchmark GPU và không diễn giải FPS suy luận GPU là FPS toàn bộ chương trình.")
    paragraph("Lệnh chạy lại: .\\train_models.ps1 -Epochs 100 -Batch 8 -IncludeTest. Chọn RunPrefix mới để giữ lịch sử; muốn tiếp tục lượt bị gián đoạn dùng scripts/full_workflow.py --prefix <prefix> với cùng tham số gốc. Kiểm tra runs/workflow.json và docs/full-workflow.log khi có lỗi. Cần giữ máy hoạt động và đủ dung lượng; trình chạy tự dừng chuỗi khi một bước thất bại.")
    paragraph("Các bằng chứng gốc: docs/dataset-audit.json; runs/<run>/args.yaml, shwd-run.json, results.csv, weights/best.pt; metrics-train.json, metrics-val.json, metrics-test.json; evaluation_test/; error-analysis/predictions.json, summary.json; backend/models/<model>/best.json. Tệp CSV tổng hợp đặt trong runs/reports/comparison.csv. Nội dung DOCX phân công ban đầu được giữ nguyên.")
    heading("Tài liệu tham khảo")
    for text in (
        "[1] Ultralytics. YOLOv8 documentation. https://docs.ultralytics.com/models/yolov8/.",
        "[2] Ultralytics. YOLO11 documentation; YAML v8/yolov8.yaml và 11/yolo11.yaml trong thư viện cài tại máy. https://docs.ultralytics.com/models/yolo11/.",
        "[3] Ultralytics. Model Validation. https://docs.ultralytics.com/modes/val/.",
        "[4] njvisionpower. Safety Helmet Wearing Dataset. https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset. Bản dữ liệu thực nghiệm là bản YOLO đã được nhóm chuẩn bị và bàn giao, không mặc định giống số lượng của kho gốc.",
    ): paragraph(text)
    (output / "report-blocks.json").write_text(json.dumps(blocks, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = []
    for block in blocks:
        kind = block["kind"]
        if kind == "heading": markdown.append("#" * block["level"] + " " + block["text"])
        elif kind == "paragraph": markdown.append(block["text"])
        elif kind == "image": markdown.append(f"![{block['caption']}]({Path(block['path']).as_posix()})")
        else:
            markdown.append("\n".join(["| " + " | ".join(block["headers"]) + " |", "| " + " | ".join("---" for _ in block["headers"]) + " |", *["| " + " | ".join(row) + " |" for row in block["rows"]]]))
    (output / "bao-cao-thuc-nghiem.md").write_text("\n\n".join(markdown), encoding="utf-8")
    dependencies = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node"
    module_path = ROOT / "scripts/report/node_modules"
    if not module_path.is_dir(): module_path = dependencies / "node_modules"
    env = {**os.environ, "NODE_PATH": str(module_path)}
    node = shutil.which("node") or str(dependencies / "bin/node.exe")
    subprocess.run([node, str(ROOT / "scripts/report_docx.cjs"), str(output / "report-blocks.json"),
                    str(output / "bao-cao-thuc-nghiem.docx")], env=env, check=True)
    from report_template import template_blocks, write_markdown
    mapped = template_blocks(ROOT, models, blocks)
    mapped_json = output / "template-blocks.json"
    mapped_json.write_text(json.dumps(mapped, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(output / "du-lieu-dien-docx.md", mapped)
    subprocess.run([node, str(ROOT / "scripts/report_docx.cjs"), str(mapped_json),
                    str(output / "du-lieu-dien-docx.docx")], env=env, check=True)
    print(f"Reports: {output}")


if __name__ == "__main__":
    main()
