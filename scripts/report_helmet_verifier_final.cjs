const fs = require('fs');
const path = require('path');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, AlignmentType, HeadingLevel, PageNumber, Footer } = require('docx');

const fNum = (v, d = 4) => (typeof v === 'number' && Number.isFinite(v)) ? (Number.isInteger(v) ? v : Number(v.toFixed(d))) : (v !== undefined && v !== null && Number.isFinite(Number(v)) ? Number(v) : (v ?? 'n/a'));
const fDen = (v) => (v === undefined || v === null || Number(v) === 0 || !Number.isFinite(Number(v))) ? 'n/a' : Number(v);
const fPct = (n, d) => (!d || Number(d) === 0 || !Number.isFinite(Number(n) / Number(d))) ? 'n/a' : (Number(n) / Number(d) * 100).toFixed(2) + '%';

function mkTable(headers, rows, widths) {
  const c = (t, w, b) => new TableCell({ width: { size: w, type: WidthType.DXA }, children: [new Paragraph({ children: [new TextRun({ text: String(t ?? ''), bold: !!b, font: 'Arial', size: 20 })] })] });
  return new Table({ width: { size: 9638, type: WidthType.DXA }, columnWidths: widths, rows: [
    new TableRow({ children: headers.map((h, i) => c(h, widths[i], true)) }),
    ...rows.map(r => new TableRow({ children: r.map((cell, i) => c(cell, widths[i], false)) }))
  ]});
}
const toMdTable = (h, rows) => `| ${h.join(' | ')} |\n| ${h.map(() => '---').join(' | ')} |\n` + rows.map(r => `| ${r.join(' | ')} |`).join('\n') + '\n';

async function main() {
  const rootDir = path.resolve(__dirname, '..');
  const jsonPath = path.join(rootDir, 'docs', 'model-quality', 'helmet-verifier-final', 'acceptance-summary.json');
  const outDir = path.dirname(jsonPath);
  fs.mkdirSync(outDir, { recursive: true });
  const d = JSON.parse(fs.readFileSync(jsonPath, 'utf8'));

  const p0 = d.pipeline?.[0] || {}, p8 = d.pipeline?.[1] || {}, p11 = d.yolo11_pipeline || {};
  const m8 = p8.metrics || {}, m11 = p11.metrics || {};
  const raw8 = d.raw_yolov8_finetune || {}, raw11 = d.raw_yolo11_finetune || {};
  const r8 = p8.regression || {}, r11 = p11.regression || {};
  const v8Acc = p0.regression?.overall_summary?.total_verifier_accepted_hats ?? 'n/a';
  const v = d.verification || {}, act = d.activation || {};
  const btPassedCount = v.backend_tests?.passed_count ?? v.backend_tests?.count ?? v.backend_tests?.passed_cases ?? (typeof v.backend_tests?.passed === 'number' ? v.backend_tests?.passed : null);
  const btLabel = v.backend_tests?.passed ? (btPassedCount !== null ? `PASSED (${btPassedCount})` : `PASSED (${v.backend_tests?.passed})`) : 'FAILED';

  const reusable = `Báo cáo đánh giá hệ thống xác thực mũ bảo hộ (ngày: ${d.date || 'n/a'}, phạm vi: ${d.scope || 'n/a'}). Bộ lọc CLIP phân tầng sau YOLO xếp các trường hợp bị từ chối vào class 2 (uncertain) thay vì no_helmet, sử dụng chênh lệch độ tương đồng cosine thay vì xác suất probability. Trên tập kiểm thử crop SHWD, verifier giữ lại ${d.test?.hat?.accepted ?? 'n/a'}/${d.test?.hat?.count ?? 'n/a'} crop mũ bảo hộ (${fPct(d.test?.hat?.accepted, d.test?.hat?.count)}). Đánh giá pipeline ảnh đầy đủ ghi nhận tỷ lệ giữ lại mũ khớp đạt ${m8.retained_matched_true_hats ?? 'n/a'}/${m8.matched_raw_true_hats ?? 'n/a'} (${fPct(m8.retained_matched_true_hats, m8.matched_raw_true_hats)}) với YOLOv8 và ${m11.retained_matched_true_hats ?? 'n/a'}/${m11.matched_raw_true_hats ?? 'n/a'} (${fPct(m11.retained_matched_true_hats, m11.matched_raw_true_hats)}) với YOLO11. Kiểm thử hồi quy ghi nhận ${r8.overall_summary?.overall_cases_matching_expected ?? 'n/a'}/${r8.overall_summary?.total_cases ?? 'n/a'} ca khớp (${r8.overall_summary?.total_verifier_accepted_hats ?? 'n/a'} mũ lọt) ở YOLOv8 và ${r11.overall_summary?.overall_cases_matching_expected ?? 'n/a'}/${r11.overall_summary?.total_cases ?? 'n/a'} ca khớp (${r11.overall_summary?.total_verifier_accepted_hats ?? 'n/a'} mũ lọt) ở YOLO11. Hệ thống không cam kết giải quyết 100% mọi vật thể che đầu và chấp nhận suy giảm độ nhạy nhất định.`;

  const sections = [
    { title: '1. Vấn đề nhận diện và Đặt mục tiêu', text: 'Qua quan sát thực nghiệm, một số vật thể che đầu như quyển vở và vải che đầu có thể bị detector YOLO nhận diện nhầm thành mũ bảo hộ lao động (helmet/hat), tiềm ẩn rủi ro trong giám sát công trường (đây là các quan sát thực nghiệm, không khẳng định đại diện cho mọi vật thể).' },
    { title: '2. Phương pháp xác thực với CLIP Verifier', text: `Hệ thống tích hợp mô hình thứ ba CLIP verifier phía sau detector YOLO. Khi dự đoán bị loại, nhãn được gán thành class 2 (uncertain) nhằm đảm bảo an toàn thay vì kết luận no_helmet. Quyết định dựa trên chênh lệch độ tương đồng cosine (ngưỡng: ${d.calibration?.threshold ?? 'n/a'}, giao thức: ${d.calibration?.protocol ?? 'n/a'}). Bộ lọc chỉ được hiệu chuẩn trên tập huấn luyện (split: ${d.calibration?.split ?? 'train'}, tổng mẫu: ${d.calibration?.count ?? 'n/a'}, chấp nhận: ${d.calibration?.accepted ?? 'n/a'}), trong đó kiểm tra ban đầu đã định hướng việc mở rộng hiệu chuẩn.` },
    { title: '3. Đánh giá mô hình YOLO cơ sở (Raw YOLO Finetune)', text: `Hiệu năng detector thô trên tập dữ liệu hợp nhất (unified original + supplement dataset). Lưu ý: Kết quả baseline (${d.training?.baseline ?? 'n/a'}) là mốc đối chiếu so với mô hình YOLO11 huấn luyện mới (${d.training?.yolo11 ?? 'n/a'}).`,
      table: { headers: ['Mô hình', 'Precision', 'Recall', 'mAP50', 'mAP50-95', 'Ảnh test', 'Epochs'], widths: [1838, 1300, 1300, 1300, 1300, 1300, 1300], rows: [
        ['YOLOv8', fNum(raw8.final_test?.aggregate?.precision), fNum(raw8.final_test?.aggregate?.recall), fNum(raw8.final_test?.aggregate?.mAP50), fNum(raw8.final_test?.aggregate?.mAP50_95), fNum(raw8.final_test?.counts?.test_image_count), fNum(raw8.provenance?.completed_epochs)],
        ['YOLO11', fNum(raw11.final_test?.aggregate?.precision), fNum(raw11.final_test?.aggregate?.recall), fNum(raw11.final_test?.aggregate?.mAP50), fNum(raw11.final_test?.aggregate?.mAP50_95), fNum(raw11.final_test?.counts?.test_image_count), fNum(raw11.provenance?.completed_epochs)]
      ]}
    },
    { title: '4. Thống kê Crop Verifier trên tập kiểm thử SHWD', text: `Kết quả kiểm thử crop độc lập: Crop mũ bảo hộ (hat) được chấp nhận: ${d.test?.hat?.accepted ?? 'n/a'}/${d.test?.hat?.count ?? 'n/a'} (${fPct(d.test?.hat?.accepted, d.test?.hat?.count)}). Crop đầu trần (person barehead) bị chấp nhận: ${d.test?.person?.accepted ?? 'n/a'}/${d.test?.person?.count ?? 'n/a'} (${fPct(d.test?.person?.accepted, d.test?.person?.count)}). Việc verifier chấp nhận đầu trần được xem là điểm yếu nội tại của bộ lọc crop, không đại diện trực tiếp cho tỷ lệ FP của toàn bộ pipeline trên ảnh đầy đủ.` },
    { title: '5. Đánh giá Pipeline trên ảnh đầy đủ (Full-Image)', text: 'Đánh giá pipeline hoàn chỉnh trên tập mẫu 64 ảnh (sample 64 images, conf 0.35, IoU 0.5 - các hằng số giao thức thực nghiệm cố định, không phải dữ liệu nạp). Thống kê mô hình thô (raw stats) được báo cáo riêng biệt tại Mục 3 và đánh giá tại đây là theo ngưỡng cố định, không phải mAP tích hợp đa ngưỡng.',
      table: { headers: ['Chỉ số đánh giá', 'YOLOv8 Pipeline', 'YOLO11 Pipeline'], widths: [4438, 2600, 2600], rows: [
        ['GT Total', fNum(m8.GT_total), fNum(m11.GT_total)],
        ['Matched Raw Hats (Numerator/GT)', `${fNum(m8.matched_raw_true_hats)} / ${fNum(m8.GT_total)}`, `${fNum(m11.matched_raw_true_hats)} / ${fNum(m11.GT_total)}`],
        ['Raw Recall (Fixed Conf)', fPct(m8.matched_raw_true_hats, m8.GT_total), fPct(m11.matched_raw_true_hats, m11.GT_total)],
        ['Retained Hats (Retained/Matched)', `${fNum(m8.retained_matched_true_hats)} / ${fNum(m8.matched_raw_true_hats)}`, `${fNum(m11.retained_matched_true_hats)} / ${fNum(m11.matched_raw_true_hats)}`],
        ['Verified Recall (Fixed Conf)', fPct(m8.retained_matched_true_hats, m8.GT_total), fPct(m11.retained_matched_true_hats, m11.GT_total)],
        ['Retention Rate', fPct(m8.retained_matched_true_hats, m8.matched_raw_true_hats), fPct(m11.retained_matched_true_hats, m11.matched_raw_true_hats)],
        ['Loss Tiny Region', `${fNum(m8.loss_tinyregion)} (${fPct(m8.loss_tinyregion, m8.matched_raw_true_hats)})`, `${fNum(m11.loss_tinyregion)} (${fPct(m11.loss_tinyregion, m11.matched_raw_true_hats)})`],
        ['Loss Semantic (Rejected)', `${fNum(m8.loss_semantic)} (${fPct(m8.loss_semantic, m8.matched_raw_true_hats)})`, `${fNum(m11.loss_semantic)} (${fPct(m11.loss_semantic, m11.matched_raw_true_hats)})`]
      ]}
    },
    { title: '6. Kiểm thử hồi quy (Regression Testing)', text: 'Đánh giá khả năng phân biệt mũ bảo hộ với các vật thể che đầu phức tạp qua các bộ kiểm thử chuyên biệt.',
      table: { headers: ['Bộ kiểm thử hồi quy', 'YOLOv8 Khớp/Tổng', 'YOLO11 Khớp/Tổng'], widths: [4438, 2600, 2600], rows: [
        ['Overall Summary', `${fNum(r8.overall_summary?.overall_cases_matching_expected)} / ${fNum(r8.overall_summary?.total_cases)}`, `${fNum(r11.overall_summary?.overall_cases_matching_expected)} / ${fNum(r11.overall_summary?.total_cases)}`],
        ['Real Construction', `${fNum(r8.category_summaries?.real_construction?.cases_matching_expected)} / ${fNum(r8.category_summaries?.real_construction?.num_cases)}`, `${fNum(r11.category_summaries?.real_construction?.cases_matching_expected)} / ${fNum(r11.category_summaries?.real_construction?.num_cases)}`],
        ['Synthetic Construction', `${fNum(r8.category_summaries?.synthetic_construction?.cases_matching_expected)} / ${fNum(r8.category_summaries?.synthetic_construction?.num_cases)}`, `${fNum(r11.category_summaries?.synthetic_construction?.cases_matching_expected)} / ${fNum(r11.category_summaries?.synthetic_construction?.num_cases)}`],
        ['User Regression Cases', `${fNum(r8.category_summaries?.user_regression?.cases_matching_expected)} / ${fNum(r8.category_summaries?.user_regression?.num_cases)}`, `${fNum(r11.category_summaries?.user_regression?.cases_matching_expected)} / ${fNum(r11.category_summaries?.user_regression?.num_cases)}`],
        ['Verifier Accepted Hats (Tồn dư)', fNum(r8.overall_summary?.total_verifier_accepted_hats), fNum(r11.overall_summary?.total_verifier_accepted_hats)]
      ]}
    },
    { title: '7. Trạng thái xác minh hệ thống & Giới hạn', text: [
      `Trạng thái xác minh hệ thống: Backend tests=${btLabel}, Frontend build=${v.frontend_build ?? 'n/a'}, Browser=${v.browser ?? 'n/a'}, Live API=${v.live_api ?? 'n/a'}, Setup=${v.setup ?? 'n/a'}. Kích hoạt mô hình: YOLOv8=${act.yolov8 ?? 'n/a'}, YOLO11=${act.yolo11 ?? 'n/a'}, CLIP=${act.clip ?? 'n/a'}.`,
      `Giới hạn kỹ thuật và đo lường thực tế: Hệ thống chưa được kiểm chứng trực tiếp trên camera vật lý ngoài hiện trường (physical camera unverified). Trên mô hình đối chứng YOLOv8 BAN DAU + CLIP (not current fine-tuned), verifier còn để lọt ${v8Acc} trường hợp mũ nhận nhầm (hạn chế đo lường tồn dư từ baseline ban đầu, tách biệt với các chỉ số hiện tại, không giả định luôn bằng 0). Không cam kết giải quyết 100% mọi vật thể che đầu và chấp nhận tổn thất độ nhạy. Hạn chế bổ sung: ${(d.limitations || []).join('; ') || 'n/a'}. DOCX gốc SHA256: ${d.original_docx_sha256 ?? 'n/a'}.`
    ]}
  ];

  let md = `# BÁO CÁO ĐÁNH GIÁ CUỐI CÙNG: HELMET VERIFIER PIPELINE\n\n> ${reusable}\n\n`;
  for (const s of sections) {
    md += `## ${s.title}\n\n${Array.isArray(s.text) ? s.text.join('\n\n') : s.text}\n\n`;
    if (s.table) md += toMdTable(s.table.headers, s.table.rows) + '\n';
  }
  fs.writeFileSync(path.join(outDir, 'report.md'), md, 'utf8');

  const docChildren = [
    new Paragraph({ text: 'BÁO CÁO ĐÁNH GIÁ CUỐI CÙNG: HELMET VERIFIER PIPELINE', heading: HeadingLevel.TITLE, spacing: { after: 200 } }),
    new Paragraph({ children: [new TextRun({ text: reusable, italic: true, font: 'Arial', size: 21 })], spacing: { after: 200 } })
  ];
  for (const s of sections) {
    docChildren.push(new Paragraph({ text: s.title, heading: HeadingLevel.HEADING_1, spacing: { before: 240, after: 120 } }));
    const paras = Array.isArray(s.text) ? s.text : [s.text];
    paras.forEach(t => docChildren.push(new Paragraph({ children: [new TextRun({ text: t, font: 'Arial', size: 22 })], spacing: { after: 120 } })));
    if (s.table) {
      docChildren.push(mkTable(s.table.headers, s.table.rows, s.table.widths));
      docChildren.push(new Paragraph({ text: '', spacing: { after: 120 } }));
    }
  }

  const doc = new Document({
    styles: {
      default: {
        document: { run: { font: 'Arial', size: 22 } },
        heading1: { run: { font: 'Arial', size: 28, bold: true, color: '000000' } },
        title: { run: { font: 'Arial', size: 32, bold: true, color: '000000' } }
      },
      paragraphStyles: [
        {
          id: 'Heading1',
          name: 'Heading 1',
          basedOn: 'Normal',
          next: 'Normal',
          quickFormat: true,
          run: { font: 'Arial', size: 28, bold: true, color: '000000' }
        },
        {
          id: 'Title',
          name: 'Title',
          basedOn: 'Normal',
          next: 'Normal',
          quickFormat: true,
          run: { font: 'Arial', size: 32, bold: true, color: '000000' }
        }
      ]
    },
    sections: [{
      properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, right: 1134, bottom: 1134, left: 1134 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: 'Trang ', font: 'Arial', size: 18 }), new TextRun({ children: [PageNumber.CURRENT], font: 'Arial', size: 18 })] })] }) },
      children: docChildren
    }]
  });
  fs.writeFileSync(path.join(outDir, 'report.docx'), await Packer.toBuffer(doc));

  const csvRows = [
    ['scope', 'model', 'metric', 'value', 'numerator', 'denominator'],
    ['raw_finetune', 'yolov8', 'precision', fNum(raw8.final_test?.aggregate?.precision), 'n/a', 'n/a'],
    ['raw_finetune', 'yolov8', 'recall', fNum(raw8.final_test?.aggregate?.recall), 'n/a', 'n/a'],
    ['raw_finetune', 'yolov8', 'mAP50', fNum(raw8.final_test?.aggregate?.mAP50), 'n/a', 'n/a'],
    ['raw_finetune', 'yolov8', 'mAP50_95', fNum(raw8.final_test?.aggregate?.mAP50_95), 'n/a', 'n/a'],
    ['raw_finetune', 'yolo11', 'precision', fNum(raw11.final_test?.aggregate?.precision), 'n/a', 'n/a'],
    ['raw_finetune', 'yolo11', 'recall', fNum(raw11.final_test?.aggregate?.recall), 'n/a', 'n/a'],
    ['raw_finetune', 'yolo11', 'mAP50', fNum(raw11.final_test?.aggregate?.mAP50), 'n/a', 'n/a'],
    ['raw_finetune', 'yolo11', 'mAP50_95', fNum(raw11.final_test?.aggregate?.mAP50_95), 'n/a', 'n/a'],
    ['pipeline_full_image', 'yolov8', 'raw_fixed_conf_recall', fNum(m8.raw_fixed_conf_recall), fNum(m8.matched_raw_true_hats), fDen(m8.GT_total)],
    ['pipeline_full_image', 'yolov8', 'verified_fixed_conf_recall', fNum(m8.verified_fixed_conf_recall), fNum(m8.retained_matched_true_hats), fDen(m8.GT_total)],
    ['pipeline_full_image', 'yolov8', 'retained_fraction', fNum(m8.retained_fraction), fNum(m8.retained_matched_true_hats), fDen(m8.matched_raw_true_hats)],
    ['pipeline_full_image', 'yolov8', 'loss_tinyregion', fNum(m8.loss_tinyregion), fNum(m8.loss_tinyregion), fDen(m8.matched_raw_true_hats)],
    ['pipeline_full_image', 'yolov8', 'loss_semantic', fNum(m8.loss_semantic), fNum(m8.loss_semantic), fDen(m8.matched_raw_true_hats)],
    ['pipeline_full_image', 'yolo11', 'raw_fixed_conf_recall', fNum(m11.raw_fixed_conf_recall), fNum(m11.matched_raw_true_hats), fDen(m11.GT_total)],
    ['pipeline_full_image', 'yolo11', 'verified_fixed_conf_recall', fNum(m11.verified_fixed_conf_recall), fNum(m11.retained_matched_true_hats), fDen(m11.GT_total)],
    ['pipeline_full_image', 'yolo11', 'retained_fraction', fNum(m11.retained_fraction), fNum(m11.retained_matched_true_hats), fDen(m11.matched_raw_true_hats)],
    ['pipeline_full_image', 'yolo11', 'loss_tinyregion', fNum(m11.loss_tinyregion), fNum(m11.loss_tinyregion), fDen(m11.matched_raw_true_hats)],
    ['pipeline_full_image', 'yolo11', 'loss_semantic', fNum(m11.loss_semantic), fNum(m11.loss_semantic), fDen(m11.matched_raw_true_hats)],
    ['original_shwd_test', 'crop_verifier', 'hat_acceptance', fNum(d.test?.hat?.accepted_fraction), fNum(d.test?.hat?.accepted), fDen(d.test?.hat?.count)],
    ['original_shwd_test', 'crop_verifier', 'person_acceptance', fNum(d.test?.person?.accepted_fraction), fNum(d.test?.person?.accepted), fDen(d.test?.person?.count)]
  ];
  fs.writeFileSync(path.join(outDir, 'metrics.csv'), csvRows.map(r => r.join(',')).join('\n') + '\n', 'utf8');
  console.log('Report generated successfully in', outDir);
}

main().catch(err => { console.error('Error generating report:', err); process.exit(1); });
