/* Export actual classifier/regression evidence without converting it into detector mAP. */
const fs = require('node:fs');
const path = require('node:path');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  HeadingLevel, WidthType } = require('docx');
const root = path.resolve(__dirname, '..');
const read = p => fs.existsSync(path.join(root, p)) ? JSON.parse(fs.readFileSync(path.join(root, p), 'utf8')) : null;
const metrics = read('runs/supervised_head_v6_20261022/metrics.json');
const regression = read('runs/head_cascade_regression_v6_20261022/summary.json');
const stages = [
  ['Ban đầu', 'supervised_head_v6_20261022'],
  ['Ưu tiên mẫu mũ thường', 'supervised_head_refined_v6_20261022'],
  ['Tăng cường màu (train)', 'supervised_head_colour_v6_20261022'],
].map(([label, folder]) => ({label, folder, metrics:read(`runs/${folder}/metrics.json`),
  candidates:read(`runs/${folder}/candidates.json`)}));
const colourRegression = read('runs/head_cascade_colour_v6_20261022/summary.json');
const wholeImageValidation = read('runs/head_full_val_v6_20261022/summary.json')
  || read('runs/head_full_val_epoch5_v6_20261022/summary.json');
const finalRegression = read('runs/head_cascade_final_v6_20261022/summary.json');
const v8FinalProbe = read('runs/head_nc1_v8_final_probe_20261022/summary.json');
const completion = read('runs/head_research_completion_v6_20261022/summary.json');
const wholeImageTest = read('runs/head_full_test_v6_20261022/summary.json');
const training = read('runs/head_localization_v6_20261022/progress.json');
const proof = read('docs/model-quality/supervised-head-20261022/gemini-proof.json');
const pct = x => Number.isFinite(x) ? `${(100*x).toFixed(2)}%` : 'Chưa đo';
const rows = [['Thử nghiệm / tập vùng cắt', 'Thu hồi mũ thật', 'Nhận nhầm không mũ thành mũ', 'Số vùng đầu']];
for (const stage of stages) {
  if (!stage.metrics) continue;
  for (const [scope, key] of [['Val', 'val_metrics'], ['Test', 'test_metrics']]) {
    const m = stage.metrics[key];
    rows.push([`${stage.label} / ${scope}`, pct(m?.hardhat_recall), pct(m?.nonhardhat_far), m ? String(m.total) : 'Chưa đo']);
  }
}
const incidentRows = [['Mô hình / luồng', 'Đầu khớp nhãn đúng', 'Mũ bảo hộ báo sai', 'Khung thừa / nền']];
for (const [phase, label] of [['before_baseline', 'Trước'], ['after_head_cascade', 'Ban đầu, bộ dò cũ'], ['head_detectors_nc1', 'Ban đầu, bộ dò đầu']]) {
  for (const model of ['yolov8', 'yolo11']) {
    const m = regression?.[phase]?.[model]?.matching;
    if (m) incidentRows.push([`${model} / ${label}`, `${m.matched_correct_labels}/${m.gt_count}`,
      String(m.false_hardhat_count), String(m.unmatched_count)]);
  }
}
for (const model of ['yolov8', 'yolo11']) {
  const m = finalRegression?.head_detectors_nc1?.[model]?.matching;
  if (m) incidentRows.push([`${model} / Bộ dò đầu hoàn tất`, `${m.matched_correct_labels}/${m.gt_count}`,
    String(m.false_hardhat_count), String(m.unmatched_count)]);
}
for (const [mode, result] of Object.entries(v8FinalProbe?.results ?? {})) {
  const m = result.matching;
  if (m) incidentRows.push([`yolov8 / 12 epoch, ${mode}`, `${m.matched_correct_labels}/${m.gt_count}`,
    String(m.false_hardhat_count), String(m.unmatched_count)]);
}
const localizationRows = [['Luồng toàn ảnh / mô hình', 'Thu hồi vùng đầu', 'Precision vùng đầu', 'Khung mũ sai']];
for (const [model, data] of Object.entries(wholeImageValidation?.models ?? {})) {
  for (const [phase, label] of [['baseline', 'Gốc'], ['new_nc1_cascade', 'Bộ dò đầu mới']]) {
    const m = data[phase]?.totals;
    if (m) localizationRows.push([`${model} / ${label}`, pct(m.loc_recall), pct(m.loc_precision), String(m.total_false_hardhat)]);
  }
}
const classificationRows = [['Tập / luồng / mô hình', 'Lớp', 'Precision', 'Recall', 'F1', 'TP / FP / FN']];
for (const [split, snapshot] of [['Val', wholeImageValidation], ['Test', wholeImageTest]]) {
  for (const [model, data] of Object.entries(snapshot?.models ?? {})) {
    for (const [phase, label] of [['baseline', 'Gốc'], ['new_nc1_cascade', 'Bộ dò đầu']]) {
      const m = data[phase]?.totals;
      if (!m) continue;
      for (const [classId, className] of [[0, 'Mũ bảo hộ'], [1, 'Không mũ bảo hộ']]) {
        classificationRows.push([`${split} / ${model} / ${label}`, className,
          pct(m[`p_${classId}`]), pct(m[`r_${classId}`]), pct(m[`f1_${classId}`]),
          `${m[`tp_${classId}`]} / ${m[`fp_${classId}`]} / ${m[`fn_${classId}`]}`]);
      }
    }
  }
}
for (const [phase, label] of [['after_head_cascade', 'Tăng cường màu, bộ dò cũ'], ['head_detectors_nc1', 'Tăng cường màu, bộ dò đầu']]) {
  for (const model of ['yolov8', 'yolo11']) {
    const m = colourRegression?.[phase]?.[model]?.matching;
    if (m) incidentRows.push([`${model} / ${label}`, `${m.matched_correct_labels}/${m.gt_count}`,
      String(m.false_hardhat_count), String(m.unmatched_count)]);
  }
}
const sections = [
  ['Mục tiêu và phạm vi', 'Giảm nhầm mũ thường, mũ vải và vật che đầu thành mũ bảo hộ công trường; giảm bỏ sót vùng đầu. Giao diện chỉ có hai nhãn mũ bảo hộ và không mũ bảo hộ. Chưa xác lập khả năng nhận đúng mọi loại vật che hoặc mọi bối cảnh.'],
  ['Phương pháp bổ sung', 'Giữ YOLOv8 và YOLO11 làm hai mô hình chính. Thử học bộ phân loại logistic có giám sát trên đặc trưng CLIP ViT-B/32 đóng băng. Bộ dò vùng đầu được huấn luyện với single_cls=True từ trọng số tiền huấn luyện chung; đây là cấu hình cải tiến riêng, không thay phép đo YOLO hai lớp. Khung mũ/đầu gốc chưa đồng nhất hoàn toàn nên cần tiếp tục kiểm tra.'],
  ['Dữ liệu và tính độc lập', 'Bộ gốc giữ 9.000 ảnh: 6.300 train, 1.350 validation, 1.350 test. Vùng cắt kế thừa tập của ảnh nguồn; tối đa hai vùng mỗi lớp mỗi ảnh trước khi lấy mẫu cân bằng. Ngưỡng bộ phân loại chọn trên validation. Các số đo vùng cắt không phải mAP phát hiện hay độ chính xác camera. Trọng số YOLO cũ đã nhìn thấy một phần ảnh chuyển tập nên đối chiếu của chúng trên v6 chỉ là chẩn đoán.'],
  ['Ảnh lỗi người dùng', 'Ảnh mũ vải gồm năm vùng đầu được giữ ngoài train/validation/test; chỉ là ca hồi quy phát triển đã được quan sát. Nhãn vùng đầu do AI kiểm tra, chưa được người độc lập duyệt. Không được trình bày kết quả ảnh này như kết quả test độc lập.'],
  ['Kết quả chưa đạt ở bước đầu', 'Bộ phân loại ban đầu đạt kết quả tốt hơn trên các vùng cắt nhưng vẫn nhận nhầm mũ vải màu ở ảnh lỗi. Tăng độ phủ vùng đầu chưa đồng nghĩa phân biệt đúng loại mũ. Thử nghiệm tiếp theo ưu tiên bảy vùng mũ thường từ sáu ảnh train ở công trường và thêm biến thể màu chỉ trong train. Đây không phải ảnh thật mới và không làm thay đổi tổng 9.000 ảnh.'],
  ['Thăm dò bộ dò YOLOv8 sau 12 epoch', v8FinalProbe ? Object.entries(v8FinalProbe.results ?? {}).map(([mode, result]) => {
    const m = result.matching;
    return `${mode}: ${m.detection_count} khung; ${m.matched_correct_labels}/${m.gt_count} đầu khớp nhãn đúng; ${m.false_hardhat_count} mũ bảo hộ báo sai; ${m.unmatched_count} khung thừa.`;
  }).join(' ') + ' Đây là phép đo phát triển của YOLOv8, không phải nghiệm thu hai mô hình. Giữ nguyên camera vì chưa có bằng chứng cải thiện toàn luồng.' : 'Chưa có phép đo sau huấn luyện của riêng YOLOv8.'],
  ['Cách đọc các lần đo', 'Giảm tỷ lệ chấp nhận nhầm phải đọc cùng độ thu hồi mũ thật: từ chối nhiều hơn có thể làm bỏ sót mũ thật. Test vùng cắt được đối chiếu qua nhiều biến thể nên không còn là một lần kiểm tra kín hoàn toàn mới. Việc chọn ngưỡng dùng validation, không dùng nhãn ảnh lỗi. Đánh giá toàn ảnh báo riêng tỷ lệ tìm đầu, phân loại, khung thừa và bỏ sót; không suy diễn thành mAP hay FPS camera.'],
  ['Kiểm tra toàn ảnh với bộ dò đầu', wholeImageValidation ? `Tập ${wholeImageValidation.dataset.split}, ${wholeImageValidation.dataset.cohort_size} ảnh; đối chiếu cùng ảnh và ngưỡng với mô hình đang phục vụ. Checkpoint: ${Object.values(wholeImageValidation.models).map(m=>m.nc1_checkpoint).join('; ')}. Kết quả checkpoint giữa lượt không thay kết quả sau huấn luyện. Xem bảng định vị và tệp JSON/CSV gốc để tách Precision/Recall từng lớp, ma trận nhầm lẫn và độ trễ ảnh tĩnh.` : 'Chưa có kết quả toàn ảnh với bộ dò đầu tại lúc xuất báo cáo.'],
  ['Test toàn ảnh', wholeImageTest ? `Đã đo trên ${wholeImageTest.dataset.cohort_size} ảnh ${wholeImageTest.dataset.split}; ngưỡng và trọng số được cố định trước lượt đo. Xem bảng từng lớp. Chưa đo FPS camera vật lý.` : 'Chưa chạy test toàn ảnh của luồng mới. Chỉ chạy khi cả hai mô hình vượt qua đối chiếu validation và ca hồi quy phát triển; kết quả test vùng cắt không thay cho phép đo này.'],
  ['Nghiệm thu sau huấn luyện', completion ? `Trạng thái quy trình: ${completion.state ?? 'chưa rõ'}. Chi tiết các điều kiện kiểm tra và lý do có trong runs/head_research_completion_v6_20261022/summary.json. Không tự thay mô hình camera. Điều kiện không đạt thì giữ nguyên kết quả từ chối và không chạy test để dò chỉnh ngưỡng.` : 'Chưa hoàn tất nghiệm thu hai mô hình. Cần đo lại sau khi cả hai lượt huấn luyện kết thúc, kiểm tra ảnh lỗi và tập validation trước khi chạy test toàn ảnh.'],
  ['Thực thi Gemini và kiểm tra độc lập', `Các worker Claude CLI được cấu hình ag/gemini-3.8-flash-high, effort max; tổng ${proof?.reduce((n,w)=>n+w.edits,0) ?? 0} thao tác Edit đã ghi nhận. Có ${proof?.filter(w=>w.resultIsError).length ?? 0} phiên kết thúc với lỗi; mã thực tế được giữ, kiểm tra và sửa tiếp độc lập. Kiểm thử phần mềm không chứng minh chất lượng nhận diện; xem log và số đo thật kèm theo.`],
  ['Tiến độ bộ dò vùng đầu', training ? `${training.state}; ${training.model ?? ''}; epoch ${training.epoch ?? '—'}/${training.total ?? '—'}. Đây là ảnh chụp trạng thái tại lúc xuất báo cáo.` : 'Chưa có kết quả huấn luyện bộ dò vùng đầu tại lúc xuất báo cáo.'],
  ['Đối chiếu DOCX gốc', 'Bổ sung phương pháp ở 2.4, huấn luyện ở 2.5 và thực nghiệm đối chứng ở 2.6. Chương 3 tách kết quả YOLO gốc, bộ phân loại vùng cắt và toàn bộ luồng cải tiến. FPS ảnh tĩnh không thay FPS camera. Chưa có bằng chứng đạt điều kiện nghiệm thu thì chưa thay mô hình phục vụ.'],
];
const title = 'Báo cáo thử nghiệm cải tiến phân biệt mũ và phát hiện vùng đầu';
const out = path.join(root, 'docs/reports/head-cascade-v6-20261022');
fs.mkdirSync(path.dirname(out), {recursive:true});
fs.writeFileSync(out+'.json', JSON.stringify({generatedAt:new Date().toISOString(),servingActivated:false,
  metrics,stages,regression,colourRegression,finalRegression,v8FinalProbe,wholeImageValidation,wholeImageTest,completion,training,sections},null,2));
const md = `# ${title}\n\n` + sections.map(([t,c])=>`## ${t}\n\n${c}`).join('\n\n') + '\n\n' + [rows,incidentRows,localizationRows,classificationRows].map(table=>table.map((r,i)=>`| ${r.join(' | ')} |`+(i===0?'\n|'+r.map(()=> '---').join('|')+'|':'')).join('\n')).join('\n\n');
fs.writeFileSync(out+'.md', md);
fs.writeFileSync(out+'.csv', '\ufeff'+[...rows,[],...incidentRows,[],...localizationRows,[],...classificationRows].map(r=>r.map(v=>`"${v.replaceAll('"','""')}"`).join(',')).join('\n'));
const para = text => new Paragraph({children:[new TextRun({text})]});
const table = data => new Table({width:{size:100,type:WidthType.PERCENTAGE},rows:data.map((row,i)=>new TableRow({children:row.map(text=>new TableCell({children:[new Paragraph({children:[new TextRun({text,bold:i===0,size:data[0].length>4 ? 20 : 24})]})]}))}))});
const doc = new Document({styles:{default:{document:{run:{font:'Times New Roman',size:24}}}},sections:[{properties:{page:{size:{width:11906,height:16838},margin:{top:1000,bottom:1000,left:1100,right:1100}}},children:[new Paragraph({text:title,heading:HeadingLevel.TITLE}),...sections.flatMap(([text,body])=>[new Paragraph({text,heading:HeadingLevel.HEADING_1}),para(body)]),new Paragraph({text:'Số đo vùng cắt',heading:HeadingLevel.HEADING_1}),table(rows),new Paragraph({text:'Ca hồi quy mũ vải',heading:HeadingLevel.HEADING_1}),table(incidentRows),new Paragraph({text:'Định vị toàn ảnh trên validation',heading:HeadingLevel.HEADING_1}),table(localizationRows),new Paragraph({text:'Phân loại từng lớp trên toàn ảnh',heading:HeadingLevel.HEADING_1}),table(classificationRows)]}]});
Packer.toBuffer(doc).then(buffer=>{fs.writeFileSync(out+'.docx',buffer); console.log(out);}).catch(err=>{console.error(err.message);process.exitCode=1;});
