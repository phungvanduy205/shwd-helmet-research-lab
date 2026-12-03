// Run with the bundled docx package on NODE_PATH, or install docx locally.
const fs = require('node:fs');
const path = require('node:path');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  HeadingLevel, WidthType, Footer, PageNumber } = require('docx');
const root = path.resolve(__dirname, '..');
const read = p => JSON.parse(fs.readFileSync(path.join(root, p), 'utf8'));
const audit = read('datasets/shwd_construction_v4/audit.json');
if (audit.state !== 'passed') throw new Error('Dataset audit has not passed');
const workflow = read('docs/model-quality/expansion_v4_20261021_retry1/workflow-status.json');
const splits = ['train', 'val', 'test'].map(split => [split,
  audit.splits.base[split], audit.splits.new[split], audit.splits.combined[split]]);
const paragraphs = [
  ['Nguồn và gán nhãn', 'Bổ sung 1.000 ảnh thật từ GDUT-HWD, được chọn theo bối cảnh công trường. Nhãn XML gốc được chuyển sang YOLO: hat là mũ bảo hộ đang đội trên đầu; person là vùng đầu không đội mũ bảo hộ. Nhãn không khoanh toàn bộ cơ thể.'],
  ['Kiểm tra trùng và phân chia', 'Đã kiểm tra SHA256, pixel RGB và pHash của ảnh thường/ảnh lật với dữ liệu cũ, tập kiểm tra lỗi và ảnh mới. Các nhóm cảnh mới chỉ nằm trong một split. Các file gốc và split lịch sử được giữ nguyên. Không thể khẳng định phép kiểm tra này phát hiện mọi ảnh cắt ghép hoặc mọi cảnh cùng công trường.'],
  ['Kiểm tra nhãn', 'Đã kiểm tra hình học, lớp và tổng hộp nhãn; duyệt trực quan các ảnh thu nhỏ và một số ảnh có khung nhãn. Chưa có kiểm tra thủ công độc lập toàn bộ nhãn. Bộ dữ liệu cũ có 227 ảnh tổng hợp, chỉ thuộc train; 1.000 ảnh bổ sung lần này là ảnh thật.'],
  ['Lỗi vật thể che đầu', 'Chưa chứng minh đủ ảnh mũ thường, mũ xe máy, vở, hộp hoặc vải che đầu. Việc bổ sung này chưa chứng minh sửa hết lỗi nhận vật che đầu thành mũ bảo hộ. Đầu che kín không được mặc định là tuân thủ an toàn.'],
  ['Kế hoạch đánh giá', 'YOLOv8n và YOLO11n được tinh chỉnh tối đa 30 epoch từ hai checkpoint gốc. Chọn best trên validation; test không dùng chọn checkpoint hoặc confidence. Đo lại cả baseline và model mới trên cùng val/test v4, tách kết quả lịch sử và 150 ảnh mới mỗi tập. Giữ riêng số liệu evaluator, điểm confidence cố định và FPS camera thực tế.'],
  ['Mục tiêu chất lượng', 'Precision/Recall/F1 97%, mAP@50 98%, mAP@50-95 70%, Recall Không mũ tại confidence cố định 98%, Precision Mũ bảo hộ tại confidence cố định 97%, AP vật thể nhỏ 60%. Đây là mục tiêu, chưa phải kết quả. Chênh lệch trước/sau tính theo điểm phần trăm; tỷ lệ không thể vượt 100%.'],
  ['Sự cố và trạng thái', `Lượt đầu dừng sau validation epoch 1 vì Polars 2.0 báo lỗi kiểm tra CPU, chưa có checkpoint mới. Đã thay bằng Polars 1.35.2 và kiểm tra đọc CSV thực tế. Lượt retry riêng có trạng thái khi lập báo cáo: ${workflow.state}. Chưa có kết luận test mới; trọng số camera vẫn giữ nguyên.`],
  ['Quyền sử dụng ảnh', 'Nguồn chính thức: github.com/wujixiu/helmet-detection, bộ GDUT-HWD. Giấy phép mã nguồn Apache 2.0 không đủ xác lập giấy phép ảnh; một số ảnh có watermark. Chưa xác nhận quyền tái phân phối ảnh, không đưa dataset lên GitHub.'],
];
const title = 'Báo cáo bổ sung dữ liệu công trường v4';
const stamp = new Date().toISOString();
const result = {generatedAt: stamp, audit, workflow, sections: paragraphs,
  officialSource: 'https://github.com/wujixiu/helmet-detection', newQualityMeasured: false};
const out = path.join(root, 'docs/reports/expansion-v4-dataset-20261021');
fs.mkdirSync(path.dirname(out), {recursive:true});
fs.writeFileSync(out+'.json', JSON.stringify(result,null,2));
fs.writeFileSync(out+'.csv', '\uFEFFsplit,base,new,combined\n'+splits.map(r=>r.join(',')).join('\n')+'\n');
fs.writeFileSync(out+'.md', '# '+title+'\n\n'+stamp+'\n\nManifest SHA256: `'+audit.manifestSha+'`\n\n'+
  '| Split | Trước | Bổ sung | Tổng |\n|---|---:|---:|---:|\n'+splits.map(r=>'| '+r.join(' | ')+' |').join('\n')+
  '\n\nTổng: '+audit.totalImages+' ảnh; bổ sung '+audit.newImages+' ảnh; '+audit.newSceneGroups+' nhóm cảnh mới.\n\n'+
  paragraphs.map(([h,t])=>'## '+h+'\n\n'+t).join('\n\n')+'\n');
const headers=['Split','Trước','Bổ sung','Tổng'];
const table = new Table({width:{size:9026,type:WidthType.DXA},columnWidths:[2256,2256,2256,2258],
  rows:[headers,...splits].map((row,index)=>new TableRow({tableHeader:index===0,
    children:row.map((value,i)=>new TableCell({width:{size:i===3?2258:2256,type:WidthType.DXA},
      children:[new Paragraph({children:[new TextRun({text:String(value),bold:index===0})]})]}))}))});
const doc = new Document({styles:{default:{document:{run:{font:'Arial',size:22}}}},sections:[{
  properties:{page:{size:{width:11906,height:16838},margin:{top:1440,right:1440,bottom:1440,left:1440}}},
  footers:{default:new Footer({children:[new Paragraph({children:[new TextRun('Trang '),new TextRun({children:[PageNumber.CURRENT]})]})]})},
  children:[new Paragraph({text:title,heading:HeadingLevel.TITLE}),new Paragraph(stamp),
    new Paragraph('Manifest SHA256: '+audit.manifestSha),table,
    new Paragraph(`Tổng: ${audit.totalImages} ảnh; bổ sung ${audit.newImages} ảnh.`),
    ...paragraphs.flatMap(([h,t])=>[new Paragraph({text:h,heading:HeadingLevel.HEADING_1}),new Paragraph(t)])]
}]});
Packer.toBuffer(doc).then(buffer=>{fs.writeFileSync(out+'.docx',buffer);console.log(out+'.docx');});
