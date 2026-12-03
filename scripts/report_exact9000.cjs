const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  HeadingLevel, WidthType, Footer, PageNumber } = require('docx');
const root = path.resolve(__dirname, '..');
const read = rel => JSON.parse(fs.readFileSync(path.join(root, rel), 'utf8'));
const base = 'datasets/shwd_9000_v6';
const summary = read(base + '/summary.json');
const audit = read(base + '/audit.json');
const stats = read(base + '/statistics.json');
const independent = read('docs/model-quality/exact9000-20261022/independent-audit.json');
const sha = crypto.createHash('sha256').update(fs.readFileSync(path.join(root, base, 'manifest.json'))).digest('hex');
if (audit.state !== 'passed' || independent.state !== 'passed' || sha !== summary.manifestSha) throw Error('Audit incomplete');
const expected = {train:6300, val:1350, test:1350};
const rows = ['train','val','test'].map(split => {
  const row = stats.find(s => s.split === split);
  if (row.images !== expected[split]) throw Error('Exact quota mismatch');
  return [split, row.images, split === 'train' ? '70%' : '15%', row.hat_objects, row.person_objects, summary.splits.new[split]];
});
const incident = read('docs/model-quality/food-caps-20261022/baseline-api.json');
const sections = [
  ['Nguồn dữ liệu và số lượng', `Giữ toàn bộ 8.844 ảnh v4 và bổ sung đúng ${summary.newToV4} ảnh thật có nhãn gốc từ GDUT-HWD. Tổng đúng 9.000 ảnh, kèm đúng 9.000 tệp nhãn YOLO. Bối cảnh ảnh bổ sung là công trường xây dựng và thi công/bảo trì hạ tầng dân dụng, đường sắt, điện lực. Không nhân bản ảnh để đủ số lượng.`],
  ['Định nghĩa lớp', 'hat (0): vùng đầu đang đội mũ bảo hộ cứng công trường. person (1): vùng đầu không đội mũ bảo hộ; gồm đầu trần, mũ vải, mũ len, mũ lưỡi trai và các vật che đầu không phải mũ bảo hộ. Không phải lớp khoanh toàn bộ cơ thể. Nhãn kế thừa từ nguồn, được kiểm tra hình học và duyệt ảnh mẫu; chưa có kiểm định nhãn thủ công độc lập toàn bộ.'],
  ['Cách chia lại', 'Seed 42. Gom nhóm nguồn cảnh, liên kết ảnh tổng hợp với ảnh gốc và các cặp pHash thường/lật ngang có khoảng cách Hamming ≤ 8 bằng thành phần liên thông. Mỗi nhóm chỉ ở một tập. Chỉ xuất bản khi đúng Train 6.300, Validation 1.350 và Test 1.350. Nhóm cảnh qua pHash là phương pháp heuristic, không bảo đảm tìm được mọi cảnh liên quan.'],
  ['Ảnh tổng hợp và chống trùng', `Có ${summary.syntheticImages} ảnh tổng hợp kế thừa, tất cả nằm trong Train cùng ảnh gốc. Val/Test chỉ có ảnh thật. Kiểm tra độc lập: 0 ảnh trùng SHA256 hoặc pixel RGB, 0 nhóm đã xác định nằm ở nhiều split; đối chiếu lại nhãn, kích thước, mã băm và số tệp thực tế. Các ảnh gần giống vẫn được giữ trong cùng nhóm; không đồng nghĩa bộ dữ liệu không còn mọi ảnh gần giống.`],
  ['Giới hạn đánh giá sau khi chia lại', 'Các checkpoint SHWD hiện có từng nhìn thấy một số ảnh nay được chuyển sang Val/Test. Điểm số cũ không phải điểm kiểm thử độc lập trên bộ 9.000 ảnh. Muốn công bố đánh giá mới có thể bảo vệ được, cần huấn luyện lại YOLOv8 và YOLO11 từ trọng số tiền huấn luyện chung, chọn checkpoint/ngưỡng trên Val và chỉ đo Test sau khi khóa lựa chọn. Job v5 đang chạy vẫn dùng v4, không bị thay dữ liệu giữa chừng. Chưa đo điểm mới trên v6 và chưa chứng minh đạt 97–98%.'],
  ['Sự cố mũ vải thực phẩm ngày 22/10/2026', `Ảnh người dùng có 5 đầu đội mũ vải, kỳ vọng 0 Mũ bảo hộ và 5 Không mũ bảo hộ. API ở confidence 0,35: YOLOv8 nhận ${incident['yolov8_0.35'].counts.hat} mũ và ${incident['yolov8_0.35'].counts.person} không mũ; YOLO11 nhận ${incident['yolo11_0.35'].counts.hat} mũ và ${incident['yolo11_0.35'].counts.person} không mũ. Hạ confidence 0,10 vẫn không tìm đủ 5 đầu. CLIP hiện tại cũng chấp nhận nhầm, nên đây là lỗi cả bộ phát hiện lẫn bước phân biệt ngữ nghĩa. Thử chia vùng và thêm mô tả mũ vệ sinh giúp một phần, còn lỗi; chưa kích hoạt thay đổi này và không tuyên bố đã sửa xong. Ảnh sự cố được giữ ngoài train/val/test như mẫu phát triển kiểm tra hồi quy, không phải bằng chứng test độc lập sau khi dùng để điều chỉnh.`],
  ['Hướng khắc phục lỗi loại mũ', 'Cần bổ sung các trường hợp âm khó có đầu đội mũ vải, mũ vệ sinh, mũ len, mũ lưỡi trai, mũ xe máy và vật che đầu vào lớp Không mũ bảo hộ; đánh giá riêng từng loại trên nguồn cảnh tách biệt. Bổ sung ảnh cận đầu và nhiều người, kiểm tra nhãn bỏ sót; đánh giá chế độ ảnh độ phân giải cao/chia vùng bằng matching từng đầu để đo đủ người, khử trùng vùng. Chỉ thay cấu hình hoặc model phục vụ khi đồng thời giảm nhận nhầm và giữ khả năng bắt đúng mũ bảo hộ thật. Không sửa bằng quy tắc màu mũ hay ghi cứng 5 khung cho ảnh này.'],
  ['Quyền sử dụng và bảo toàn dữ liệu', 'Ảnh GDUT-HWD dùng nội bộ cho nghiên cứu; quyền tái phân phối ảnh chưa xác lập, dataset không được đưa lên GitHub. Bộ cũ và trọng số phục vụ được giữ nguyên. Phiên bản v6 có manifest và mã SHA256 riêng để truy vết.'],
];
const out = path.join(root,'docs/reports/exact9000-20261022');
const title = 'Báo cáo chia bộ dữ liệu 9.000 ảnh và kiểm tra lỗi loại mũ';
const headers = ['Tập','Ảnh','Tỷ lệ','Hộp mũ bảo hộ','Hộp không mũ','Ảnh mới'];
fs.writeFileSync(out+'.json', JSON.stringify({summary,audit,independent,incident,sections},null,2));
fs.writeFileSync(out+'.csv','\uFEFF'+[headers,...rows].map(r=>r.join(',')).join('\n')+'\n');
fs.writeFileSync(out+'.md','# '+title+'\n\nManifest SHA256: `'+sha+'`\n\n| '+headers.join(' | ')+' |\n|---|---:|---:|---:|---:|---:|\n'+rows.map(r=>'| '+r.join(' | ')+' |').join('\n')+'\n\n'+sections.map(([h,t])=>'## '+h+'\n\n'+t).join('\n\n')+'\n');
const table = new Table({width:{size:9026,type:WidthType.DXA}, columnWidths:[1100,1000,1000,2000,2000,1926],
 rows:[headers,...rows].map((row,index)=>new TableRow({tableHeader:index===0,children:row.map(value=>new TableCell({children:[new Paragraph({children:[new TextRun({text:String(value),bold:index===0})]})]}))}))});
const doc = new Document({styles:{default:{document:{run:{font:'Arial',size:22}}}},sections:[{
 properties:{page:{size:{width:11906,height:16838},margin:{top:1440,right:1440,bottom:1440,left:1440}}},
 footers:{default:new Footer({children:[new Paragraph({children:[new TextRun('Trang '),new TextRun({children:[PageNumber.CURRENT]})]})]})},
 children:[new Paragraph({text:title,heading:HeadingLevel.TITLE}), new Paragraph('22/10/2026'),table,
 new Paragraph('Manifest SHA256: '+sha),...sections.flatMap(([h,t])=>[new Paragraph({text:h,heading:HeadingLevel.HEADING_1}),new Paragraph(t)])]
}]});
Packer.toBuffer(doc).then(buffer=>{fs.writeFileSync(out+'.docx',buffer); console.log(out+'.docx');});
