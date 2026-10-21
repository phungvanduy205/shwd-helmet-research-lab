const fs = require('fs');
const path = require('path');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, HeadingLevel, WidthType } = require('docx');

async function main() {
  const folder = path.resolve(process.argv[2] || 'runs/quality');
  const data = JSON.parse(fs.readFileSync(path.join(folder, 'latest.json'), 'utf8'));
  if (data.version !== 1 || !Array.isArray(data.runs)) throw new Error('Invalid quality report');
  const children = [new Paragraph({ text: 'DANH GIA MUC TIEU MO HINH', heading: HeadingLevel.TITLE }),
    new Paragraph(data.generatedAt), new Paragraph(data.targetNote),
    ...data.limitations.map(text => new Paragraph({ text, spacing: { after: 100 } }))];
  const widths = [3500, 1400, 2300, 1826];
  const textValue = row => row.value === null ? 'Chưa đo' :
    ['percent', 'pp'].includes(row.unit) ? `${(row.value * 100).toFixed(2)}${row.unit === 'percent' ? '%' : ' điểm %'}` : `${row.value.toFixed(2)} ${row.unit}`;
  for (const run of data.runs) {
    children.push(new Paragraph({ text: run.id, heading: HeadingLevel.HEADING_1 }),
      new Paragraph(`SHA256: ${run.checkpointSha256}`), new Paragraph(run.metadata?.scope || ''));
    const rows = [['Chỉ số', 'Thực đo', 'Mục tiêu', 'Trạng thái'], ...run.rows.map(r => [r.label, textValue(r), r.target, { pass: 'Đạt', fail: 'Chưa đạt', missing: 'Chưa đo' }[r.status]])];
    children.push(new Table({ width: { size: 9026, type: WidthType.DXA }, columnWidths: widths,
      rows: rows.map((row, i) => new TableRow({ tableHeader: i === 0, cantSplit: true, children: row.map((value, j) => new TableCell({
        width: { size: widths[j], type: WidthType.DXA },
        children: [new Paragraph({ children: [new TextRun({ text: value, bold: i === 0, size: 20 })] })],
      })) })) }));
    children.push(...run.rows.map(r => new Paragraph({ text: `${r.label}: ${r.detail}`, spacing: { before: 80 } })));
  }
  const doc = new Document({ styles: { default: { document: { run: { font: 'Calibri', size: 22 } } } },
    sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } }, children }] });
  fs.writeFileSync(path.join(folder, 'assessment.docx'), await Packer.toBuffer(doc));
  console.log('Created assessment.docx from measured report');
}
main().catch(error => { console.error(error.message); process.exitCode = 1; });
