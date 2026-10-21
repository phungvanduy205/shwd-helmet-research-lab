const fs = require('node:fs');
const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow,
  TableCell, WidthType, ImageRun, Footer, AlignmentType, PageNumber } = require('docx');
const blocks = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const children = [];
for (const block of blocks) {
  if (block.kind === 'heading') {
    children.push(new Paragraph({ text: block.text,
      heading: [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3][block.level - 1],
      spacing: { before: 240, after: 160 }, keepNext: true }));
  } else if (block.kind === 'paragraph') {
    children.push(new Paragraph({ children: [new TextRun(block.text)],
      spacing: { after: 140, line: 300 } }));
  } else if (block.kind === 'table') {
    const widths = block.headers.map((_, index) => Math.floor(9638 / block.headers.length) + (index === 0 ? 9638 % block.headers.length : 0));
    children.push(new Table({ width: { size: 9638, type: WidthType.DXA }, columnWidths: widths,
      rows: [block.headers, ...block.rows].map((row, rowIndex) => new TableRow({
        tableHeader: rowIndex === 0,
        children: row.map((value, index) => new TableCell({ width: { size: widths[index], type: WidthType.DXA },
          children: [new Paragraph({ children: [new TextRun({ text: String(value), bold: rowIndex === 0, size: 19 })] })] }))
      })) }));
    children.push(new Paragraph(''));
  } else if (block.kind === 'image' && fs.existsSync(block.path)) {
    const buffer = fs.readFileSync(block.path);
    // Read PNG dimensions directly; JPEG dimensions are supplied by the Python generator.
    let width = 1000, height = 560;
    if (block.path.endsWith('.png')) { width = buffer.readUInt32BE(16); height = buffer.readUInt32BE(20); }
    else { width = block.width || width; height = block.height || height; }
    const scale = Math.min(640 / width, 700 / height);
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, children: [new ImageRun({
      type: block.path.endsWith('.png') ? 'png' : 'jpg', data: buffer,
      transformation: { width: Math.round(width * scale), height: Math.round(height * scale) },
      altText: { title: block.caption, description: block.caption, name: block.caption }
    })] }));
    children.push(new Paragraph({ text: block.caption, spacing: { after: 160 } }));
  }
}
const document = new Document({
  creator: 'SHWD project', title: 'Bao cao thuc nghiem YOLOv8 va YOLO11',
  styles: { default: { document: { run: { font: 'Times New Roman', size: 24 } } } },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 },
    margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ children: ['Trang ', PageNumber.CURRENT] })] })] }) }, children }]
});
Packer.toBuffer(document).then(buffer => fs.writeFileSync(process.argv[3], buffer)).catch(error => { console.error(error); process.exitCode = 1; });
