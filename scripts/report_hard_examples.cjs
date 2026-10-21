const fs = require('fs');
const path = require('path');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, HeadingLevel, WidthType } = require('docx');

async function main() {
  const root = path.resolve(process.argv[2] || '');
  const result = JSON.parse(fs.readFileSync(path.join(root, 'evaluation.json'), 'utf8'));
  if (result.status !== 'completed' || Object.keys(result.models).length !== 2) throw new Error('Evaluation incomplete');
  const lines = fs.readFileSync(path.join(root, 'report.md'), 'utf8').split(/\r?\n/);
  const children = [];
  let rows = [];
  function flush() {
    if (!rows.length) return;
    const count = rows[0].length;
    const widths = Array(count).fill(Math.floor(9638 / count));
    widths[count - 1] += 9638 - widths.reduce((a, b) => a + b, 0);
    children.push(new Table({ width: { size: 9638, type: WidthType.DXA }, columnWidths: widths,
      rows: rows.map((row, i) => new TableRow({ children: row.map((value, j) => new TableCell({
        width: { size: widths[j], type: WidthType.DXA },
        children: [new Paragraph({ children: [new TextRun({ text: value, bold: i === 0, size: 22 })] })],
      })) })),
    }));
    rows = [];
  }
  for (const line of lines) {
    if (line.startsWith('|')) {
      const cells = line.split('|').slice(1, -1).map(x => x.trim());
      if (!cells.every(x => /^[-:]+$/.test(x))) rows.push(cells);
      continue;
    }
    flush();
    if (!line.trim()) continue;
    const match = /^(#{1,3}) (.*)$/.exec(line);
    children.push(new Paragraph({
      ...(match ? { heading: match[1].length === 1 ? HeadingLevel.HEADING_1 : HeadingLevel.HEADING_2 } : {}),
      children: [new TextRun({ text: match ? match[2] : line })],
      spacing: { after: 140 },
    }));
  }
  flush();
  const doc = new Document({ styles: { default: { document: { run: { font: 'Times New Roman', size: 24 } } } },
    sections: [{ properties: { page: { size: { width: 11906, height: 16838 },
      margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } }, children }],
  });
  fs.writeFileSync(path.join(root, 'report.docx'), await Packer.toBuffer(doc));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
