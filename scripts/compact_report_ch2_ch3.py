from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Project_Report_Machine_Learning_Group1_Hoan_thien_Chuong2_3_final.docx"
OUTPUT = ROOT / "Project_Report_Machine_Learning_Group1_Bao_cao_hoan_chinh.docx"


def in_chapter(chapter: str, text: str) -> str:
    upper = text.upper()
    if "CHƯƠNG 2." in upper:
        return "c2"
    if "CHƯƠNG 3." in upper:
        return "c3"
    if "CHƯƠNG 1." in upper:
        return "c1"
    return chapter


def compact_paragraph(paragraph) -> None:
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(2)
    fmt.space_after = Pt(2)
    fmt.line_spacing = 1.15


def compact_table(table) -> None:
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.0
                for run in paragraph.runs:
                    if run.font.size and run.font.size.pt > 10:
                        run.font.size = Pt(9.5)


def main() -> None:
    document = Document(SOURCE)
    chapter = "front"
    chapter2_shapes = []
    chapter3_shapes = []

    # Direct formatting is limited to Ch. 2 and Ch. 3 so Ch. 1 remains intact.
    for paragraph in document.paragraphs:
        chapter = in_chapter(chapter, paragraph.text)
        if chapter not in {"c2", "c3"}:
            continue
        if paragraph.style.name not in {"1_Chapter_c5", "2_1_Level2_c2", "3_1_1_Level3_c3"}:
            compact_paragraph(paragraph)
        if paragraph._p.xpath(".//w:drawing"):
            (chapter2_shapes if chapter == "c2" else chapter3_shapes).append(paragraph)

    # Scale only figures in Ch. 2 and Ch. 3, keeping each figure and caption.
    chapter = "front"
    for paragraph in document.paragraphs:
        chapter = in_chapter(chapter, paragraph.text)
        drawings = paragraph._p.xpath(".//w:drawing")
        if not drawings:
            continue
        for _ in drawings:
            if chapter in {"c2", "c3"}:
                max_width_emu = int(Inches(3.05 if chapter == "c2" else 3.15))
                for extent in paragraph._p.xpath(".//wp:extent"):
                    current_width = int(extent.get("cx"))
                    current_height = int(extent.get("cy"))
                    if current_width > max_width_emu:
                        ratio = max_width_emu / current_width
                        extent.set("cx", str(max_width_emu))
                        extent.set("cy", str(int(current_height * ratio)))
                for ext in paragraph._p.xpath(".//a:xfrm/a:ext"):
                    current_width = int(ext.get("cx"))
                    current_height = int(ext.get("cy"))
                    if current_width > max_width_emu:
                        ratio = max_width_emu / current_width
                        ext.set("cx", str(max_width_emu))
                        ext.set("cy", str(int(current_height * ratio)))

    # Compact tables only in the chapters being revised.
    chapter = "front"
    table_iter = iter(document.tables)
    for paragraph in document.paragraphs:
        chapter = in_chapter(chapter, paragraph.text)
        if paragraph._p.xpath(".//w:tbl"):
            try:
                table = next(table_iter)
            except StopIteration:
                break
            if chapter in {"c2", "c3"}:
                compact_table(table)

    document.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
