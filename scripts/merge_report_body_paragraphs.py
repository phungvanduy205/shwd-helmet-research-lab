from pathlib import Path

from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Project_Report_Machine_Learning_Group1_Bao_cao.docx"
OUTPUT = ROOT / "Project_Report_Machine_Learning_Group1_Bao_cao_merged.docx"


BODY_STYLE = "0_TEXT_c1"


def has_property(paragraph, local_name: str) -> bool:
    return bool(paragraph._p.xpath(f".//w:{local_name}"))


def merge_into(first, second) -> None:
    first.add_run(" ")
    for child in list(second._p):
        if child.tag != qn("w:pPr"):
            first._p.append(child)
    second._element.getparent().remove(second._element)
    first.paragraph_format.space_before = Pt(0)
    first.paragraph_format.space_after = Pt(0)
    first.paragraph_format.line_spacing = 1.0


def eligible(paragraph) -> bool:
    text = paragraph.text.strip()
    if paragraph.style.name != BODY_STYLE or not text:
        return False
    if paragraph._p.xpath(".//w:drawing") or paragraph._p.xpath(".//w:tbl"):
        return False
    if text.startswith(("class_id", "Nguồn:", "Gọi ")):
        return False
    if has_property(paragraph, "pageBreakBefore"):
        return False
    return True


def main() -> None:
    document = Document(SOURCE)
    chapter = "front"
    merged = 0
    index = 0
    while index < len(document.paragraphs) - 1:
        paragraphs = document.paragraphs
        current = paragraphs[index]
        upper = current.text.upper()
        if "CHƯƠNG 1." in upper:
            chapter = "c1"
        elif "CHƯƠNG 2." in upper:
            chapter = "c2"
        elif "CHƯƠNG 3." in upper:
            chapter = "c3"

        if chapter in {"c2", "c3"} and eligible(current):
            following = paragraphs[index + 1]
            if (
                eligible(following)
                and current._p.getnext() == following._p
                and len(current.text.strip()) + len(following.text.strip()) + 1 <= 650
            ):
                merge_into(current, following)
                merged += 1
                continue
        index += 1

    document.save(OUTPUT)
    print(f"merged={merged}")


if __name__ == "__main__":
    main()
