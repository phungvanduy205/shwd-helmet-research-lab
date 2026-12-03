from pathlib import Path

from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Project_Report_Machine_Learning_Group1_Bao_cao_final_clean.docx"
OUTPUT = ROOT / "Project_Report_Machine_Learning_Group1_Bao_cao_revised.docx"


BODY_STYLES = {"0_TEXT_c1", "Normal"}
PROTECTED_STYLES = {"1_Chapter_c5", "2_1_Level2_c2", "3_1_1_Level3_c3", "4_Figures_c6", "5_Tables_c7"}


def remove_paragraph_property(paragraph, local_name: str) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    for child in list(ppr):
        if child.tag == qn(f"w:{local_name}"):
            ppr.remove(child)


def main() -> None:
    document = Document(SOURCE)
    chapter = "front"
    for paragraph in document.paragraphs:
        upper = paragraph.text.upper()
        if "CHƯƠNG 1." in upper:
            chapter = "c1"
        elif "CHƯƠNG 2." in upper:
            chapter = "c2"
        elif "CHƯƠNG 3." in upper:
            chapter = "c3"
        if chapter not in {"c2", "c3"} or paragraph.style.name not in BODY_STYLES:
            continue
        fmt = paragraph.paragraph_format
        fmt.space_before = Pt(0)
        fmt.space_after = Pt(0)
        fmt.line_spacing = 1.0
        remove_paragraph_property(paragraph, "keepLines")
        remove_paragraph_property(paragraph, "keepNext")

    document.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
