from pathlib import Path

from docx import Document


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Project_Report_Machine_Learning_Group1_Bao_cao_accepted.docx"
OUTPUT = ROOT / "Project_Report_Machine_Learning_Group1_Bao_cao_full_no_image_sources.docx"


def main() -> None:
    document = Document(SOURCE)
    removed = 0
    for paragraph in list(document.paragraphs):
        if paragraph.text.strip().lower().startswith("nguồn:"):
            paragraph._element.getparent().remove(paragraph._element)
            removed += 1
    document.save(OUTPUT)
    print(f"removed={removed}")


if __name__ == "__main__":
    main()
