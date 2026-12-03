from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from lxml import etree


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Project_Report_Machine_Learning_Group1_Bao_cao_final.docx"
OUTPUT = ROOT / "Project_Report_Machine_Learning_Group1_Bao_cao_final_clean.docx"

REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"


def main() -> None:
    with ZipFile(SOURCE, "r") as source:
        rels = etree.fromstring(source.read("word/_rels/document.xml.rels"))
        for relation in list(rels):
            target = relation.get("Target", "").lower()
            rel_type = relation.get("Type", "").lower()
            if "comment" in target or "people" in target or "comment" in rel_type or "people" in rel_type:
                rels.remove(relation)

        content_types = etree.fromstring(source.read("[Content_Types].xml"))
        for override in list(content_types):
            part_name = override.get("PartName", "").lower()
            if any(token in part_name for token in ("comments", "people.xml")):
                content_types.remove(override)

        with ZipFile(OUTPUT, "w", ZIP_DEFLATED) as result:
            for info in source.infolist():
                name = info.filename
                lower = name.lower()
                if lower.startswith("word/comments") or lower == "word/people.xml":
                    continue
                if name == "word/_rels/document.xml.rels":
                    result.writestr(name, etree.tostring(rels, xml_declaration=True, encoding="UTF-8", standalone="yes"))
                elif name == "[Content_Types].xml":
                    result.writestr(name, etree.tostring(content_types, xml_declaration=True, encoding="UTF-8", standalone="yes"))
                else:
                    result.writestr(info, source.read(name))

    print(OUTPUT)


if __name__ == "__main__":
    main()
