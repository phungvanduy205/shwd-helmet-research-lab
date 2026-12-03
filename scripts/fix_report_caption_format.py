from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from lxml import etree
import re

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS = {"w": W, "wp": WP, "a": A}
QN = lambda name: f"{{{W}}}{name}"
CAPTION_RE = re.compile(r"^(Hình|Bảng) [23]\.\d+\.\s")

def text_of(node):
    return "".join(node.xpath(".//w:t/text()", namespaces=NS)).strip()

def style_of(paragraph):
    return (paragraph.xpath("./w:pPr/w:pStyle/@w:val", namespaces=NS) or [""])[0]

def clone(node):
    return etree.fromstring(etree.tostring(node))

def get_caption(root, prefix):
    for p in root.xpath(".//w:body/w:p", namespaces=NS):
        if text_of(p).startswith(prefix) and style_of(p) in {"4Figuresc6", "5Tablesc7"}:
            return p
    raise RuntimeError(f"Missing caption reference: {prefix}")

def set_run_format(run, size="26", italic=False, bold=None):
    rpr = run.find(QN("rPr"))
    if rpr is None:
        rpr = etree.Element(QN("rPr"))
        run.insert(0, rpr)
    for tag in ("rFonts", "sz", "szCs"):
        old = rpr.find(QN(tag))
        if old is not None:
            rpr.remove(old)
    fonts = etree.Element(QN("rFonts"))
    fonts.set(QN("ascii"), "Times New Roman")
    fonts.set(QN("hAnsi"), "Times New Roman")
    fonts.set(QN("eastAsia"), "Times New Roman")
    rpr.insert(0, fonts)
    sz = etree.Element(QN("sz")); sz.set(QN("val"), size); rpr.append(sz)
    szcs = etree.Element(QN("szCs")); szcs.set(QN("val"), size); rpr.append(szcs)
    old_i = rpr.find(QN("i"))
    if italic and old_i is None: rpr.append(etree.Element(QN("i")))
    if not italic and old_i is not None: rpr.remove(old_i)
    if bold is not None:
        old_b = rpr.find(QN("b"))
        if bold and old_b is None: rpr.append(etree.Element(QN("b")))
        if not bold and old_b is not None: rpr.remove(old_b)

def copy_caption_format(paragraph, reference):
    ppr = paragraph.find(QN("pPr"))
    if ppr is None:
        ppr = etree.Element(QN("pPr")); paragraph.insert(0, ppr)
    ppr.clear()
    for child in reference.find(QN("pPr")):
        ppr.append(clone(child))
    if ppr.find(QN("keepNext")) is None:
        ppr.append(etree.Element(QN("keepNext")))
    for run in paragraph.xpath("./w:r", namespaces=NS):
        set_run_format(run, size="26", italic=True)

def set_image_size(paragraph):
    ext = paragraph.xpath(".//wp:extent", namespaces=NS)
    if not ext: return
    wp_ext = ext[0]
    cx, cy = int(wp_ext.get("cx", "0")), int(wp_ext.get("cy", "0"))
    if not cx or not cy: return
    ratio = cx / cy
    target_w = 5_000_000 if ratio >= 1.35 else 3_800_000
    target_h = round(target_w / ratio)
    max_h = 4_300_000
    if target_h > max_h:
        target_h = max_h; target_w = round(target_h * ratio)
    wp_ext.set("cx", str(target_w)); wp_ext.set("cy", str(target_h))
    for aext in paragraph.xpath(".//a:xfrm/a:ext", namespaces=NS):
        aext.set("cx", str(target_w)); aext.set("cy", str(target_h))
    ppr = paragraph.find(QN("pPr"))
    if ppr is None:
        ppr = etree.Element(QN("pPr")); paragraph.insert(0, ppr)
    ppr.clear()
    ps = etree.SubElement(ppr, QN("pStyle")); ps.set(QN("val"), "0TEXTc1")
    jc = etree.SubElement(ppr, QN("jc")); jc.set(QN("val"), "center")
    sp = etree.SubElement(ppr, QN("spacing")); sp.set(QN("before"), "0"); sp.set(QN("after"), "0")
    for run in paragraph.xpath("./w:r", namespaces=NS):
        set_run_format(run, size="26")

def normalize_body_paragraph(paragraph):
    if style_of(paragraph) != "0TEXTc1": return
    for run in paragraph.xpath("./w:r", namespaces=NS):
        set_run_format(run, size="26")

def set_table_widths(table, widths):
    tblpr = table.find(QN("tblPr"))
    if tblpr is None:
        tblpr = etree.Element(QN("tblPr")); table.insert(0, tblpr)
    layout = tblpr.find(QN("tblLayout"))
    if layout is None: layout = etree.SubElement(tblpr, QN("tblLayout"))
    layout.set(QN("type"), "fixed")
    tw = tblpr.find(QN("tblW"))
    if tw is None: tw = etree.SubElement(tblpr, QN("tblW"))
    tw.set(QN("w"), str(sum(widths))); tw.set(QN("type"), "dxa")
    grid = table.find(QN("tblGrid"))
    if grid is None:
        grid = etree.Element(QN("tblGrid")); table.insert(1, grid)
    for child in list(grid): grid.remove(child)
    for width in widths:
        col = etree.SubElement(grid, QN("gridCol")); col.set(QN("w"), str(width))
    for ri, row in enumerate(table.xpath("./w:tr", namespaces=NS)):
        trpr = row.find(QN("trPr"))
        if trpr is None: trpr = etree.Element(QN("trPr")); row.insert(0, trpr)
        for h in list(trpr.findall(QN("trHeight"))): trpr.remove(h)
        if trpr.find(QN("cantSplit")) is None: etree.SubElement(trpr, QN("cantSplit"))
        for ci, cell in enumerate(row.xpath("./w:tc", namespaces=NS)):
            tcpr = cell.find(QN("tcPr"))
            if tcpr is None: tcpr = etree.Element(QN("tcPr")); cell.insert(0, tcpr)
            tcw = tcpr.find(QN("tcW"))
            if tcw is None: tcw = etree.SubElement(tcpr, QN("tcW"))
            tcw.set(QN("w"), str(widths[min(ci, len(widths)-1)])); tcw.set(QN("type"), "dxa")
            valign = tcpr.find(QN("vAlign"))
            if valign is None: valign = etree.SubElement(tcpr, QN("vAlign"))
            valign.set(QN("val"), "center")
            for p in cell.xpath("./w:p", namespaces=NS):
                for run in p.xpath("./w:r", namespaces=NS): set_run_format(run, size="20", bold=(ri == 0))

def sort_figure_runs(body):
    children = list(body)
    i = 0
    while i < len(children) - 1:
        if children[i].tag != QN("p") or not children[i].xpath(".//w:drawing", namespaces=NS):
            i += 1
            continue
        run = []
        j = i
        while j + 1 < len(children):
            image, caption = children[j], children[j + 1]
            if image.tag != QN("p") or caption.tag != QN("p") or not image.xpath(".//w:drawing", namespaces=NS):
                break
            match = re.match(r"^Hình [23]\.(\d+)", text_of(caption))
            if not match:
                break
            run.append((int(match.group(1)), image, caption))
            j += 2
        if len(run) > 1:
            ordered = sorted(run, key=lambda item: item[0])
            if [x[0] for x in run] != [x[0] for x in ordered]:
                pos = body.index(run[0][1])
                for _, image, caption in run:
                    body.remove(image); body.remove(caption)
                for offset, (_, image, caption) in enumerate(ordered):
                    body.insert(pos + offset * 2, image)
                    body.insert(pos + offset * 2 + 1, caption)
                children = list(body)
                i = max(0, pos - 1)
                continue
        i = max(i + 1, j)

def renumber_figures_by_appearance(document):
    body = document.find(f".//{QN('body')}")
    active = False
    labels = []
    for child in body:
        if child.tag != QN("p"):
            continue
        text = text_of(child)
        if text.startswith("CHƯƠNG 2."):
            active = True
        if active and text.startswith("KẾT LUẬN"):
            active = False
        if active and style_of(child) == "4Figuresc6":
            match = re.match(r"^(Hình [23]\.\d+)", text)
            if match:
                labels.append(match.group(1))
    mapping = {}
    counters = {"2": 0, "3": 0}
    for label in labels:
        chapter = label.split(".")[0][-1]
        if label not in mapping:
            counters[chapter] += 1
            mapping[label] = f"Hình {chapter}.{counters[chapter]}"
    if not mapping:
        return mapping
    pattern = re.compile(r"Hình [23]\.\d+")
    for node in document.xpath(".//w:t", namespaces=NS):
        if node.text:
            node.text = pattern.sub(lambda m: mapping.get(m.group(0), m.group(0)), node.text)
    return mapping

def sort_toc_entries(body):
    def order_key(paragraph):
        text = text_of(paragraph)
        match = re.search(r"(Hình|Bảng) (\d+)\.(\d+)", text)
        return (int(match.group(2)), int(match.group(3))) if match else (99, 99)

    children = list(body)
    for heading_text, style_id, stop_text in [
        ("DANH SÁCH CÁC HÌNH", "TOC4", "LỜI MỞ ĐẦU"),
        ("DANH SÁCH CÁC BẢNG", "TOC5", "DANH SÁCH CÁC HÌNH"),
    ]:
        try:
            start = max(i for i, child in enumerate(children) if child.tag == QN("p") and text_of(child).startswith(heading_text))
        except StopIteration:
            continue
        end = next((i for i in range(start + 1, len(children)) if children[i].tag == QN("p") and text_of(children[i]).startswith(stop_text)), len(children))
        group = [child for child in children[start + 1:end] if child.tag == QN("p") and style_of(child) == style_id]
        if not group:
            continue
        fixed = [p for p in group if order_key(p)[0] == 1]
        movable = sorted([p for p in group if order_key(p)[0] in (2, 3)], key=order_key)
        ordered = fixed + movable
        positions = [body.index(p) for p in group]
        for p in group:
            body.remove(p)
        for pos, p in zip(sorted(positions), ordered):
            body.insert(pos, p)
        children = list(body)

def main(source, destination):
    with ZipFile(source, "r") as zin:
        document = etree.fromstring(zin.read("word/document.xml")); body = document.find(f".//{QN('body')}")
        fig_ref, table_ref = get_caption(document, "Hình 1."), get_caption(document, "Bảng 1.")
        in_target = False; removed_sources = 0
        for child in list(body):
            if child.tag != QN("p"): continue
            text = text_of(child)
            if text.startswith("CHƯƠNG 2."): in_target = True
            elif in_target and text.startswith("KẾT LUẬN"): in_target = False
            if not in_target: continue
            if text.startswith("Nguồn"):
                body.remove(child); removed_sources += 1; continue
            if CAPTION_RE.match(text): copy_caption_format(child, fig_ref if text.startswith("Hình ") else table_ref)
            elif child.xpath(".//w:drawing", namespaces=NS): set_image_size(child)
            else: normalize_body_paragraph(child)
        tables = body.xpath("./w:tbl", namespaces=NS)
        table_widths = {
            8:[1600,1100,1750,1850,2200], 9:[900,1200,4100,1300,1000], 10:[1600,1100,1750,1850,2200],
            11:[2300,1450,1450,1650,1650], 12:[2700,1400,1400,1500,1500], 13:[2700,1400,1400,1500,1500],
            14:[1800,1500,1700,2200,1300], 15:[1400,2200,1600,1600,1700],
        }
        for index,widths in table_widths.items():
            if index < len(tables): set_table_widths(tables[index], widths)
        sort_figure_runs(body)
        mapping = renumber_figures_by_appearance(document)
        sort_toc_entries(body)
        xml = etree.tostring(document, xml_declaration=True, encoding="UTF-8", standalone="yes")
        with ZipFile(destination, "w", ZIP_DEFLATED) as zout:
            for item in zin.infolist(): zout.writestr(item, xml if item.filename == "word/document.xml" else zin.read(item.filename))
    print(f"output={destination} removed_source_notes={removed_sources} figure_mapping={mapping}")

if __name__ == "__main__":
    main(Path("Project_Report_Machine_Learning_Group1_Bao_cao_moi.docx"), Path("Project_Report_Machine_Learning_Group1_Bao_cao_caption_fixed.docx"))
