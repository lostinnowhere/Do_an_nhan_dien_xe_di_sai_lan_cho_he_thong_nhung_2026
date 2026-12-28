"""Tạo báo cáo, bài thuyết trình, sơ đồ và lời thuyết trình cho đồ án.

Phụ thuộc: python-docx, python-pptx, cairosvg.
Chạy từ thư mục gốc dự án: .venv/bin/python scripts/build_project_documents.py
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from xml.sax.saxutils import quoteattr

import cairosvg
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.util import Inches
from pptx.util import Pt as PptPt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "submission"
DIAGRAMS = DOCS / "diagrams"
REPORT_TEMPLATE = DOCS / "template" / "4. Mẫu Báo cáo đồ án.docx"
SLIDE_TEMPLATE = DOCS / "template" / "5. Mẫu Slide báo cáo.pptx"
BLUE = "075985"
NAVY = "12304A"
CYAN = "0EA5E9"
GRAY = "526273"
TEAM = [
    ("25730008", "Lê Vân Anh"),
    ("25730029", "Bùi Thi Hoàng"),
    ("25730010", "Trương Nam Anh"),
    ("25730020", "Ngô Thị Vân Giang"),
    ("25730004", "Huỳnh Trường An"),
]
STEPS = (
    "Xác định làn đường",
    "Xác định và phân loại phương tiện (YOLO11n)",
    "Theo dõi phương tiện (ByteTrack)",
    "Đối chiếu, gắn cờ nghi vấn",
    "Xuất kết quả",
)
FLOW_DESCRIPTION = " → ".join(STEPS)

# Nhúng màu và phông chữ của trang web để SVG vẫn dùng được khi tách khỏi dự án.
SITE = dict(re.findall(r"--([\w-]+):\s*([^;]+);", (ROOT / "webapp/static/style.css").read_text(encoding="utf-8")))


def diagram_panel(x, y, width, height, *, highlighted):
    fill = SITE["body" if highlighted else "header"]
    stroke = SITE["accent" if highlighted else "border"]
    return (f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{4 if highlighted else 2}"/>')


def workflow_svg(*, vertical: bool) -> str:
    width, height = (800, 1200) if vertical else (1600, 440)
    parts = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
         f'viewBox="0 0 {width} {height}" role="img" xml:lang="vi" font-family={quoteattr(SITE["font"])}>'),
        '<title>Quy trình phân tích video và gắn cờ trường hợp nghi vấn</title>',
        f'<rect width="100%" height="100%" fill="{SITE["background"]}"/>',
    ]
    # Độ rộng, số từ ở dòng đầu trong slide và ghi chú cho bước không gắn mô hình.
    layout = (
        (250, 2, "Hiệu chỉnh thủ công"),
        (392, 3, ""),
        (242, 2, ""),
        (254, 3, "Theo loại xe và làn"),
        (238, 3, "Video và bảng CSV"),
    )
    x, y = (22, 30) if vertical else (12, 105)
    for i, (step, (w, split, note)) in enumerate(zip(STEPS, layout, strict=True)):
        title, _, model = step.partition(" (")
        detail = note or f"({model}"
        last = i == len(STEPS) - 1
        if vertical:
            w, h = 756, 164
            cx, cy = x + 67, y + 82
            tx, ty, anchor = x + 128, y + 73, "start"
            lines = [(title, ty)]
            arrow = f"M400 {y+h+8}v49m-12 -12l12 12 12 -12"
        else:
            h = 230
            cx, cy = x + w // 2, y
            tx, ty, anchor = cx, y + 128, "middle"
            words = title.split()
            if len(words) > split:
                lines = [(" ".join(words[:split]), ty - 40), (" ".join(words[split:]), ty)]
            else:
                lines = [(title, ty - 20)]
            arrow = f"M{x+w+9} {y+115}h31m-10 -10l10 10 -10 10"
        parts.extend([
            f'<g aria-label="{i+1}. {step}"><title>{i+1}. {step}</title>',
            diagram_panel(x, y, w, h, highlighted=last),
            f'<rect x="{cx-31}" y="{cy-31}" width="62" height="62" fill="{SITE["accent-dark"]}"/>',
            (f'<text x="{cx}" y="{cy+11}" font-weight="bold" font-size="32" '
             f'text-anchor="middle" fill="{SITE["header"]}">{i+1}</text>'),
        ])
        for line, baseline in lines:
            parts.append(f'<text x="{tx}" y="{baseline}" font-size="{30 if vertical else 28}" '
                         f'font-weight="bold" text-anchor="{anchor}" fill="{SITE["text"]}">{line}</text>')
        parts.append(f'<text x="{tx}" y="{ty+46}" font-size="{26 if vertical else 22}" '
                     f'text-anchor="{anchor}" fill="{SITE["accent-dark"]}">{detail}</text></g>')
        if not last:
            parts.append(f'<path d="{arrow}" stroke="{SITE["accent-dark"]}" stroke-width="5" '
                         'stroke-linecap="round" stroke-linejoin="round" fill="none"/>')
        if vertical:
            y += 244
        else:
            x += w + 50
    parts.append("</svg>")
    return "\n".join(parts)


def hardware_svg(*, vertical: bool) -> str:
    """Minh họa cấu hình mặc định trong scripts/pi5_qemu.sh."""
    width, height = (1000, 1500) if vertical else (1600, 900)
    title = "Giả lập phần cứng ARM64 bằng QEMU"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family={quoteattr(SITE["font"])} role="img" '
        'aria-labelledby="title desc" xml:lang="vi">',
        f'<title id="title">{title}</title>',
        '<desc id="desc">Máy chủ Intel Core i7-12700 chạy QEMU 11 để giả lập máy ARM64 '
        'với 4 CPU ảo Cortex-A76 và RAM 4 GB. Chương trình C++17 phát hiện xe bằng '
        'YOLO11n trên Ubuntu 24.04. Tốc độ trên Raspberry Pi 5 cần đo trên thiết bị thật.</desc>',
        f'<rect width="100%" height="100%" fill="{SITE["background"]}"/>',
    ]

    def text(x, y, label, size, color=SITE["text"], *, bold=False, center=False):
        anchor = "middle" if center else "start"
        weight = "bold" if bold else "normal"
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{anchor}" fill="{color}">{label}</text>')

    # Các hình minh họa dùng chung khung 240 × 150 ở cả hai bố cục.
    ink, blue, sky, light = SITE["text"], SITE["accent-dark"], SITE["accent"], SITE["footer"]
    computer = f"""
      <rect x="8" y="12" width="164" height="106" rx="9" fill="{ink}"/>
      <rect x="17" y="21" width="146" height="83" rx="3" fill="{light}"/>
      <path d="M37 42l19 15-19 15m32 1h31" fill="none" stroke="{blue}" stroke-width="7"/>
      <path d="M78 118h24l5 19H73Z" fill="{SITE["muted"]}"/>
      <path d="M54 138h72" stroke="{ink}" stroke-width="7" stroke-linecap="round"/>
      <rect x="184" y="6" width="49" height="135" rx="7" fill="{blue}"/>
      <path d="M195 24h27m-27 12h27" stroke="{light}" stroke-width="5"/>
      <circle cx="208" cy="115" r="7" fill="{sky}"/>"""
    emulator = f"""
      <path d="M22 91l98 45 98-45v10l-98 45-98-45Z" fill="{ink}"/>
      <path d="M22 91l98-45 98 45-98 45Z" fill="{blue}"/>
      <path d="M22 70l98 45 98-45V60l-98 45-98-45Z" fill="{ink}"/>
      <path d="M22 60l98-45 98 45-98 45Z" fill="{sky}"/>
      <path d="M22 34l98-32 98 32-98 42Z" fill="{light}" stroke="{blue}"
            stroke-width="4" stroke-linejoin="round"/>
      <path d="M85 27L67 35l18 9m70-17 18 8-18 9m-25-25-20 33"
            fill="none" stroke="{blue}" stroke-width="6" stroke-linecap="round"/>"""
    processor = f"""
      <g stroke="{blue}" stroke-width="6">
        <path d="M35 3v144M55 3v144M75 3v144M95 3v144M115 3v144
                 M3 35h144M3 55h144M3 75h144M3 95h144M3 115h144"/>
        <rect x="16" y="16" width="118" height="118" rx="12" fill="{light}"/>
      </g>
      <path fill="{blue}" d="M35 35h35v35H35ZM80 35h35v35H80ZM35 80h35v35H35ZM80 80h35v35H80Z"/>
      <rect x="166" y="10" width="60" height="130" rx="5" fill="{sky}"/>
      <path d="M178 21h35v29h-35ZM178 60h35v29h-35ZM178 99h35v29h-35Z" fill="{ink}"/>
      <path d="M230 18v48m0 14v52" stroke="{blue}" stroke-width="7" stroke-dasharray="6 4"/>"""
    text(50, 76, title, 41 if vertical else 53, bold=True)
    text(50, 130, "Kiểm tra khả năng chạy phần mềm cho Raspberry Pi 5", 30 if vertical else 33, SITE["muted"])
    cards = (
        (computer, "Máy chủ x86_64", "Intel Core i7-12700", "Chạy trình giả lập QEMU"),
        (emulator, "QEMU 11", "Kiểu máy: virt", "Dịch lệnh ARM64 sang x86_64"),
        (processor, "Máy ảo ARM64", "4 CPU ảo Cortex-A76", "Bộ nhớ RAM: 4 GB"),
    )
    for i, (icon, label, detail, note) in enumerate(cards):
        x, y, w, h = (50, 176 + 290 * i, 900, 228) if vertical else (50 + 528 * i, 182, 444, 356)
        ix, iy = (40, 39) if vertical else (102, 27)
        tx, ty = (320, 77) if vertical else (222, 228)
        parts.append(f'<g id="stage-{i+1}" transform="translate({x} {y})">'
                     f'{diagram_panel(0, 0, w, h, highlighted=i == 2)}'
                     f'<g transform="translate({ix} {iy})">{icon}</g>')
        text(tx, ty, label, 38 if vertical else 35, bold=True, center=not vertical)
        text(tx, ty+51, detail, 32 if vertical else 29, center=not vertical)
        text(tx, ty+96, note, 30 if vertical else 26, blue, center=not vertical)
        parts.append('</g>')
        if i < 2:
            arrow = (f"M500 {y+h+12}v37m-12-12 12 12 12-12" if vertical else
                     f"M{x+w+17} 360h49m-14-14 14 14-14 14")
            parts.append(f'<path d="{arrow}" stroke="{blue}" stroke-width="6" fill="none" '
                         'stroke-linecap="round" stroke-linejoin="round"/>')

    vm_center, vm_bottom = x + w // 2, y + h
    y, h = (1028, 254) if vertical else (590, 146)
    parts.append(f'<path d="M{vm_center} {vm_bottom}V{y}" '
                 f'stroke="{sky}" stroke-width="4" stroke-dasharray="7 5"/>')
    parts.append(f'<g id="software" transform="translate(50 {y})">'
                 f'<rect width="{width-100}" height="{h}" fill="{light}" stroke="{SITE["border"]}" stroke-width="2"/>')
    bx, by = (40, 182) if vertical else (802, 57)
    text(40, 57, "Ubuntu 24.04 ARM64", 34, bold=True)
    text(40, 104, "C++17 · OpenCV · ONNX Runtime", 29, blue)
    line = "M40 130h820" if vertical else "M750 27v92"
    parts.append(f'<path d="{line}" stroke="{SITE["border"]}" stroke-width="2"/>')
    text(bx, by, "Phát hiện xe trong video mẫu", 33, bold=True)
    text(bx, by+47, "YOLO11n · Số thực 32 bit (FP32)", 29, blue)
    parts.append('</g>')
    text(50, y+h+62, "Giới hạn của mô phỏng", 30, blue, bold=True)
    if vertical:
        text(50, 1394, "QEMU chỉ giúp kiểm tra phần mềm trên ARM64.", 29)
        text(50, 1434, "Cần đo tốc độ và kiểm tra GPU, chân GPIO, cổng", 29)
        text(50, 1474, "camera CSI trên Raspberry Pi 5 thật.", 29)
    else:
        text(50, 845, "Cần kiểm tra tốc độ, GPU, chân GPIO và cổng camera CSI trên Raspberry Pi 5 thật.", 30)
    parts.append('</svg>')
    return "\n".join(parts)


def make_diagrams() -> tuple[Path, Path]:
    DIAGRAMS.mkdir(parents=True, exist_ok=True)
    ppt = DIAGRAMS / "so-do-khoi-ppt.svg"
    doc = DIAGRAMS / "so-do-khoi-doc.svg"
    for stem, render in (("so-do-khoi", workflow_svg), ("gia-lap-arm64", hardware_svg)):
        for layout in ("ppt", "doc"):
            path = DIAGRAMS / f"{stem}-{layout}.svg"
            path.write_text(render(vertical=layout == "doc"), encoding="utf-8")
            cairosvg.svg2png(url=str(path), write_to=str(path.with_suffix(".png")), scale=2)

    shutil.copy2(ppt, DOCS / "so_do_khoi.svg")
    preview_style = (f'body {{ margin: 0; color: {SITE["text"]}; background: {SITE["background"]}; '
                     f'font: 16px/1.55 {SITE["font"]}; }}\n')
    (DOCS / "workflow.html").write_text(
        """<!doctype html>
<html lang="vi">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quy trình phân tích video và gắn cờ trường hợp nghi vấn</title>
<style>
""" + preview_style + """
main { max-width: 1440px; margin: 5vh auto; padding: 0 3vw; }
h1 { font-size: clamp(1.4rem, 3vw, 2.1rem); line-height: 1.25; letter-spacing: -0.02em; }
img { display: block; margin: auto; width: 100%; height: auto; }
@media (max-width: 1000px) { img { max-width: 580px; } }
</style>
<main>
<h1>Quy trình phân tích video và gắn cờ trường hợp nghi vấn</h1>
<p>Người dùng hiệu chỉnh làn đường theo từng camera và kiểm tra các đoạn video nghi vấn trước khi kết luận.</p>
<picture>
  <source media="(max-width: 1000px)" srcset="diagrams/so-do-khoi-doc.svg">
""" + f'  <img src="diagrams/so-do-khoi-ppt.svg" alt="{FLOW_DESCRIPTION}">\n</picture>\n</main>\n</html>\n',
        encoding="utf-8",
    )
    (DOCS / "block_diagram_2_3.html").write_text(
        """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Sơ đồ dọc quy trình phân tích video giao thông</title><style>
""" + preview_style + """body { display: grid; place-items: center; min-height: 100vh; }
img { width: min(61.33vh,720px,96vw); height: auto; }</style>
""" + f'<img src="diagrams/so-do-khoi-doc.svg" alt="{FLOW_DESCRIPTION}"></html>\n',
        encoding="utf-8",
    )
    return ppt, doc


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_page_field(paragraph) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend((begin, instr, end))


def clear_document(doc: Document) -> None:
    body = doc._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def set_run_font(run, size: float = 12, bold: bool | None = None, color: str | None = None) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def add_body(doc: Document, text: str, bold_lead: str | None = None):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0.8)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.5
    if bold_lead and text.startswith(bold_lead):
        set_run_font(p.add_run(bold_lead), 13, True)
        set_run_font(p.add_run(text[len(bold_lead):]), 13)
    else:
        set_run_font(p.add_run(text), 13)
    return p


def add_bullet(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.left_indent = Cm(0.55)
    p.paragraph_format.first_line_indent = Cm(-0.45)
    set_run_font(p.add_run("• "), 13, True, BLUE)
    set_run_font(p.add_run(text), 13)
    return p


def add_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float] | None = None,
    caption: str | None = None,
):
    if caption:
        caption_p = doc.add_paragraph(style="Caption")
        caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption_p.paragraph_format.keep_with_next = True
        set_run_font(caption_p.add_run(caption), 10.5)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, title in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = title
        set_cell_shading(cell, "DCEEF7")
        for run in cell.paragraphs[0].runs:
            set_run_font(run, 10, True, NAVY)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(2)
                for run in p.runs:
                    set_run_font(run, 9.5)
    if widths:
        for column, width in zip(table.columns, widths):
            column.width = Cm(width)
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Cm(width)
    header_properties = table.rows[0]._tr.get_or_add_trPr()
    repeat_header = OxmlElement("w:tblHeader")
    repeat_header.set(qn("w:val"), "true")
    header_properties.append(repeat_header)
    for row in table.rows:
        row_properties = row._tr.get_or_add_trPr()
        row_properties.append(OxmlElement("w:cantSplit"))
        for cell in row.cells:
            cell.paragraphs[0].paragraph_format.first_line_indent = Cm(0)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def heading(doc: Document, title: str, level: int = 1):
    p = doc.add_heading(title, level=level)
    p.paragraph_format.keep_with_next = True
    return p


def build_report() -> Path:
    out = OUT / "bao-cao.docx"
    doc = Document(REPORT_TEMPLATE)
    clear_document(doc)
    # Mẫu đi kèm đánh số "Chương N" tự động; gỡ bỏ vì báo cáo đã ghi rõ số chương.
    for style_name in ("Heading 1", "Heading 2", "Heading 3", "Heading 4"):
        style = doc.styles[style_name]
        p_pr = style._element.get_or_add_pPr()
        num_pr = p_pr.find(qn("w:numPr"))
        if num_pr is not None:
            p_pr.remove(num_pr)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(13)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    for section in doc.sections:
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(1.5)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2)
        section.header_distance = Cm(1.2)
        section.footer_distance = Cm(1.2)
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer.add_run("Đồ án phân tích video, gắn cờ trường hợp nghi vấn     |     ")
        add_page_field(footer)

    def centered(text: str, size: float, bold=False):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(8)
        set_run_font(p.add_run(text), size, bold, NAVY if bold else None)
        return p

    centered("ĐẠI HỌC QUỐC GIA TP. HỒ CHÍ MINH", 14, True)
    centered("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN", 14, True)
    centered("KHOA KHOA HỌC MÁY TÍNH", 13, True)
    for _ in range(3):
        doc.add_paragraph()
    centered("ĐỒ ÁN MÔN HỌC", 18, True)
    centered("NGHIÊN CỨU VÀ XÂY DỰNG HỆ THỐNG", 17, True)
    centered("HỖ TRỢ RÀ SOÁT TRƯỜNG HỢP NGHI VẤN", 16, True)
    centered("ĐI SAI LÀN", 16, True)
    centered("Traffic Video Analysis and Flagging of Suspected Wrong-Lane Events", 12)
    doc.add_paragraph()
    centered("NHÓM 5", 14, True)
    for code, name in TEAM:
        centered(f"{name}  —  {code}", 12)
    doc.add_paragraph()
    centered("Giảng viên hướng dẫn: ThS. Phan Đình Duy", 12)
    centered("TP. HỒ CHÍ MINH, 2026", 12, True)
    body_section = doc.add_section(WD_SECTION.NEW_PAGE)
    body_section.top_margin = Cm(3)
    body_section.bottom_margin = Cm(3.5)
    body_section.left_margin = Cm(3.5)
    body_section.right_margin = Cm(2)
    body_section.header_distance = Cm(1.2)
    body_section.footer_distance = Cm(1.2)

    heading(doc, "MỤC LỤC")
    for line, page in [
        ("DANH MỤC HÌNH VẼ", "3"), ("DANH MỤC BẢNG", "3"),
        ("DANH MỤC TỪ VIẾT TẮT", "4"),
        ("TÓM TẮT ĐỒ ÁN", "5"), ("MỞ ĐẦU", "6"),
        ("CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI", "7"),
        ("CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ DỮ LIỆU", "8"),
        ("CHƯƠNG 3. PHÂN TÍCH VÀ THIẾT KẾ HỆ THỐNG", "10"),
        ("CHƯƠNG 4. QUÁ TRÌNH THỬ NGHIỆM VÀ KẾT QUẢ", "12"),
        ("CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", "14"),
        ("TÀI LIỆU THAM KHẢO", "16"),
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.tab_stops.add_tab_stop(Cm(15.2), WD_TAB_ALIGNMENT.RIGHT)
        set_run_font(p.add_run(f"{line}\t{page}"), 11)
    doc.add_page_break()
    heading(doc, "DANH MỤC HÌNH VẼ")
    p = doc.add_paragraph("Hình 3.1. Luồng xử lý hệ thống")
    p.paragraph_format.tab_stops.add_tab_stop(Cm(15.2), WD_TAB_ALIGNMENT.RIGHT)
    set_run_font(p.add_run("\t10"), 11)
    heading(doc, "DANH MỤC BẢNG")
    for caption, page in [
        ("Bảng 1.1. Thành viên thực hiện", "7"),
        ("Bảng 1.2. Yêu cầu hệ thống", "7"),
        ("Bảng 2.1. Diễn giải chỉ số đánh giá", "9"),
        ("Bảng 3.1. Các lượt thử và kết luận", "11"),
        ("Bảng 4.1. Kết quả phát hiện phương tiện với mô hình FP32", "12"),
        ("Bảng 4.2. Kết quả thu nhận video trực tiếp", "13"),
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.tab_stops.add_tab_stop(Cm(15.2), WD_TAB_ALIGNMENT.RIGHT)
        set_run_font(p.add_run(f"{caption}\t{page}"), 11)
    doc.add_page_break()
    heading(doc, "DANH MỤC TỪ VIẾT TẮT")
    add_table(doc, ["Viết tắt", "Giải thích"], [
        ["AI", "Trí tuệ nhân tạo"],
        ["API", "Giao diện lập trình ứng dụng"],
        ["AP", "Độ chính xác trung bình của phát hiện cho một lớp (diện tích dưới đường cong độ chính xác dự đoán–tỷ lệ phát hiện)"],
        ["ARM64", "Kiến trúc xử lý ARM 64-bit"],
        ["COCO", "Bộ dữ liệu ảnh Common Objects in Context"],
        ["CPU", "Bộ xử lý trung tâm"],
        ["CSV", "Tệp dữ liệu phân tách bằng dấu phẩy"],
        ["F1", "Trung bình điều hòa của độ chính xác dự đoán (Precision) và tỷ lệ phát hiện (Recall)"],
        ["FIFO", "Hàng đợi vào trước ra trước"],
        ["FP32", "Số thực dấu phẩy động 32 bit"],
        ["F1@0,25", "F1 tính tại ngưỡng tin cậy 0,25"],
        ["FPS", "Số khung hình xử lý mỗi giây"],
        ["GPU", "Bộ xử lý đồ họa"],
        ["HLS", "HTTP Live Streaming, giao thức truyền phát video qua HTTP"],
        ["HTTP", "Giao thức truyền tải siêu văn bản"],
        ["IoU", "Tỷ lệ phần giao trên phần hợp của hai khung bao"],
        ["MAPE", "Sai số phần trăm tuyệt đối trung bình"],
        ["mAP", "Trung bình AP qua các lớp tại một hoặc nhiều ngưỡng giao trên hợp (IoU)"],
        ["MIO-TCD", "Bộ dữ liệu định vị phương tiện MIO-TCD"],
        ["ONNX", "Định dạng trao đổi mô hình mạng nơ-ron mở"],
        ["PTS", "Dấu thời gian trình chiếu của từng khung hình"],
        ["QEMU", "Trình giả lập phần cứng và hệ thống"],
        ["RAM", "Bộ nhớ truy cập ngẫu nhiên"],
        ["ROI", "Vùng quan tâm trong khung hình"],
        ["TLS", "Bảo mật tầng truyền tải"],
        ["URL", "Địa chỉ tài nguyên trên mạng"],
    ], [3.2, 12])
    doc.add_page_break()
    heading(doc, "TÓM TẮT ĐỒ ÁN")
    add_body(doc, "Hệ thống phân tích video giao thông để tìm các trường hợp nghi vấn đi sai làn. Người dùng xác định làn đường và loại xe được phép theo từng camera. Mô hình phát hiện đối tượng YOLO11n phát hiện và phân loại sáu loại phương tiện. Bộ theo dõi ByteTrack duy trì mã theo dõi của từng xe qua các khung hình. Khi xe đi vào làn không phù hợp đủ lâu, hệ thống gắn cờ và xuất đoạn video cùng tệp CSV để người dùng kiểm tra.")
    add_body(doc, "Trên tập xác thực gồm 1.053 ảnh, lần tinh chỉnh thứ nhất, ở định dạng số thực dấu phẩy động 32 bit (FP32), đạt mAP50–95 (trung bình AP qua các lớp và ngưỡng giao trên hợp) là 0,4184 và F1 (trung bình điều hòa giữa độ chính xác dự đoán và tỷ lệ phát hiện) là 0,7591 tại ngưỡng tin cậy 0,25. Lượt thử D, học thêm năm vòng, có sai số đếm theo lớp cao hơn. Trong phép đo video trực tiếp riêng trên máy tính có bộ xử lý đồ họa (GPU) RTX 3060, hệ thống giải mã 30,53 khung hình/giây và xử lý 29,49 khung hình/giây. Một số khung hình và ảnh bằng chứng bị loại do giới hạn bộ nhớ đệm.")
    add_body(doc, "Kết quả chỉ phản ánh các điều kiện đã đo. Chưa có bộ nhãn chuẩn toàn đoạn để đánh giá sự kiện vi phạm. Hiệu năng trên thiết bị Raspberry Pi 5 thật chưa được xác nhận. Hệ thống không dùng làm căn cứ xử phạt.")
    doc.add_page_break()

    heading(doc, "MỞ ĐẦU")
    heading(doc, "Bối cảnh và lý do chọn đề tài", 2)
    add_body(doc, "Camera giao thông tạo ra lượng video lớn. Rà soát thủ công tốn thời gian và khó duy trì liên tục. Thị giác máy tính có thể lọc video, theo dõi xe và lưu đoạn cần người xem xét. Bài toán sai làn phụ thuộc vào góc camera, vạch kẻ và quy định từng tuyến đường. Vì vậy cấu hình cần được xác định theo từng nguồn video thay vì xem một thiết lập là phổ quát.")
    heading(doc, "Mục tiêu", 2)
    for item in [
        "Xây dựng quy trình phát hiện sáu loại phương tiện và theo dõi mã theo dõi của từng xe theo thời gian.",
        "Cho phép hiệu chỉnh hai đa giác làn và danh sách loại xe được phép theo camera; gắn cờ khi xe đi sai làn kéo dài qua ngưỡng cấu hình.",
        "Cung cấp ứng dụng web minh họa và lõi C++ dùng định dạng ONNX có thể chạy trên kiến trúc x86_64 và ARM64.",
        "Đánh giá riêng chất lượng phát hiện phương tiện và tốc độ xử lý video trực tiếp.",
    ]:
        add_bullet(doc, item)
    heading(doc, "Phạm vi và giới hạn", 2)
    add_body(doc, "Nghiên cứu tập trung vào video ban ngày và cấu hình làn cố định theo camera. Sáu lớp gồm bicycle (xe đạp) · bus (xe buýt) · car (ô tô) · motorbike (xe máy) · truck (xe tải) · van (xe van). Hệ thống không nhận diện biển số hoặc tốc độ. Hệ thống cũng không phát hiện xe đi ngược chiều, không tự tìm vạch làn và không xử phạt. Mô hình được lựa chọn bằng tập xác thực. Chưa có nhãn toàn đoạn để đánh giá độ chính xác và độ bao phủ của sự kiện.")
    heading(doc, "Cấu trúc báo cáo", 2)
    add_body(doc, "Chương 1 trình bày bài toán và phạm vi. Chương 2 giới thiệu mô hình, dữ liệu và chỉ số. Chương 3 mô tả kiến trúc cùng quy trình tinh chỉnh. Chương 4 tổng hợp thực nghiệm. Chương 5 nêu kết luận, hạn chế và hướng phát triển.")

    heading(doc, "CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI").paragraph_format.page_break_before = True
    add_table(
        doc, ["Mã số sinh viên", "Thành viên"], [[m, n] for m, n in TEAM],
        [3.2, 12.3], "Bảng 1.1. Thành viên thực hiện",
    )
    heading(doc, "Bài toán", 2)
    add_body(doc, "Đầu vào là khung hình video. Bộ phát hiện tạo khung bao (hộp giới hạn), loại phương tiện và điểm tin cậy. Bộ theo dõi nối các lần phát hiện theo thời gian thành mã theo dõi. Quy tắc kiểm tra làn dùng tâm cạnh đáy khung bao để xác định đa giác làn, đối chiếu loại xe được phép rồi gắn cờ nếu trạng thái không phù hợp kéo dài quá ngưỡng cấu hình. Kết quả là trường hợp nghi vấn kèm đoạn video hoặc tệp CSV; đây không phải kết luận pháp lý.")
    heading(doc, "Yêu cầu hệ thống", 2)
    add_table(doc, ["Nhóm", "Yêu cầu"], [
        ["Chức năng", "Nhận video từ tệp hoặc nguồn trực tiếp; hiệu chỉnh làn; phát hiện và theo dõi xe; gắn cờ chuỗi sai làn; xuất đoạn video và tệp CSV."],
        ["Hiệu năng", "Giữ hàng đợi vào trước ra trước (FIFO) có giới hạn; đo riêng tốc độ giải mã và tốc độ xử lý; báo khung hình bị bỏ và bằng chứng chưa đầy đủ."],
        ["Tính tái lập", "Lưu cấu hình chạy, trọng số mô hình, phân chia dữ liệu, giá trị băm kiểm tra (checksum), nhật ký và quy trình đo."],
        ["An toàn diễn giải", "Không coi sự kiện nghi vấn là vi phạm đã xác minh; không tự động xử phạt."],
    ], [3.5, 12], "Bảng 1.2. Yêu cầu hệ thống")

    heading(doc, "CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ DỮ LIỆU").paragraph_format.page_break_before = True
    heading(doc, "Nghiên cứu liên quan", 2)
    add_body(doc, "Các bộ phát hiện một giai đoạn được dùng rộng rãi khi hệ thống cần cân bằng tốc độ và độ chính xác. YOLO11 là một họ mô hình phát hiện đối tượng được công bố trong bộ công cụ Ultralytics [1]. ByteTrack ghép các khung bao phát hiện ở nhiều mức tin cậy để duy trì quỹ đạo, kể cả khi một số lần phát hiện có điểm thấp [2]. Nghiên cứu này kết hợp hai thành phần đó với quy tắc kiểm tra làn cấu hình theo camera; không tuyên bố đề xuất thuật toán phát hiện hoặc theo dõi mới.")
    add_body(doc, "Một khóa luận tại Trường Đại học Công nghệ Thông tin báo cáo YOLO11n bốn lớp chạy trên Raspberry Pi 5 bằng môi trường suy luận OpenVINO [6]. Các số khung hình/giây trong tài liệu này được dùng làm mốc tham khảo, không phải kết quả có thể so sánh trực tiếp: số lớp, môi trường thực thi và quy trình đo khác nhau.")
    heading(doc, "Phát hiện đối tượng YOLO11n", 2)
    add_body(doc, "YOLO là bộ phát hiện một giai đoạn: một lần suy luận dự đoán khung bao và loại đối tượng. Mô hình YOLO11n được chọn vì kích thước gọn và hỗ trợ xuất sang định dạng ONNX [1]. Sáu lớp được ánh xạ về nhóm xe dùng trong quy tắc kiểm tra làn. Chỉ số mAP là độ chính xác trung bình của phát hiện qua nhiều ngưỡng trùng khớp. mAP50–95 lấy trung bình chỉ số AP (độ chính xác trung bình) tại các ngưỡng IoU (tỷ lệ phần giao trên phần hợp của hai khung bao) từ 0,50 đến 0,95; cách đo này nghiêm ngặt hơn mAP50.")
    heading(doc, "Theo dõi ByteTrack", 2)
    add_body(doc, "ByteTrack kết hợp các lần phát hiện ở nhiều mức tin cậy để nối quỹ đạo qua các khung hình [2]. Mã theo dõi giúp gom vị trí của cùng một xe theo thời gian. Việc đổi mã, bị che khuất hoặc phát hiện sai vẫn có thể ảnh hưởng đến quy tắc kiểm tra làn; vì vậy chuỗi sự kiện nghi vấn cần được người xem xét.")
    heading(doc, "Dữ liệu và phân chia", 2)
    add_body(doc, "Tập dữ liệu gốc từ Kaggle có 9.440 ảnh thuộc bảy lớp [3]. Lớp rickshaw (xe kéo) được loại bỏ để giữ sáu lớp. Phân chia ban đầu gồm 7.517 ảnh huấn luyện, 1.057 ảnh xác thực và 810 ảnh kiểm thử. Đợt bổ sung dữ liệu thứ nhất (mã T1) thêm 900 ảnh từ bộ dữ liệu MIO-TCD vào tập huấn luyện [4]. Đợt rà soát dữ liệu (mã Fix3) trong thư mục results/fix3 phát hiện ảnh trùng từng byte và giữ lại 1.053 ảnh xác thực với 3.027 khung bao nhãn. Tập kiểm thử không được dùng để chọn mô hình. Ảnh gần trùng hoặc cùng phiên quay chưa được rà soát toàn bộ.")
    add_body(doc, "Nguồn MIO-TCD Localization được ghi nhận theo giấy phép CC BY-NC-SA 4.0. Việc phân phối dữ liệu phái sinh cần tuân thủ điều kiện phi thương mại và chia sẻ tương tự.")
    heading(doc, "Chỉ số", 2)
    add_table(doc, ["Chỉ số", "Ý nghĩa trong báo cáo"], [
        ["Tỷ lệ đúng (Precision)", "Tỷ lệ phát hiện ghép đúng trong tổng số phát hiện tại ngưỡng vận hành."],
        ["Tỷ lệ phát hiện (Recall)", "Tỷ lệ khung bao nhãn chuẩn được phát hiện tại ngưỡng vận hành."],
        ["F1", "Trung bình điều hòa của tỷ lệ đúng và tỷ lệ phát hiện; dùng ngưỡng tin cậy 0,25 và IoU ≥ 0,50."],
        ["mAP50–95", "Trung bình AP tại các ngưỡng IoU từ 0,50 đến 0,95; khác với F1."],
        ["MAPE đếm", "Trung bình theo lớp của sai số đếm tuyệt đối chia số lượng nhãn chuẩn; thấp hơn tốt hơn."],
        ["FPS", "Số khung hình mỗi giây; cần nêu rõ là tốc độ giải mã, xử lý, suy luận hay toàn quy trình."],
    ], [3.5, 12], "Bảng 2.1. Diễn giải chỉ số đánh giá")

    heading(doc, "CHƯƠNG 3. PHÂN TÍCH VÀ THIẾT KẾ HỆ THỐNG").paragraph_format.page_break_before = True
    heading(doc, "Kiến trúc tổng thể", 2)
    picture = doc.add_picture(str(DIAGRAMS / "so-do-khoi-doc.png"), width=Cm(10.2))
    picture._inline.docPr.set("descr", FLOW_DESCRIPTION)
    figure = doc.paragraphs[-1]
    figure.alignment = WD_ALIGN_PARAGRAPH.CENTER
    figure.paragraph_format.first_line_indent = Cm(0)
    figure.paragraph_format.keep_with_next = True
    p = doc.add_paragraph("Hình 3.1. Luồng xử lý hệ thống (các đa giác làn được hiệu chỉnh theo camera).")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    for r in p.runs:
        set_run_font(r, 10, False, GRAY)
    add_body(doc, "Hình 3.1 trình bày năm bước xử lý. Người dùng xác định làn đường trên giao diện web. YOLO11n phát hiện và phân loại xe. Thuật toán ByteTrack duy trì mã theo dõi cho từng phương tiện. Hệ thống đối chiếu loại xe với quy định của làn, gắn cờ trường hợp nghi vấn rồi xuất kết quả để kiểm tra.")
    heading(doc, "Quy tắc kiểm tra làn và sự kiện", 2)
    add_body(doc, "Mỗi camera có đa giác làn và danh sách loại xe được phép. Quy tắc xác định làn từ điểm đại diện ở đáy khung bao. Sự kiện chỉ được gắn cờ khi trạng thái đi sai làn kéo dài qua ngưỡng cấu hình. Chuỗi bị ngắt khi dấu thời gian trình chiếu (PTS) lùi, mất kết nối hoặc khoảng trống vượt ngưỡng. Vùng quan tâm (ROI) chưa bật mặc định. Đa giác không tự thích nghi khi phối cảnh hoặc vị trí camera thay đổi.")
    add_body(doc, "FastAPI quản lý tác vụ thu nhận video. Nguồn video qua mạng ưu tiên PyAV do OpenCV/FFmpeg không xác minh được chứng chỉ bảo mật TLS trong môi trường thử nghiệm. Lõi C++17 sử dụng ONNX Runtime và OpenCV [5].")
    heading(doc, "Tinh chỉnh và lựa chọn mô hình", 2)
    add_body(doc, "Các lượt thử A, B và C khảo sát ảnh hưởng của dữ liệu bổ sung và tốc độ học. Lần tinh chỉnh thứ nhất được chọn trên tập xác thực ban đầu. Lượt D tiếp tục tinh chỉnh từ mô hình này trên dữ liệu đã lọc ảnh trùng. Hai mô hình được xuất sang ONNX ở định dạng FP32 để đánh giá trên cùng tập ảnh [7].")
    add_table(doc, ["Lượt", "Can thiệp", "Kết luận"], [
        ["Mô hình ban đầu", "Từ bộ dữ liệu COCO sang sáu lớp; điểm xuất phát.", "Mốc so sánh ban đầu."],
        ["Lượt thử A", "Tập huấn luyện gốc, bộ tối ưu AdamW, tốc độ học 0,001.", "F1 tăng nhưng MAPE cao hơn mô hình được chọn."],
        ["Lượt thử B", "Bổ sung 900 ảnh MIO-TCD, tốc độ học 0,001.", "MAPE giảm; F1 và mAP chưa vượt mô hình được chọn."],
        ["Lượt thử C", "Dữ liệu phiên bản v2, tốc độ học 0,0003.", "Một số lớp cải thiện; tổng thể chưa vượt mô hình được chọn."],
        ["Lần tinh chỉnh thứ nhất", "100 vòng huấn luyện trên dữ liệu gốc; giữ trọng số.", "Mô hình được chọn bằng tập xác thực."],
        ["Lượt thử D", "Tinh chỉnh từ mô hình được chọn trong 5 vòng, tốc độ học 0,00005.", "MAPE cao hơn mô hình được chọn trên tập xác thực đã lọc."],
    ], [2.4, 6.5, 6.5], "Bảng 3.1. Các lượt thử và kết luận")

    heading(doc, "CHƯƠNG 4. QUÁ TRÌNH THỬ NGHIỆM VÀ KẾT QUẢ").paragraph_format.page_break_before = True
    heading(doc, "Đánh giá bộ phát hiện phương tiện", 2)
    add_body(doc, "Lần tinh chỉnh thứ nhất và lượt thử D chạy bằng ONNX Runtime trên bộ xử lý trung tâm (CPU), với đầu vào 640 × 640. Tập xác thực sau khi loại ảnh trùng gồm 1.053 ảnh và 3.027 khung bao nhãn. F1 được tính gộp trên toàn bộ lớp tại ngưỡng tin cậy 0,25 và ngưỡng giao trên hợp (IoU) 0,50. MAPE đo sai số đếm trung bình theo lớp trên tập ảnh [7].")
    add_table(doc, ["Mô hình", "mAP50", "mAP50–95", "F1@0,25", "MAPE", "Kích thước"], [
        ["Lần tinh chỉnh thứ nhất · FP32", "0,6393", "0,4184", "0,7591", "0,0511", "10,67 MB"],
        ["Lượt thử D · FP32", "0,6408", "0,4184", "0,7591", "0,0555", "10,67 MB"],
    ], [2.6, 2.2, 3, 2.3, 2.3, 3.1], "Bảng 4.1. Kết quả phát hiện phương tiện với mô hình FP32")
    add_body(doc, "Theo Bảng 4.1, lượt thử D có mAP50 cao hơn lần tinh chỉnh thứ nhất. Khi làm tròn đến bốn chữ số thập phân, hai mô hình có cùng mAP50–95 và F1. Sai số đếm của lần tinh chỉnh thứ nhất thấp hơn lượt D (5,11% so với 5,55%); chưa đủ căn cứ để thay mô hình được chọn.")
    add_body(doc, "Với lần tinh chỉnh thứ nhất, 20.000 lượt lấy mẫu lại theo ảnh bằng phương pháp lấy mẫu có hoàn lại (bootstrap) cho khoảng tin cậy 95% của F1 là [0,74384; 0,77421] [7]. Khoảng này chỉ phản ánh biến thiên giữa các ảnh trong tập xác thực. Chưa có đánh giá độc lập trên tập kiểm thử hoặc qua nhiều lần huấn luyện với các hạt giống ngẫu nhiên khác nhau.")
    add_body(doc, "Các chỉ số trên đánh giá khả năng phát hiện phương tiện trong từng ảnh. Để đánh giá sự kiện đi sai làn, cần đối chiếu quỹ đạo và thời gian xe ở trong làn với nhãn chuẩn trên toàn bộ video.")
    heading(doc, "Video trực tiếp và nguồn thu nhận", 2).paragraph_format.page_break_before = True
    add_body(doc, "Phép đo video trực tiếp dùng mô hình sau lần tinh chỉnh thứ nhất ở định dạng PyTorch trên máy tính có bộ xử lý đồ họa (GPU) RTX 3060 [7]. Độ bao phủ trong Bảng 4.2 là tỷ lệ khung hình đã xử lý trên tổng số khung hình đã giải mã trong cửa sổ đo.")
    add_table(doc, ["Nguồn", "FPS giải mã", "FPS xử lý", "Độ bao phủ", "Ghi chú"], [
        ["Camera HLS", "30,53", "29,49", "96,60%", "123,48 giây; 124 khung hình bị bỏ khi suy luận; 1.818 lượt lưu ảnh bằng chứng bị loại."],
        ["Phát lại HLS theo thời gian", "29,80", "27,32", "91,69%", "65,43 giây; 162 khoảng trống khi suy luận."],
        ["Ba địa chỉ URL của ứng dụng", "—", "—", "—", "598/600/240 khung hình nhận trong cửa sổ thử; không ghi nhận mất kết nối hoặc khung hình bị bỏ."],
    ], [2.9, 2.1, 2.1, 2.1, 6.3], "Bảng 4.2. Kết quả thu nhận video trực tiếp")
    add_body(doc, "Dấu gạch ngang chỉ các phép đo ngắn có thể đọc cả dữ liệu đã lưu trong bộ đệm, nên không dùng để ước lượng FPS ổn định. Nguồn thứ tư là tệp ngoại tuyến nhưng vẫn có video ghi sẵn.")
    add_body(doc, "Trong 123,48 giây, hệ thống xử lý 3.642 trong số 3.770 khung hình đã giải mã. Có 124 khung hình bị bỏ và 4 khung hình còn trong hàng đợi khi kết thúc phép đo. Do giới hạn bộ nhớ, 21 đoạn video xuất ra có thể thiếu hình ảnh. Số đoạn video không cho biết số vi phạm đã được xác minh.")
    heading(doc, "Triển khai ARM64 và giới hạn phép đo", 2)
    add_body(doc, "Lõi C++ dùng ONNX được biên dịch cho ARM64 và kiểm tra trên trình giả lập QEMU với bốn nhân ảo Cortex-A76 và 4 GB RAM. Cấu hình tám nhân ảo và 8 GB RAM chỉ dùng để tăng tốc giả lập. Mốc 3,79 khung hình/giây trên Raspberry Pi 5 trong tài liệu [6] dùng YOLO11n bốn lớp, định dạng FP32 và OpenVINO. Hiệu năng của mô hình sáu lớp trên thiết bị thật vẫn cần được đo trực tiếp.")

    heading(doc, "CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN").paragraph_format.page_break_before = True
    heading(doc, "Kết luận", 2)
    add_body(doc, "Hệ thống hỗ trợ xác định làn đường, phân loại và theo dõi phương tiện để gắn cờ trường hợp có dấu hiệu đi sai làn. Mô hình sau lần tinh chỉnh thứ nhất ở định dạng FP32 đạt F1 là 0,7591 trên tập xác thực. Thử nghiệm video trực tiếp trên máy tính có GPU RTX 3060 đạt tốc độ xử lý 29,49 khung hình/giây trong 123,48 giây. Các đoạn video xuất ra có thể thiếu khung hình và cần được kiểm tra thủ công.")
    heading(doc, "Hạn chế", 2)
    for item in [
        "Tập dữ liệu mất cân bằng; xe tải và xe van có ít mẫu hơn.",
        "Chưa có video toàn đoạn gán nhãn để tính tỷ lệ đúng (Precision), tỷ lệ phát hiện (Recall) và F1 cho sự kiện.",
        "Đa giác làn cần hiệu chỉnh thủ công; góc camera hoặc biển báo sai cấu hình có thể làm quy tắc kiểm tra làn sai.",
        "Phương pháp lấy mẫu có hoàn lại (bootstrap) không thay thế việc lặp lại huấn luyện theo nhiều hạt giống ngẫu nhiên, tập kiểm thử độc lập hoặc đánh giá trên miền dữ liệu khác.",
        "Chưa đo tải kéo dài 30 phút hoặc 2 giờ, điện năng, nhiệt độ hay mô hình trên Raspberry Pi 5 thật.",
        "Thu nhận video trực tiếp có thể bỏ khung hình và giới hạn ảnh bằng chứng; đoạn video có thể chưa đầy đủ.",
    ]:
        add_bullet(doc, item)
    heading(doc, "Hướng phát triển", 2)
    for item in [
        "Tạo bộ video gán nhãn chuẩn theo camera, gồm nhãn làn và sự kiện, rồi đánh giá theo quy trình không biết trước nhãn (đánh giá mù).",
        "Lặp lại quá trình tinh chỉnh với nhiều hạt giống ngẫu nhiên và đánh giá mô hình đã chọn trên tập kiểm thử độc lập.",
        "Đo trên Raspberry Pi 5 thật: thông lượng, độ trễ phân vị 95 (p95), RAM, điện năng, nhiệt độ và thời gian chạy dài.",
        "Cải thiện độ bền lưu bằng chứng, đồng bộ dấu thời gian PTS và hiển thị rõ trạng thái đoạn video chưa đầy đủ.",
        "Mở rộng hiệu chỉnh và kiểm tra tình trạng camera; chỉ nghiên cứu phân đoạn làn khi có dữ liệu và nhu cầu.",
    ]:
        add_bullet(doc, item)

    heading(doc, "TÀI LIỆU THAM KHẢO").paragraph_format.page_break_before = True
    refs = [
        "[1] G. Jocher et al., “Ultralytics YOLO11,” Ultralytics, 2024. https://github.com/ultralytics/ultralytics",
        "[2] Y. Zhang et al., “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” ECCV, 2022. https://arxiv.org/abs/2110.06864",
        "[3] D. Shah, “Vehicle Detection Dataset,” Kaggle. https://www.kaggle.com/datasets/daudshah/vehicle-detection-dataset",
        "[4] MIO-TCD Localization, bộ dữ liệu định vị phương tiện, giấy phép CC BY-NC-SA 4.0.",
        "[5] Microsoft, “ONNX Runtime documentation,” https://onnxruntime.ai/docs/",
        "[6] Trần Lê Minh Đăng và Lê Hữu Đạt, khóa luận tham chiếu YOLO11n 4 lớp trên Raspberry Pi 5, Trường Đại học Công nghệ Thông tin, 2025.",
        "[7] Kết quả thực nghiệm của đề tài, thư mục results/fix3/: val/ft1_fp32.json, val/D_fp32.json, uncertainty.json, live_comparison.csv và camera_hls_metrics.json, truy cập 27/12/2026.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.5)
        p.paragraph_format.first_line_indent = Cm(-0.5)
        set_run_font(p.add_run(ref), 10.5)
    OUT.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return out


def set_slide_text(shape, lines: list[str], font_size: int = 21, color: str = "12304A"):
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.05)
    for i, text in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = text
        p.level = 0
        p.space_after = PptPt(12)
        p.font.name = "Aptos"
        p.font.size = PptPt(font_size)
        p.font.color.rgb = PptRGB.from_string(color)


def delete_last_slide(prs: Presentation) -> None:
    slide_id = prs.slides._sldIdLst[-1]
    prs.part.drop_rel(slide_id.rId)
    prs.slides._sldIdLst.remove(slide_id)


def build_presentation(ppt_diagram: Path) -> Path:
    prs = Presentation(SLIDE_TEMPLATE)
    while len(prs.slides) > 12:
        delete_last_slide(prs)
    slides = list(prs.slides)
    # Giữ mẫu UIT, chân trang, bảng màu và bố cục 16:9 của trường.
    title = slides[0]
    set_slide_text(title.shapes[2], ["TRÍ TUỆ NHÂN TẠO CHO HỆ THỐNG NHÚNG"], 26)
    set_slide_text(title.shapes[3], ["HỆ THỐNG HỖ TRỢ RÀ SOÁT", "TRƯỜNG HỢP NGHI VẤN SAI LÀN"], 27)
    set_slide_text(title.shapes[4], [
        "GVHD: ThS. Phan Đình Duy",
        "Nhóm 5",
        "Lê Vân Anh · Bùi Thi Hoàng · Trương Nam Anh",
        "Ngô Thị Vân Giang · Huỳnh Trường An",
    ], 17)

    set_slide_text(slides[1].shapes[2], [
        "1. TỔNG QUAN ĐỀ TÀI", "2. CƠ SỞ LÝ THUYẾT VÀ DỮ LIỆU",
        "3. PHÂN TÍCH VÀ THIẾT KẾ", "4. THỬ NGHIỆM VÀ KẾT QUẢ",
        "5. KẾT LUẬN · HẠN CHẾ · HƯỚNG PHÁT TRIỂN",
    ], 22)
    slide_content = [
        ("1. TỔNG QUAN ĐỀ TÀI", [
            "Gắn cờ trường hợp nghi vấn đi sai làn trong video",
            "YOLO11n 6 lớp · ByteTrack · quy tắc làn theo camera",
            "Sản phẩm: ứng dụng web minh họa + lõi C++17/ONNX",
            "Không tự xử phạt; thiếu nhãn chuẩn sự kiện đầy đủ",
        ], 22),
        ("2. CƠ SỞ VÀ DỮ LIỆU", [
            "YOLO11n phát hiện khung bao và loại phương tiện",
            "ByteTrack nối các lần phát hiện thành mã theo dõi",
            "Đa giác làn và danh sách loại xe cho phép cấu hình theo camera",
            "Tập xác thực sạch: 1.053 ảnh sau rà soát",
            "mAP: chất lượng phát hiện · F1: cân bằng đúng/phát hiện · MAPE: sai số đếm · FPS: tốc độ",
        ], 21),
        ("3. PHÂN TÍCH VÀ THIẾT KẾ", [f"{i}. {step}" for i, step in enumerate(STEPS, 1)], 20),
        ("3.1 KIẾN TRÚC XỬ LÝ", [], 20),
        ("3.2 TRIỂN KHAI PHẦN MỀM", [
            "C++17 + ONNX Runtime + OpenCV",
            "ARM64 (ARM 64 bit) kiểm tra bằng trình giả lập QEMU Cortex-A76",
            "Chưa đo hiệu năng Raspberry Pi 5 thật",
            "QEMU xác minh chức năng, không đại diện tốc độ phần cứng",
            "Ứng dụng web dùng FastAPI; thu nhận qua mạng ưu tiên PyAV",
        ], 20),
        ("3.3 TINH CHỈNH MÔ HÌNH", [
            "A, B và C khảo sát tốc độ học và dữ liệu bổ sung",
            "B và C dùng thêm 900 ảnh MIO-TCD khi huấn luyện",
            "Lần tinh chỉnh thứ nhất được chọn trên tập xác thực",
            "Lượt thử D tiếp tục tinh chỉnh thêm 5 vòng",
            "So sánh hai bản ONNX FP32 (số thực dấu phẩy động 32 bit) trên 1.053 ảnh",
        ], 19),
        ("4. KẾT QUẢ PHÁT HIỆN PHƯƠNG TIỆN", [
            "ONNX Runtime trên CPU · FP32 · đầu vào 640×640",
            "Lần tinh chỉnh thứ nhất: mAP50 0,6393 · mAP50–95 0,4184 · F1 0,7591",
            "Lượt thử D: mAP50 0,6408 · mAP50–95 0,4184 · F1 0,7591",
            "MAPE (sai số đếm theo lớp): lần thứ nhất 5,11% · lượt thử D 5,55%",
            "Giữ lần tinh chỉnh thứ nhất. Chưa đánh giá trên tập kiểm thử độc lập.",
        ], 18),
        ("4. XỬ LÝ VIDEO TRỰC TIẾP", [
            "Camera HLS · mô hình được chọn trên GPU RTX 3060 · 123,48 giây",
            "Giải mã 30,53 · xử lý 29,49 khung hình/giây",
            "Xử lý 3.642/3.770 khung hình (96,60%)",
            "Bỏ 124 khung hình và 1.818 lượt lưu ảnh bằng chứng bị loại",
            "21 đoạn video cần kiểm tra, có thể thiếu khung hình",
        ], 18),
        ("5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", [
            "Đã xây dựng bộ phát hiện · bộ theo dõi · quy tắc làn · ứng dụng web · lõi C++/ONNX",
            "Mô hình được chọn đạt F1 0,7591 khi phát hiện phương tiện",
            "Hạn chế: hiệu chỉnh thủ công · thiếu nhãn chuẩn sự kiện",
            "Chưa đo Raspberry Pi 5 thật, tải dài, điện năng và nhiệt độ",
            "Tiếp theo: gán nhãn video · lặp theo hạt giống · kiểm thử thiết bị thật",
            "Nguồn: YOLO11 · ByteTrack · Kaggle · MIO-TCD · ONNX Runtime",
        ], 17),
    ]
    for slide, (title_text, body, size) in zip(slides[2:11], slide_content):
        set_slide_text(slide.shapes[0], [title_text], 23)
        set_slide_text(slide.shapes[1], body, size)
    # Thay vùng giữ chỗ sơ đồ ở slide 6 bằng sơ đồ kiến trúc dự án.
    arch_slide = slides[5]
    arch_slide.shapes._spTree.remove(arch_slide.shapes[1]._element)
    image_path = ppt_diagram.with_suffix(".png")
    picture = arch_slide.shapes.add_picture(str(image_path), Inches(0.9), Inches(2.05), width=Inches(11.5))
    picture._element.nvPicPr.cNvPr.set("descr", FLOW_DESCRIPTION)
    set_slide_text(slides[11].shapes[2], ["HỎI VÀ ĐÁP"], 34)
    out = OUT / "thuyet-trinh.pptx"
    prs.save(out)
    return out


def build_talk_track() -> Path:
    path = OUT / "loi-thuyet-trinh-va-faq.md"
    text = """# Lời thuyết trình và câu hỏi thường gặp (FAQ) — Hệ thống hỗ trợ rà soát trường hợp nghi vấn đi sai làn

## Lời nói theo 12 slide

### 1. Mở đầu
    Kính chào thầy. Nhóm 5 trình bày đề tài về hệ thống hỗ trợ phân tích video giao thông và gắn cờ trường hợp nghi vấn đi sai làn. Nhóm gồm Lê Vân Anh, Bùi Thi Hoàng, Trương Nam Anh, Ngô Thị Vân Giang và Huỳnh Trường An; giảng viên hướng dẫn là ThS. Phan Đình Duy.

### 2. Nội dung
Bài trình bày gồm bài toán, cơ sở lý thuyết, thiết kế hệ thống, kết quả thử nghiệm và hướng phát triển.

### 3. Tổng quan
Camera giao thông tạo ra nhiều video, việc xem thủ công khó mở rộng. Mục tiêu là tự động phát hiện, theo dõi phương tiện, đối chiếu với cấu hình làn rồi tạo đoạn video cho người kiểm tra. Đây là công cụ nghiên cứu, không tự đưa ra quyết định xử phạt.

### 4. Cơ sở và dữ liệu
Mô hình phát hiện đối tượng YOLO11n phát hiện sáu loại xe; bộ theo dõi ByteTrack duy trì mã theo dõi qua các khung hình. Đa giác làn được hiệu chỉnh theo camera cùng danh sách loại xe được phép. Nhóm rà soát phân chia dữ liệu và dùng tập xác thực để chọn mô hình; chỉ số của bộ phát hiện không đại diện trực tiếp cho độ chính xác của sự kiện.

### 5. Luồng xử lý
Quy trình gồm năm bước. Đầu tiên, người dùng xác định làn đường cho từng camera. YOLO11n phát hiện và phân loại phương tiện. ByteTrack nối các vị trí của cùng một xe qua nhiều khung hình. Tiếp theo, quy tắc kiểm tra làn đối chiếu loại xe với quy định của làn và gắn cờ trường hợp nghi vấn. Cuối cùng, hệ thống xuất kết quả dưới dạng đoạn video và tệp CSV (tệp dữ liệu phân tách bằng dấu phẩy).

### 6. Kiến trúc
Trên sơ đồ, làn đường được xác định bằng các đa giác do người dùng vẽ. Hệ thống lấy tâm cạnh dưới của khung bao làm điểm đại diện cho xe. Chỉ khi xe ở làn không phù hợp đủ lâu thì sự kiện mới được gắn cờ và đoạn video mới được xuất để kiểm tra.

### 7. Triển khai
Ứng dụng web dùng FastAPI; lõi viết bằng C++17 với ONNX Runtime và OpenCV. Bản ARM64 (kiến trúc ARM 64 bit) được kiểm tra trong trình giả lập QEMU. QEMU chỉ chứng minh khả năng chạy và chức năng; nhóm chưa đo hiệu năng trên Raspberry Pi 5 thật.

### 8. Tinh chỉnh mô hình
Các lượt thử A, B và C khảo sát tốc độ học và dữ liệu bổ sung. B và C dùng thêm 900 ảnh từ bộ dữ liệu MIO-TCD trong tập huấn luyện. Sau khi chọn lần tinh chỉnh thứ nhất trên tập xác thực, nhóm huấn luyện thêm năm vòng để tạo lượt thử D. Hai mô hình được xuất sang ONNX ở định dạng FP32 (số thực dấu phẩy động 32 bit).

### 9. Kết quả phát hiện phương tiện
Trên cùng 1.053 ảnh xác thực đã lọc trùng, lần tinh chỉnh thứ nhất và lượt thử D đều đạt mAP50–95 (trung bình AP qua các lớp và ngưỡng giao trên hợp) là 0,4184 và F1 (trung bình điều hòa giữa độ chính xác dự đoán và tỷ lệ phát hiện) là 0,7591 khi làm tròn đến bốn chữ số thập phân. Lượt D có mAP50 nhỉnh hơn, nhưng sai số đếm theo lớp của lần tinh chỉnh thứ nhất thấp hơn: 5,11% so với 5,55%. Nhóm giữ lần tinh chỉnh thứ nhất. Các chỉ số này đánh giá bộ phát hiện xe; độ chính xác của sự kiện nghi vấn vẫn cần được đánh giá riêng.

### 10. Video trực tiếp
Trong 123,48 giây, hệ thống dùng mô hình sau lần tinh chỉnh thứ nhất trên máy tính có GPU RTX 3060 đạt tốc độ giải mã 30,53 khung hình/giây và tốc độ xử lý 29,49 khung hình/giây. Hệ thống bỏ 124 khung hình, còn 4 khung hình trong hàng đợi khi dừng đo. Giới hạn bộ nhớ khiến 1.818 lượt lưu ảnh bằng chứng bị loại. Vì vậy, 21 đoạn video xuất ra có thể thiếu hình ảnh và cần được kiểm tra.

### 11. Kết luận
Hệ thống đã có ứng dụng web và lõi C++ dùng ONNX Runtime. Hai giới hạn chính là thiếu video gán nhãn toàn đoạn và chưa đo trên Raspberry Pi 5 thật. Bước tiếp theo là gán nhãn sự kiện, lặp lại quá trình huấn luyện và kiểm tra thiết bị khi chạy liên tục.

### 12. Hỏi đáp
Xin mời thầy đặt câu hỏi. Khi trả lời, nhóm sẽ phân biệt rõ kết quả đo trực tiếp, kết quả trên tập xác thực, ước tính từ QEMU và giả thuyết cần kiểm chứng.

## Câu hỏi thường gặp (FAQ)

**Hệ thống đã chứng minh phát hiện sai làn chính xác chưa?**  
Chưa. Các chỉ số hiện có đánh giá khả năng phát hiện phương tiện. Muốn đánh giá từng sự kiện cần đối chiếu với video đã được gán nhãn toàn đoạn.

**mAP50–95 bằng 0,4184 nghĩa là chính xác 41,84%?**

Không. Đây là trung bình AP (độ chính xác trung bình của phát hiện) qua các ngưỡng IoU (tỷ lệ phần giao trên phần hợp của hai khung bao) từ 0,50 đến 0,95, không phải tỷ lệ dự đoán đúng đơn giản. Cần đọc cùng tỷ lệ đúng (Precision) và tỷ lệ phát hiện (Recall) tại ngưỡng vận hành và quy trình đo.

**Vì sao dùng F1 và MAPE cùng lúc?**  
F1 đánh giá mức khớp giữa khung bao dự đoán và nhãn chuẩn. MAPE (sai số phần trăm tuyệt đối trung bình) đánh giá sai số số lượng theo lớp. Hai chỉ số đo mục tiêu khác nhau; MAPE thấp không đồng nghĩa việc định vị khung bao tốt hơn.

**Vì sao giữ lần tinh chỉnh thứ nhất khi lượt D có mAP50 cao hơn?**

Lượt D đạt mAP50 là 0,6408 so với 0,6393 của lần tinh chỉnh thứ nhất. Tuy nhiên, mAP50–95 và F1 trùng nhau ở mức làm tròn đã báo cáo, còn MAPE của lượt D cao hơn. Cần thêm lần huấn luyện và tập kiểm thử độc lập để đánh giá khả năng khái quát.

**Vì sao không dùng tập kiểm thử để quyết định?**  
Tập kiểm thử cần được giữ độc lập cho lần đánh giá cuối cùng (holdout). Nếu dùng tập này để chọn siêu tham số hoặc mô hình, kết quả sẽ lạc quan hơn và tập kiểm thử không còn độc lập.

**ROI có giữ nguyên tỷ lệ phát hiện (Recall) không?**  
Chưa có đủ nhãn để kết luận. Vùng quan tâm (ROI) được hiệu chỉnh theo camera và có thể bỏ sót xe nếu cấu hình sai. Mặc định hệ thống xử lý toàn bộ khung hình. Trong phép đo tốc độ FP32 mới trên CPU Intel Core i7-12700, cấu hình cắt vùng hai làn ở đầu vào 384×320 (`crop384x320`) đạt 88,64 khung hình/giây so với 40,50 khi xử lý toàn khung hình (gấp 2,19 lần) và cùng khớp 19 trong 27 vị trí xe đánh dấu thủ công; cấu hình mở rộng vùng 10% mỗi phía ở đầu vào 384×320 (`wide384x320`) đạt tốc độ cao nhất 93,87 khung hình/giây nhưng khớp 18 trong 27 vị trí. Các số đo trên lấy từ ba lần lặp trên một video dài 736 khung hình, chỉ phản ánh tốc độ và mức khớp vị trí, không phải độ chính xác phát hiện hành vi đi sai làn.

**Tại sao có tốc độ giải mã và tốc độ xử lý khác nhau?**  
Tốc độ giải mã là số khung hình bộ giải mã nhận được mỗi giây; tốc độ xử lý là số khung hình quy trình xử lý xong mỗi giây. Nếu quy trình xử lý chậm, hàng đợi tăng và khung hình bị bỏ tạo ra khác biệt. Tốc độ suy luận chỉ đo bước đưa ảnh qua mô hình nên không thể gọi là tốc độ đầu-cuối của video trực tiếp.

**21 đoạn video trực tiếp nghĩa là có 21 vi phạm?**  
Không. Đoạn video là kết quả nghi vấn do quy tắc kiểm tra làn tạo ra; có thể báo nhầm (dương tính giả), bỏ sót (âm tính giả), trùng sự kiện hoặc chưa đầy đủ. Cần người kiểm tra và nhãn chuẩn.

**Vì sao dùng PyAV?**  
OpenCV/FFmpeg trong môi trường thử gặp lỗi xác minh chứng chỉ bảo mật TLS của một số nguồn HLS; PyAV dùng kho chứng chỉ của hệ thống nên thu nhận được. OpenCV vẫn được giữ làm phương án dự phòng cho nguồn cục bộ. Đây là kết quả theo môi trường thử nghiệm, không phải khẳng định mọi máy đều gặp lỗi.

**Có thể suy ra tốc độ của Raspberry Pi 5 từ QEMU không?**

Không. QEMU dùng để kiểm tra chức năng trên ARM64. Muốn biết tốc độ của mô hình sáu lớp trên Raspberry Pi 5 cần đo trực tiếp trên thiết bị.

**Quy tắc kiểm tra làn có tự nhận diện vạch đường không?**  
Không. Đa giác do người dùng hiệu chỉnh theo video/camera. Đây là lựa chọn triển khai hiện tại; việc tự động phát hiện vạch làn không nằm trong quy trình xử lý thực tế.

**Nếu camera đổi góc thì sao?**  
Đa giác hiệu chỉnh có thể sai. Cần hiệu chỉnh lại và xác minh đoạn video; hiện chưa có tự động phát hiện dịch chuyển theo thời gian (drift).

**Hệ thống có xử phạt tự động không?**  
Không. Hệ thống tạo kết quả phân tích nghi vấn và bằng chứng để người có thẩm quyền kiểm tra; không tích hợp quyết định hành chính.

**Việc cần làm trước khi triển khai thực tế?**  
Thu thập và gán nhãn video theo camera; đánh giá theo từng sự kiện; xác minh quy định làn; chạy thử Raspberry Pi 5 thật; đo tải dài và bảo đảm bằng chứng không bị mất hoặc luôn được gắn cờ chưa đầy đủ.

## Thuật ngữ nhanh

- **Điểm tin cậy (confidence):** điểm số bộ phát hiện gán cho mỗi khung bao phát hiện được.
- **Khung bao (bounding box):** hình chữ nhật bao quanh phương tiện, xác định vị trí và kích thước dự đoán.
- **IoU:** tỷ lệ phần giao trên phần hợp của hai khung bao.
- **Tỷ lệ đúng (Precision):** tỷ lệ phát hiện ghép đúng trong tổng số phát hiện tại ngưỡng vận hành.
- **Tỷ lệ phát hiện (Recall):** tỷ lệ khung bao nhãn chuẩn được phát hiện tại ngưỡng vận hành.
- **F1:** trung bình điều hòa của tỷ lệ đúng và tỷ lệ phát hiện.
- **AP / mAP:** độ chính xác trung bình của phát hiện theo từng lớp và trung bình qua các lớp.
- **MAPE:** sai số phần trăm tuyệt đối trung bình khi đếm phương tiện.
- **Mã theo dõi (`track_id`):** mã nối các lần phát hiện cùng một đối tượng qua các khung hình; có thể đổi khi bộ theo dõi mất dấu.
- **FP32:** định dạng số thực dấu phẩy động 32 bit của hai mô hình ONNX được đánh giá.
- **ROI (vùng quan tâm):** vùng ảnh được xử lý; cấu hình cắt vùng sai có thể bỏ xe ngoài vùng.
- **PTS (dấu thời gian trình chiếu):** mốc thời gian của từng khung hình, dùng để tính khoảng cách khung hình hoặc thời gian.
- **Khoảng tin cậy 95% (CI 95%):** khoảng bất định ước lượng bằng phương pháp lấy mẫu lại có hoàn lại (bootstrap) trên ảnh xác thực trong lần phân chia này; không phải cam kết độ chính xác 95% trên miền dữ liệu ngoài.
- **Độ bao phủ (coverage):** tỷ lệ khung hình đã xử lý trên số khung hình đã giải mã trong cửa sổ đo, không phải độ chính xác phát hiện vi phạm.
- **HLS:** giao thức truyền phát video trực tiếp qua HTTP.
- **TLS:** bảo mật tầng truyền tải, dùng khi kết nối tới nguồn video qua mạng.
- **QEMU:** trình giả lập phần cứng và hệ thống dùng để kiểm tra bản ARM64.
- **Hạt giống ngẫu nhiên (seed):** giá trị khởi tạo giúp tái lập quá trình huấn luyện.
"""
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagrams-only", action="store_true", help="Chỉ cập nhật sơ đồ và bản xem trước HTML")
    args = parser.parse_args()
    ppt_diagram, doc_diagram = make_diagrams()
    if args.diagrams_only:
        print(f"Created workflow and ARM64 diagrams in {DIAGRAMS.relative_to(ROOT)} (SVG and PNG)")
        return
    report = build_report()
    presentation = build_presentation(ppt_diagram)
    talk = build_talk_track()
    print(f"Created {report.relative_to(ROOT)}")
    print(f"Created {presentation.relative_to(ROOT)}")
    print(f"Created {talk.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
