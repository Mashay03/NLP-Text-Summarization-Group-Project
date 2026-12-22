"""Build the editable P2 report sections from the Markdown source."""
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

root = Path(__file__).resolve().parents[1]
doc = Document()
section = doc.sections[0]
section.top_margin = section.bottom_margin = Inches(0.9)
section.left_margin = section.right_margin = Inches(1)
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)
normal.paragraph_format.space_after = Pt(7)
normal.paragraph_format.line_spacing = 1.15
for name in ("Heading 1", "Heading 2"):
    doc.styles[name].font.color.rgb = RGBColor.from_string("1F3D56")
footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run("P2  |  ")
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
footer._p.append(field)

for block in (root / "report" / "P2_sections.md").read_text(encoding="utf-8").strip().split("\n\n"):
    for line in block.splitlines():
        if line.startswith("# "):
            title = line[2:]
            if title.startswith("5 ") or title.startswith("References"):
                doc.add_page_break()
            doc.add_heading(title, level=1)
        elif line.startswith("## "):
            title = line[3:]
            doc.add_heading(title, level=2)
        else:
            doc.add_paragraph(line)
doc.save(root / "report" / "P2_Report_Sections.docx")
