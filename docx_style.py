# =============================================================================
# Shared python-docx helpers for manuscript and supplement (formatting per
# Agents/CLAUDE.md: Arial 12 pt, US Letter, 1-inch margins, headings 16/14 pt,
# tables with D5E8F0 header shading and CCCCCC borders, centred page numbers).
# =============================================================================
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor, Twips

TOKEN = re.compile(r"(\[\[[^\]]+\]\]|\*\*[^*]+\*\*|\^[^^]+\^|_[^_]+_)")


class Doc:
    def __init__(self, body_pt=12):
        self.doc = d = Document()
        sec = d.sections[0]
        sec.page_width, sec.page_height = Twips(12240), Twips(15840)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, side, Inches(1))
        st = d.styles["Normal"]
        st.font.name = "Arial"; st.font.size = Pt(body_pt)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
        st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.15
        for name, size in [("Heading 1", 16), ("Heading 2", 14), ("Title", 20)]:
            h = d.styles[name]; h.font.name = "Arial"; h.font.size = Pt(size); h.font.bold = True
            h.font.color.rgb = RGBColor(0, 0, 0)
            rf = h.element.rPr.rFonts; rf.set(qn("w:ascii"), "Arial"); rf.set(qn("w:hAnsi"), "Arial")
            for a in ("w:asciiTheme", "w:hAnsiTheme"):
                if rf.get(qn(a)) is not None:
                    del rf.attrib[qn(a)]
            h.paragraph_format.space_before = Pt(14); h.paragraph_format.space_after = Pt(6)
        fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = fp.add_run()
        for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
            el = OxmlElement("w:fldChar" if tag else "w:instrText")
            if tag:
                el.set(qn("w:fldCharType"), tag)
            else:
                el.set(qn("xml:space"), "preserve"); el.text = txt
            run._r.append(el)
        self.cite = lambda keys: keys  # replaced by the manuscript builder

    def para(self, text, style=None, align=None, size=None, italic=False, space_after=None):
        """Mini-markup: **bold**, _italic_, ^superscript^, [[refkeys]] -> superscript citation."""
        p = self.doc.add_paragraph(style=style)
        if align is not None:
            p.alignment = align
        for tok in TOKEN.split(text):
            if not tok:
                continue
            if tok.startswith("[["):
                r = p.add_run(self.cite(tok[2:-2])); r.font.superscript = True
            elif tok.startswith("**"):
                r = p.add_run(tok[2:-2]); r.bold = True
            elif tok.startswith("^"):
                r = p.add_run(tok[1:-1]); r.font.superscript = True
            elif tok.startswith("_") and len(tok) > 2:
                r = p.add_run(tok[1:-1]); r.italic = True
            else:
                r = p.add_run(tok)
            if size:
                r.font.size = Pt(size)
            if italic:
                r.italic = True
        if space_after is not None:
            p.paragraph_format.space_after = Pt(space_after)
        return p

    def h1(self, t):
        self.doc.add_heading(t, level=1)

    def h2(self, t):
        self.doc.add_heading(t, level=2)

    @staticmethod
    def _shade(cell, color):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), color)
        tcPr.append(shd)

    def table(self, header, rows, widths_in, title, footnote=None, group_rows=(), font=9):
        self.para(title, size=11, space_after=4)
        tb = self.doc.add_table(rows=1, cols=len(header))
        tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        tb.autofit = False
        borders = OxmlElement("w:tblBorders")
        for b in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{b}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4")
            e.set(qn("w:color"), "CCCCCC")
            borders.append(e)
        tb._tbl.tblPr.append(borders)
        for gc, w in zip(tb._tbl.tblGrid.findall(qn("w:gridCol")), widths_in):
            gc.set(qn("w:w"), str(int(w * 1440)))
        for i, h in enumerate(header):
            c = tb.rows[0].cells[i]; c.width = Inches(widths_in[i]); self._shade(c, "D5E8F0")
            c.paragraphs[0].text = ""
            r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(font)
        for k, row in enumerate(rows):
            cells = tb.add_row().cells
            for i, v in enumerate(row):
                cells[i].width = Inches(widths_in[i])
                r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(font)
                if k in group_rows:
                    r.bold = True; self._shade(cells[i], "F2F2F2")
        if footnote:
            self.para(footnote, size=9, space_after=10)
        else:
            self.doc.add_paragraph()

    def figure(self, path, caption, width=6.5):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Inches(width))
        self.para(caption, size=10, space_after=12)

    def code(self, text):
        """Code block: Courier New 10 pt on light grey shading."""
        p = self.doc.add_paragraph()
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "F4F4F4")
        p._p.get_or_add_pPr().append(shd)
        p.paragraph_format.space_after = Pt(8); p.paragraph_format.line_spacing = 1.0
        lines = text.rstrip("\n").split("\n")
        for i, line in enumerate(lines):
            r = p.add_run(line); r.font.name = "Courier New"; r.font.size = Pt(10)
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New")
            if i < len(lines) - 1:
                r.add_break()

    def save(self, path):
        self.doc.save(path)
