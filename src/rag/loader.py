"""Read .docx files into ordered text blocks (paragraphs, table rows, text boxes, notes,
headers/footers) with heading-path context. No torch / model imports."""
import os, re, glob, zipfile

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.opc.exceptions import PackageNotFoundError
from docx.opc.constants import RELATIONSHIP_TYPE as RT

from lxml import etree

_HEADING_PREFIXES = ("heading", "title", "заголовок", "sarlavha")
_TITLE_NAMES = ("title", "заголовок", "sarlavha")   # without a number these are the document-title style
_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
       "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006"}
# Text-box paragraphs; mc:Fallback holds a VML duplicate of the same box, so skip it.
_TXBX_PARAS = etree.XPath(".//w:txbxContent[not(ancestor::mc:Fallback)]//w:p", namespaces=_NS)
_W_TEXT = etree.XPath(".//w:t/text()", namespaces=_NS)
EXTRA_LABELS = ("Footnotes", "Endnotes", "Header / footer")   # heading labels for non-body text

def _heading_level(p):
    """0 for the document title, 1..9 for headings (style name or outline level, incl. RU/UZ
    style names), None for body text."""
    try:
        name = (p.style.name or "") if p.style is not None else ""
    except Exception:
        name = ""
    low = name.strip().lower()
    if low.startswith(_HEADING_PREFIXES):
        m = re.search(r"(\d+)", low)
        if m:
            return int(m.group(1))
        return 0 if low in _TITLE_NAMES else 1
    pPr = p._p.pPr
    if pPr is not None:
        ol = pPr.find(qn("w:outlineLvl"))
        if ol is not None:
            try:
                lvl = int(ol.get(qn("w:val")))
                if lvl < 9:
                    return lvl + 1
            except (TypeError, ValueError):
                pass
    return None

def _iter_body_items(parent):
    """w:p / w:tbl elements in document order, descending into content controls (w:sdt)."""
    for child in parent.iterchildren():
        if child.tag in (qn("w:p"), qn("w:tbl")):
            yield child
        elif child.tag == qn("w:sdt"):
            content = child.find(qn("w:sdtContent"))
            if content is not None:
                yield from _iter_body_items(content)

def _textbox_lines(p_el):
    """Text inside text boxes anchored in a paragraph (not part of Paragraph.text)."""
    out = []
    for tp in _TXBX_PARAS(p_el):
        t = " ".join("".join(_W_TEXT(tp)).split())
        if t and t not in out:
            out.append(t)
    return out

def _note_lines(doc, reltype, tag):
    """Footnote / endnote texts (python-docx has no API for them, so read the raw XML part)."""
    out = []
    for rel in doc.part.rels.values():
        if rel.reltype != reltype or rel.is_external:
            continue
        try:
            root = etree.fromstring(rel.target_part.blob)
        except Exception:
            continue
        for note in root.iterfind(f"w:{tag}", _NS):
            if note.get(qn("w:type")) in ("separator", "continuationSeparator", "continuationNotice"):
                continue
            t = " ".join(" ".join("".join(_W_TEXT(p)) for p in note.iterfind(".//w:p", _NS)).split())
            if t:
                out.append(t)
    return out

def _header_footer_lines(doc):
    """Distinct header/footer paragraphs over all sections (linked headers repeat, so dedupe)."""
    out = []
    for s in doc.sections:
        for hf in (s.header, s.first_page_header, s.even_page_header,
                   s.footer, s.first_page_footer, s.even_page_footer):
            try:
                if hf.is_linked_to_previous:
                    continue
                paras = list(hf.paragraphs) + [p for t in hf.tables for r in t.rows for c in r.cells for p in c.paragraphs]
            except Exception:
                continue
            for p in paras:
                t = " ".join(p.text.split())
                if t and t not in out:
                    out.append(t)
    return out

def _row_texts(row):
    """Cell texts of a row; horizontally merged cells are listed once."""
    out, seen = [], []
    for c in row.cells:
        if any(c._tc is t for t in seen):
            continue
        seen.append(c._tc)
        out.append(" ".join(c.text.split()))
    return out

def table_to_lines(table):
    """Readable rows: 'Header A: value; Header B: value' when the first row looks like a header."""
    rows = []
    for row in table.rows:
        try:
            cells = _row_texts(row)
        except Exception:
            continue
        if any(cells):
            rows.append(cells)
    if not rows:
        return []
    header = rows[0]
    if len(rows) >= 2 and len(header) >= 2 and all(header):
        lines = []
        for r in rows[1:]:
            pairs = [f"{header[i] if i < len(header) else f'Column {i+1}'}: {v}"
                     for i, v in enumerate(r) if v]
            if pairs:
                lines.append("; ".join(pairs))
        return lines
    return [" | ".join(c for c in r if c) for r in rows]

def load_docx(path):
    """Return (blocks, error). Each block = {'text', 'heading', 'kind'} in document order."""
    try:
        doc = Document(path)
    except (PackageNotFoundError, zipfile.BadZipFile, KeyError, ValueError) as e:
        return None, f"not a valid .docx file ({type(e).__name__})"
    except Exception as e:
        return None, f"could not be opened ({type(e).__name__}: {str(e)[:120]})"

    blocks, stack = [], {}               # stack: heading level (0 = title) → heading text
    path_of = lambda: " > ".join(stack[k] for k in sorted(stack))
    for child in _iter_body_items(doc.element.body):
        try:
            if child.tag == qn("w:p"):
                p = Paragraph(child, doc)
                text = " ".join(p.text.split())
                lvl = _heading_level(p) if text else None
                if lvl is not None and len(text) <= 250:
                    for k in [k for k in stack if k >= lvl]:
                        del stack[k]
                    stack[lvl] = text
                elif text:
                    blocks.append({"text": text, "heading": path_of(), "kind": "para"})
                for line in _textbox_lines(child):  # headings become chunk context, text boxes are body text
                    blocks.append({"text": line, "heading": path_of(), "kind": "textbox"})
            elif child.tag == qn("w:tbl"):
                for line in table_to_lines(Table(child, doc)):
                    blocks.append({"text": line, "heading": path_of(), "kind": "table"})
        except Exception:
            continue                         # skip a damaged element, keep the rest of the file

    # Text outside the main body: footnotes, endnotes, headers and footers.
    title = stack.get(0) or ""
    extras = [(EXTRA_LABELS[0], "footnote", lambda: _note_lines(doc, RT.FOOTNOTES, "footnote")),
              (EXTRA_LABELS[1], "endnote", lambda: _note_lines(doc, RT.ENDNOTES, "endnote")),
              (EXTRA_LABELS[2], "header", lambda: _header_footer_lines(doc))]
    for label, kind, get_lines in extras:
        try:
            lines = get_lines()
        except Exception:
            continue
        head = f"{title} > {label}" if title else label
        blocks.extend({"text": t, "heading": head, "kind": kind} for t in lines)
    return blocks, None


def collect_docs(folder):
    """The .docx files in `folder` (not recursive), without Word's '~$…' lock files."""
    return sorted(p for p in glob.glob(os.path.join(folder, "*.docx"))
                  if not os.path.basename(p).startswith("~$"))


def make_demo_docx(path):
    d = Document()
    d.add_heading("Acme Ltd — Employee Handbook (demo)", 0)
    d.add_heading("Remote work", 1)
    d.add_paragraph("Employees may work remotely up to two days per week after completing their probation period. "
                    "Remote days must be agreed with the team lead by Friday of the previous week.")
    d.add_paragraph("The company reimburses home internet costs of up to 15 USD per month for remote employees.")
    d.add_heading("Equipment limits", 2)
    t = d.add_table(rows=1, cols=3)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text, t.rows[0].cells[2].text = "Item", "Budget", "Replacement cycle"
    for row in [("Laptop", "1200 USD", "3 years"), ("Monitor", "250 USD", "4 years"), ("Headset", "60 USD", "2 years")]:
        cells = t.add_row().cells
        for c, v in zip(cells, row):
            c.text = v
    d.add_heading("Отпуск", 1)
    d.add_paragraph("Каждому сотруднику положено 28 календарных дней оплачиваемого ежегодного отпуска. "
                    "Заявление на отпуск подаётся не позднее чем за две недели.")
    d.add_heading("Ish vaqti", 1)
    d.add_paragraph("Ish kuni soat 09:00 da boshlanadi va 18:00 da tugaydi. Tushlik tanaffusi 13:00 dan 14:00 gacha.")
    d.save(path)
    return path
