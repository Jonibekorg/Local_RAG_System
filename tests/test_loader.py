import os, unittest
from helpers import TempDirMixin  # noqa: F401  (also puts src/ on sys.path)

from docx import Document
from docx.opc.part import Part
from docx.opc.packuri import PackURI
from docx.opc.constants import RELATIONSHIP_TYPE as RT, CONTENT_TYPE as CT
from docx.oxml import parse_xml

from rag.loader import load_docx, make_demo_docx

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
MC = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'


def rich_docx(path):
    d = Document()
    d.add_heading("Big Title", 0)
    d.add_heading("Chapter A", 1)
    d.add_paragraph("Body under chapter A.")
    body = d.element.body
    body.insert(len(body) - 1, parse_xml(
        f'<w:sdt {W}><w:sdtContent><w:p><w:r><w:t>Inside a content control.</w:t></w:r></w:p></w:sdtContent></w:sdt>'))
    body.insert(len(body) - 1, parse_xml(
        f'<w:p {W} {MC}><w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing>'
        f'<w:txbxContent><w:p><w:r><w:t>Text box words.</w:t></w:r></w:p></w:txbxContent>'
        f'</w:drawing></mc:Choice><mc:Fallback><w:pict><w:txbxContent><w:p><w:r><w:t>Text box words.'
        f'</w:t></w:r></w:p></w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r></w:p>'))
    d.sections[0].header.paragraphs[0].text = "Confidential header"
    d.sections[0].footer.paragraphs[0].text = "Footer line"
    fn = (f'<w:footnotes {W}><w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:t>SEP</w:t></w:r></w:p>'
          f'</w:footnote><w:footnote w:id="1"><w:p><w:r><w:t>A footnote fact.</w:t></w:r></w:p></w:footnote></w:footnotes>')
    d.part.relate_to(Part(PackURI("/word/footnotes.xml"), CT.WML_FOOTNOTES, fn.encode(), d.part.package), RT.FOOTNOTES)
    d.save(path)
    return path


class LoaderTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.blocks, self.err = load_docx(rich_docx(os.path.join(self.tmp, "rich.docx")))
        self.by_text = {b["text"]: b for b in self.blocks}

    def test_loads(self):
        self.assertIsNone(self.err)

    def test_title_is_level_zero(self):
        self.assertEqual(self.by_text["Body under chapter A."]["heading"], "Big Title > Chapter A")

    def test_content_control(self):
        self.assertIn("Inside a content control.", self.by_text)

    def test_text_box_once(self):
        self.assertEqual(sum(b["text"] == "Text box words." for b in self.blocks), 1)

    def test_footnote_without_separator(self):
        self.assertIn("A footnote fact.", self.by_text)
        self.assertNotIn("SEP", self.by_text)

    def test_header_footer(self):
        self.assertIn("Confidential header", self.by_text)
        self.assertIn("Footer line", self.by_text)

    def test_headings_not_body_text(self):
        self.assertNotIn("Chapter A", self.by_text)
        self.assertNotIn("Big Title", self.by_text)

    def test_demo_doc(self):
        blocks, err = load_docx(make_demo_docx(os.path.join(self.tmp, "demo.docx")))
        self.assertIsNone(err)
        self.assertTrue(blocks[0]["heading"].startswith("Acme Ltd"))
        self.assertEqual(sum(b["kind"] == "table" for b in blocks), 3)

    def test_invalid_file(self):
        p = os.path.join(self.tmp, "bad.docx")
        open(p, "wb").write(b"not a zip")
        blocks, err = load_docx(p)
        self.assertIsNone(blocks)
        self.assertIn("not a valid .docx", err)


if __name__ == "__main__":
    unittest.main()
