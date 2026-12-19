import pymupdf
import pytest


@pytest.fixture
def make_pdf(tmp_path):
    """Create a small multi-page PDF. `pages` is a list of page texts (lines split on \\n).

    Lines starting with "# " are drawn in a large font so pymupdf4llm emits them as headings.
    """

    def _make(pages, name="sample.pdf"):
        doc = pymupdf.open()
        for text in pages:
            page = doc.new_page()
            y = 60
            for line in text.split("\n"):
                if line.startswith("# "):
                    page.insert_text((72, y), line[2:], fontsize=22)
                    y += 40
                else:
                    page.insert_text((72, y), line, fontsize=10)
                    y += 14
        path = tmp_path / name
        doc.save(path)
        return path

    return _make
