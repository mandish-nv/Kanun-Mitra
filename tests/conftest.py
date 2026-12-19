import pymupdf
import pytest


@pytest.fixture
def make_pdf(tmp_path):
    """Create a small multi-page PDF. `pages` is a list of page texts (lines split on \\n)."""

    def _make(pages, name="sample.pdf"):
        doc = pymupdf.open()
        for text in pages:
            page = doc.new_page()
            y = 72
            for line in text.split("\n"):
                page.insert_text((72, y), line, fontsize=11)
                y += 16
        path = tmp_path / name
        doc.save(path)
        return path

    return _make
