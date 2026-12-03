from pathlib import Path
import sys
import tempfile
import unittest

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Method/AGIP"))
from paper_io import pdf_to_paper_json


class PaperIOTests(unittest.TestCase):
    def test_extraction_preserves_page_markers_and_text(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "paper.pdf"
            with pymupdf.open() as document:
                for index in range(2):
                    page = document.new_page()
                    for line in range(5):
                        page.insert_text((72, 72 + 16 * line), f"Page {index + 1}: controlled synthetic evidence line {line}.")
                document.save(path)
            with pymupdf.open(path) as document:
                expected = "\n\n".join(f"--- PAGE {i + 1} ---\n{page.get_text('text').strip()}" for i, page in enumerate(document))
            parsed = pdf_to_paper_json(path, "Synthetic study")
            self.assertEqual(parsed["full_text"], expected)
            self.assertEqual(parsed["_meta"]["title"], "Synthetic study")


if __name__ == "__main__":
    unittest.main()
