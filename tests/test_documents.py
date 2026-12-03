import tempfile
import unittest
from pathlib import Path

from rag.documents import DocumentPage, chunk_pages, load_documents


class DocumentTests(unittest.TestCase):
    def test_chunks_overlap_without_crossing_pages(self):
        pages = [
            DocumentPage("guide.pdf", 1, "one two three four five six"),
            DocumentPage("guide.pdf", 2, "seven eight"),
        ]
        chunks = chunk_pages(pages, size=4, overlap=2)
        self.assertEqual([chunk.text for chunk in chunks], [
            "one two three four", "three four five six", "seven eight",
        ])
        self.assertEqual([chunk.page for chunk in chunks], [1, 1, 2])
        self.assertEqual([chunk.number for chunk in chunks], [0, 1, 2])

    def test_invalid_chunk_parameters(self):
        for size, overlap in [(0, 0), (3, -1), (3, 3)]:
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    chunk_pages([], size, overlap)

    def test_load_text_with_relative_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            (root / "nested" / "notes.md").write_text("Useful information", encoding="utf-8")
            pages, warnings = load_documents(root)
            self.assertEqual(pages, [DocumentPage("nested/notes.md", None, "Useful information")])
            self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()