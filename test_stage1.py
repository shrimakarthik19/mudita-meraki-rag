"""Local checks for the supplied demo. No credentials or network needed."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from streamlit.testing.v1 import AppTest

from ingest import ROOT, SOURCE_FILES, load_documents, split_documents


class StageOneTests(unittest.TestCase):
    def test_source_text_and_chunk_locations(self):
        docs = load_documents()
        self.assertEqual([doc.metadata["source_file"] for doc in docs], list(SOURCE_FILES))
        for doc in docs:
            path = ROOT / "knowledge" / doc.metadata["source_file"]
            self.assertEqual(doc.page_content, path.read_text(encoding="utf-8-sig"))
        chunks = split_documents(docs, 500, 100)
        self.assertEqual(len(chunks), 25)
        self.assertEqual(len({c.metadata["chunk_id"] for c in chunks}), len(chunks))
        originals = {doc.metadata["doc_id"]: doc for doc in docs}
        for chunk in chunks:
            doc = originals[chunk.metadata["doc_id"]]
            self.assertTrue(doc.metadata.items() <= chunk.metadata.items())
            start = chunk.metadata["start_index"]
            length = len(chunk.page_content)
            self.assertGreaterEqual(start, 0)
            self.assertTrue(0 < length <= 500)
            self.assertEqual(chunk.page_content, doc.page_content[start:start + length])

    def test_bad_manifests(self):
        original = (ROOT / "data/source_manifest.csv").read_text(encoding="utf-8-sig")
        cases = [
            ("MM-DEMO-002", "", "missing doc_id"),
            ("MM-DEMO-002", "MM-DEMO-001", "Duplicate source ID"),
            (SOURCE_FILES[0], "../README.md", "Unexpected"),
            (SOURCE_FILES[0], SOURCE_FILES[1], "repeated"),
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            for old, new, error in cases:
                with self.subTest(error=error):
                    (root / "data/source_manifest.csv").write_text(
                        original.replace(old, new), encoding="utf-8"
                    )
                    with self.assertRaisesRegex(ValueError, error):
                        load_documents(root)

    def test_all_source_views(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception or app.error)
        docs = load_documents()
        self.assertEqual(len(app.selectbox[0].options), len(docs))
        for i, doc in enumerate(docs):
            app.selectbox[0].select_index(i).run()
            self.assertFalse(app.exception or app.error)
            self.assertEqual(app.code[0].value.strip(), doc.page_content.strip())
            self.assertEqual(json.loads(app.json[0].value), doc.metadata)
            chunk_tabs = [tab for tab in app.tabs if tab.label.startswith("Chunk ")]
            self.assertEqual(len(chunk_tabs), app.table[0].value.iloc[i]["Chunks"])
            for tab in chunk_tabs:
                metadata = json.loads(tab.json[0].value)
                self.assertEqual(metadata["doc_id"], doc.metadata["doc_id"])
                self.assertIn(tab.code[0].value, doc.page_content)


if __name__ == "__main__":
    unittest.main()
