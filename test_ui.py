"""Offline checks for the Streamlit dashboard and its charts."""

import base64
import json
import os
import re
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ingest import ROOT


def panel(app, title):
    return next(item.proto.body for item in app.get("html") if title in item.proto.body)


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"LANGFUSE_ENABLED": "false"}))
        self.run_question = self.enterContext(patch("pipeline.run_question"))
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(self.app.exception)

    def test_masthead_embeds_original_logo(self):
        header = panel(self.app, 'class="mast"')
        image = re.search(r'src="data:image/png;base64,([^"]+)"', header)
        self.assertIsNotNone(image)
        self.assertTrue(base64.b64decode(image[1]) == (ROOT / "ui/Transparentlogo.png").read_bytes())
        self.assertIn('alt="Mudita Meraki', header)

    def test_suggestions_fill_without_submission(self):
        for label, phrase in (("Candle prices", "DEMO-LAV-06"), ("Free shipping", "USD 70"),
                              ("Returns", "defective")):
            next(b for b in self.app.button if b.label == label).click().run()
            self.assertFalse(self.app.exception)
            self.assertIn(phrase, self.app.text_input[0].value)
            self.run_question.assert_not_called()

    def test_diagram_and_source_counts(self):
        flow = panel(self.app, "How it works")
        self.assertEqual(flow.count("<details>"), 5)
        counts = self.app.table[0].value["Chunks"].tolist()
        self.assertIn(f"{sum(counts)} passages", flow)
        chart = panel(self.app, "Passages by source")
        self.assertEqual(re.findall(r"<strong>(\d+)</strong>", chart), list(map(str, counts)))

    def test_rankings_and_document_citations_match_saved_examples(self):
        cases = json.loads((ROOT / "evaluation/stage4_examples.json").read_text(encoding="utf-8"))
        for option in self.app.radio[0].options:
            self.app.radio[0].set_value(option).run()
            self.assertFalse(self.app.exception)
            case = cases[option[:3]]
            cited = case["chain"]["output"]["citations"]
            chart = panel(self.app, "Passage ranking")
            rows = chart.split('<div class="chart-row ')[1:]
            docs = case["retriever"]["output"]
            self.assertEqual(len(rows), len(docs))
            for rank, (row, doc) in enumerate(zip(rows, docs), 1):
                meta = doc["metadata"]
                self.assertIn(f"{rank}. {meta['chunk_id']}", row)
                self.assertIn(f"<strong>{meta['distance']:.3f}</strong>", row)
                self.assertEqual("cited source" in row, meta["doc_id"] in cited)
        self.run_question.assert_not_called()
