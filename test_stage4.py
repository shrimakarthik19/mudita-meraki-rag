"""Exercise the installed Langfuse SDK offline. No real keys or external requests."""

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from streamlit.testing.v1 import AppTest

import observability as obs
import pipeline
import rag
import retrieval

REPORT = retrieval.ROOT / "evaluation/stage3_20261221_234417_219394.json"
REAL_SEARCH = retrieval.search
TEST_ENV = {
    "LANGFUSE_ENABLED": "true", "LANGFUSE_PUBLIC_KEY": "pk-lf-test-local",
    "LANGFUSE_SECRET_KEY": "sk-lf-test-local", "LANGFUSE_BASE_URL": "https://example.invalid",
}


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exporter = InMemorySpanExporter()
        cls.client = Langfuse(
            public_key=TEST_ENV["LANGFUSE_PUBLIC_KEY"], secret_key=TEST_ENV["LANGFUSE_SECRET_KEY"],
            base_url=TEST_ENV["LANGFUSE_BASE_URL"], tracer_provider=TracerProvider(),
            span_exporter=cls.exporter, mask_otel_spans=obs.mask_spans,
        )
        cls.addClassCleanup(cls.client.shutdown)
        cls.cases = {row["id"]: row for row in json.loads(REPORT.read_text(encoding="utf-8"))["results"]}
        cls.cfg = retrieval.Settings(retrieval.ROOT / ".chroma", "skg_mudita_week2_demo_v1",
                                     "openai/text-embedding-3-small", 5, 500, 100,
                                     "sk-or-test-provider", "openrouter")
        cls.chat = rag.ChatSettings("openai/gpt-6.1-terra", 1500, 60)
        cls.docs = {doc.metadata["chunk_id"]: doc for doc in retrieval.demo_chunks(cls.cfg)}

    def setUp(self):
        self.exporter.clear()
        self.enterContext(patch.dict(os.environ, TEST_ENV))
        self.enterContext(patch.object(obs, "dotenv_values", return_value={}))
        self.factory = self.enterContext(patch.object(obs, "_client", return_value=self.client))
        self.enterContext(patch.object(self.client, "get_trace_url", return_value=None))
        self.lookup = self.enterContext(patch.object(retrieval, "search"))
        # Keep real ChatOpenAI.invoke callbacks. Replay at the provider boundary.
        self.model = self.enterContext(patch.object(rag.ChatOpenAI, "_generate"))

    def replay(self, code, *, search_only=False, question=None):
        row = self.cases[code]
        self.lookup.return_value = [
            (self.docs[d["chunk_id"]], d["distance"]) for d in row["retrieved"]
        ]
        self.model.return_value = ChatResult(generations=[
            ChatGeneration(message=AIMessage(content=row["answer"]["text"]))
        ])
        return pipeline.run_question(self.cfg, None if search_only else self.chat,
                                     question or row["question"], case=code)

    def test_off_and_incomplete_settings_do_not_start_client(self):
        for field in TEST_ENV:
            with self.subTest(field=field), patch.dict(os.environ, {field: ""}):
                self.assertFalse(obs.trace_settings().enabled)
                self.assertTrue(self.replay("Q01").answer)
        with patch.dict(os.environ, {"LANGFUSE_BASE_URL": "http://example.invalid"}):
            self.assertFalse(obs.trace_settings().enabled)
        with patch.dict(os.environ, {"LANGFUSE_ENABLED": "false"}):
            self.assertFalse(obs.trace_settings().enabled)
        self.factory.assert_not_called()
        self.assertFalse(self.exporter.get_finished_spans())

    def test_answer_and_missing_information_have_separate_complete_traces(self):
        ids = set()
        for code in ("Q01", "Q16"):
            self.exporter.clear()
            result = self.replay(code)
            self.assertIsNone(result.error)
            self.assertIsNone(result.trace.warning)
            ids.add(result.trace.trace_id)
            spans = self.exporter.get_finished_spans()
            self.assertEqual(len(spans), 3)
            self.assertEqual({f"{s.context.trace_id:032x}" for s in spans}, {result.trace.trace_id})
            by_type = {s.attributes["langfuse.observation.type"]: s for s in spans}
            root, retriever, generation = (by_type[k] for k in ("chain", "retriever", "generation"))
            self.assertIsNone(root.parent)
            self.assertEqual(root.name, "Mudita Meraki - Answer - " + code)
            self.assertEqual(retriever.parent.span_id, root.context.span_id)
            self.assertEqual(generation.parent.span_id, root.context.span_id)
            self.assertEqual(root.attributes["langfuse.observation.input"], self.cases[code]["question"])
            self.assertEqual(json.loads(root.attributes["langfuse.observation.output"]), self.cases[code]["answer"])
            docs = json.loads(retriever.attributes["langfuse.observation.output"])
            self.assertEqual(len(docs), 5)
            for rank, (doc, ref) in enumerate(zip(docs, self.cases[code]["retrieved"]), 1):
                self.assertEqual(doc["page_content"], ref["text"])
                self.assertEqual(doc["metadata"]["rank"], rank)
                for key in ("chunk_id", "doc_id", "source_file", "version", "distance"):
                    self.assertEqual(doc["metadata"][key], ref[key])
            self.assertEqual(generation.attributes["langfuse.observation.model.name"], self.chat.model)
            inputs = json.loads(generation.attributes["langfuse.observation.input"])
            self.assertTrue(inputs[0]["content"].startswith(rag.PROMPT.read_text(encoding="utf-8").strip()))
            self.assertEqual(len(json.loads(inputs[1]["content"])["EVIDENCE"]), 5)
            self.assertEqual(json.loads(generation.attributes["langfuse.observation.output"])["content"],
                             result.answer.text)
        self.assertEqual(len(ids), 2)

    def test_search_only_has_no_generation(self):
        result = self.replay("Q01", search_only=True)
        self.assertEqual(len(result.passages), 5)
        self.model.assert_not_called()
        self.assertEqual({s.attributes["langfuse.observation.type"] for s in self.exporter.get_finished_spans()},
                         {"chain", "retriever"})

    def test_real_local_chroma_query_is_inside_the_trace(self):
        self.lookup.side_effect = REAL_SEARCH
        self.model.return_value = ChatResult(generations=[
            ChatGeneration(message=AIMessage(content=self.cases["Q01"]["answer"]["text"]))
        ])
        with (TemporaryDirectory() as folder,
              patch.object(retrieval, "embeddings", return_value=DeterministicFakeEmbedding(size=16))):
            cfg = replace(self.cfg, directory=Path(folder), model="offline-deterministic")
            retrieval.build_index(cfg)
            # An exact-text query checks Chroma plumbing, not semantic model quality.
            text = self.docs["MM-DEMO-001-002"].page_content
            result = pipeline.run_question(cfg, self.chat, text)
        self.assertIsNone(result.error)
        spans = self.exporter.get_finished_spans()
        self.assertEqual(len(spans), 3)
        self.assertEqual(len({s.context.trace_id for s in spans}), 1)
        retrieved = next(s for s in spans if s.name == "Retrieve demo passages")
        self.assertEqual(json.loads(retrieved.attributes["langfuse.observation.output"])[0]["page_content"], text)

    def test_examples_visible_without_keys_or_requests(self):
        with patch.dict(os.environ, {"LANGFUSE_ENABLED": "false"}):
            app = AppTest.from_file(str(retrieval.ROOT / "app.py"), default_timeout=30).run()
            for index, code in enumerate(("Q01", "Q16")):
                app.radio[0].set_value(app.radio[0].options[index]).run()
                self.assertFalse(app.exception or app.error)
                self.assertIn(self.cases[code]["answer"]["text"], [t.value for t in app.text])
                self.assertIn("generation", app.json[0].value)
        self.model.assert_not_called()
        self.lookup.assert_not_called()
        self.factory.assert_not_called()

    def test_two_streamlit_examples_use_one_trace_each(self):
        with (patch.object(retrieval, "get_settings", return_value=self.cfg),
              patch.object(retrieval, "saved_index_problem", return_value="")):
            app = AppTest.from_file(str(retrieval.ROOT / "app.py"), default_timeout=30).run()
            for code in ("Q01", "Q16"):
                row = self.cases[code]
                self.lookup.return_value = [(self.docs[p["chunk_id"]], p["distance"]) for p in row["retrieved"]]
                self.model.return_value = ChatResult(generations=[
                    ChatGeneration(message=AIMessage(content=row["answer"]["text"]))
                ])
                next(b for b in app.button if b.label.startswith(code)).click().run()
                self.assertFalse(app.exception or app.error)
                self.assertIn(row["answer"]["text"], [t.value for t in app.text])
                self.assertTrue(any("Trace ID" in item.value for item in app.caption))
            app.selectbox[0].select_index(2).run()
        self.assertEqual(self.lookup.call_count, 2)
        self.assertEqual(self.model.call_count, 2)
        self.assertEqual(len({span.context.trace_id for span in self.exporter.get_finished_spans()}), 2)

    def test_redaction_and_error_flush(self):
        self.model.side_effect = RuntimeError("upstream error sk-or-private-sentinel")
        result = self.replay("Q16", question="test sk-or-pasted-sentinel")
        self.assertTrue(result.error)
        self.assertEqual(len(result.passages), 5)
        spans = self.exporter.get_finished_spans()
        self.assertEqual(len(spans), 3)
        payload = str([(dict(s.attributes), s.status.description, s.events) for s in spans])
        self.assertIn("[REDACTED]", payload)
        for value in ("private-sentinel", "pasted-sentinel", self.cfg.key,
                      TEST_ENV["LANGFUSE_SECRET_KEY"], TEST_ENV["LANGFUSE_PUBLIC_KEY"]):
            self.assertNotIn(value, payload)

    def test_optional_integration_failure_does_not_repeat_generation(self):
        self.factory.side_effect = RuntimeError("unavailable")
        result = self.replay("Q01")
        self.assertTrue(result.answer)
        self.assertTrue(result.trace.warning)
        self.model.assert_called_once()
        info = obs.TraceInfo()
        client = Mock()
        client.flush.side_effect = RuntimeError("offline")
        obs.finish_trace(client, Mock(last_trace_id="example"), info)
        self.assertTrue(info.warning)
        client.flush.assert_called_once()


if __name__ == "__main__":
    unittest.main()
