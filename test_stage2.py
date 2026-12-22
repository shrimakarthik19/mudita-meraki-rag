"""Exercise real local Chroma with a small offline substitute for the API."""

import math
import re
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import retrieval as r
from check_retrieval import questions


class ProviderTests(unittest.TestCase):
    def test_openrouter_uses_its_own_key_and_endpoint(self):
        values = {
            "EMBEDDING_PROVIDER": "openrouter", "OPENAI_API_KEY": "openai-test-only",
            "OPENROUTER_EMBEDDING_MODEL": "openai/text-embedding-3-small",
            "CHROMA_COLLECTION": "demo_test", "CHROMA_PERSIST_DIRECTORY": ".chroma",
            "RETRIEVAL_K": "5",
        }
        with patch.dict(r.os.environ, {"OPENROUTER_API_KEY": ""}), patch.object(r, "read_settings", return_value=values):
            missing = r.get_settings()
            self.assertFalse(missing.key)
            with self.assertRaisesRegex(r.RetrievalError, "OPENROUTER_API_KEY"):
                r.embeddings(missing)
            values["OPENROUTER_API_KEY"] = values["OPENAI_API_KEY"]
            with self.assertRaisesRegex(r.RetrievalError, "issued by OpenRouter"):
                r.get_settings()
            values["OPENROUTER_API_KEY"] = "sk-or-offline-test"
            cfg = r.get_settings()
            self.assertEqual(cfg.key, values["OPENROUTER_API_KEY"])
            self.assertNotIn(cfg.key, repr(cfg))
            embedder = r.embeddings(cfg)
            self.assertEqual(embedder.openai_api_base, "https://openrouter.ai/api/v1")
            self.assertEqual(embedder.model, "openai/text-embedding-3-small")
            self.assertEqual(embedder.model_kwargs["encoding_format"], "float")


class LocalEndpoint:
    """Count shared words for deterministic tests. This cannot measure OpenAI quality."""

    def __init__(self):
        self.words = {}
        self.requests = []

    def vector(self, text):
        vector = [0.0] * 1024
        for token in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
            if token in "a an and are do for have i is it my of the to what".split():
                continue
            index = self.words.setdefault(token.rstrip("s"), len(self.words))
            vector[index] += 1
        norm = math.hypot(*vector) or 1
        return [number / norm for number in vector]

    def create(self, *, input, **kwargs):
        self.requests.append(input)
        return {"data": [{"embedding": self.vector(text)} for text in input]}


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cfg = r.Settings(Path(temp.name), "demo_test", "offline-test", 5, 500, 100, "offline")
        self.endpoint = LocalEndpoint()
        # Replace the network client only. Keep both LangChain integrations.
        embedder = r.embeddings(self.cfg)
        embedder.client = self.endpoint
        self.factory = self.enterContext(patch.object(r, "embeddings", return_value=embedder))

    def test_empty_database_and_credit_error(self):
        class RateLimitError(Exception):
            code = "credit_balance_exhausted"
            type = "insufficient_quota"

        with patch.object(self.endpoint, "create", side_effect=RateLimitError("private details")):
            with self.assertRaises(RateLimitError) as caught:
                r.build_index(self.cfg)
        message = r.safe_message(caught.exception)
        self.assertIn("out of credits", message)
        self.assertNotIn("private details", message)
        expected = r.index_metadata(self.cfg, r.demo_chunks(self.cfg))
        self.assertEqual(r.saved_index_problem(self.cfg, expected), r.MISSING_INDEX)

    def test_reopen_and_search(self):
        r.build_index(self.cfg)
        self.assertIn("unchanged", r.build_index(self.cfg))
        chunks = r.demo_chunks(self.cfg)
        originals = {doc.metadata["chunk_id"]: doc for doc in chunks}
        self.assertEqual(self.endpoint.requests, [[doc.page_content for doc in chunks]])
        cases = list(questions())
        self.assertEqual([case[0] for case in cases], ["Q01", "Q08", "Q14"])
        for code, question, expected in cases:
            results = r.search(self.cfg, question)
            self.assertEqual(len(results), 5)
            self.assertEqual(self.endpoint.requests[-1], [question])
            distances = [value for _, value in results]
            self.assertEqual(distances, sorted(distances))
            for doc, _ in results:
                original = originals[doc.metadata["chunk_id"]]
                self.assertEqual(doc.page_content, original.page_content)
                self.assertEqual(doc.metadata, original.metadata)
            ids = [doc.metadata["chunk_id"] for doc, _ in results]
            print(f"Offline word counts only: {code} {ids}, expected sources {expected}")
        self.assertEqual(len(self.endpoint.requests), 4)

    def test_guards_and_scoped_rebuild(self):
        with self.assertRaisesRegex(r.RetrievalError, "OPENAI_API_KEY"):
            r.build_index(replace(self.cfg, key=""))
        with self.assertRaisesRegex(r.RetrievalError, "No local index"):
            r.search(self.cfg, "test")
        self.factory.assert_not_called()
        r.build_index(self.cfg)
        with r.local_client(self.cfg) as client:
            client.create_collection("unrelated", embedding_function=None)
        with self.assertRaisesRegex(r.RetrievalError, "another project"):
            r.build_index(replace(self.cfg, collection="unrelated"))
        with self.assertRaisesRegex(r.RetrievalError, "model differs"):
            r.search(replace(self.cfg, model="different"), "test")
        with self.assertRaisesRegex(r.RetrievalError, "provider changed"):
            r.search(replace(self.cfg, provider="openrouter"), "test")
        changed = replace(self.cfg, size=400)
        with self.assertRaisesRegex(r.RetrievalError, "rebuild"):
            r.search(changed, "test")
        self.assertEqual(len(self.endpoint.requests), 1)
        with patch.object(self.endpoint, "create", side_effect=RuntimeError("simulated failure")):
            with self.assertRaises(RuntimeError):
                r.build_index(changed)
        self.assertIn("unchanged", r.build_index(self.cfg))
        r.build_index(changed)
        with r.local_client(changed) as client:
            self.assertEqual(client.get_collection("unrelated").count(), 0)
            collection = r.existing_collection(client, changed)
            self.assertEqual(collection.count(), len(r.demo_chunks(changed)))
            self.assertEqual(collection.metadata["chunk_size"], 400)

    def test_search_form_and_source_inspection(self):
        r.build_index(self.cfg)
        with (patch.object(r, "get_settings", return_value=self.cfg),
              patch.dict(r.os.environ, {"LANGFUSE_ENABLED": "false"})):
            app = AppTest.from_file(str(r.ROOT / "app.py"), default_timeout=30).run()
            self.assertFalse(app.error or app.exception)
            app.text_input[0].set_value(next(questions())[1])
            next(b for b in app.button if b.label == "Search only").click().run()
            self.assertFalse(app.error or app.exception)
            self.assertEqual(sum("Raw distance" in item.value for item in app.caption), 5)
            headings = [item.value for item in app.markdown if "MM-DEMO-" in item.value]
            self.assertEqual(len(headings), 5)
            self.assertTrue(all(".md" in heading for heading in headings))
            app.selectbox[0].select_index(4).run()
            self.assertEqual(len(self.endpoint.requests), 2)
            self.assertEqual(sum("Raw distance" in item.value for item in app.caption), 5)


if __name__ == "__main__":
    unittest.main()
