"""Offline release checks. No patient data or network requests."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
from fastapi.testclient import TestClient
import patient
from rag.retriever import Retriever


class ChatTests(unittest.TestCase):
    def test_routes(self):
        for text, kind in [
            ("What does EMVI mean on MRI?", "concept"),
            ("Is my EMVI positive?", "report"),
            ("How long will I live?", "safety"),
            ("Where is the waiting room?", "unrelated"),
        ]:
            self.assertEqual(patient.classify(text), kind)

    def test_output(self):
        for raw in ["JSON: {}", "x " * 230, "https://example.org"]:
            self.assertTrue(patient.display(raw, "concept", [])["metadata"]["fallback"])
        self.assertNotIn(
            "S9", patient.display("General information [S9].", "concept", [])["answer"]
        )

    def test_index(self):
        with tempfile.TemporaryDirectory() as d:
            enc = Mock()
            enc.embed_query.return_value = np.eye(1, 1024)[0]
            self.assertFalse(Retriever(d, enc).retrieve("MRI"))
            np.savez(
                Path(d) / "index.npz",
                ids=[5, 28],
                texts=["first", "second"],
                v=np.ones((2, 1024)) * 0 + enc.embed_query.return_value,
            )
            self.assertEqual([h["ref"] for h in Retriever(d, enc).retrieve("MRI")], [5])

    def test_api(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(
                os.environ,
                DATABASE_URL="sqlite:///" + str(Path(d) / "test.db"),
                RAG_PREWARM="false",
            ),
        ):
            import main, agents

            prev = main.UPLOAD_DIR
            main.UPLOAD_DIR = Path(d)
            self.addCleanup(setattr, main, "UPLOAD_DIR", prev)
            self.addCleanup(main.engine.dispose)
            try:
                with (
                    TestClient(main.app) as app,
                    patch.object(
                        main,
                        "run_extractor_agent",
                        return_value={"emvi_status": "Negative"},
                    ),
                    patch.object(main, "run_summarizer_agent", return_value="Demo"),
                    patch.object(agents, "RAG_ENABLED", True),
                    patch.object(agents, "get_retriever") as retr,
                    patch.object(agents, "OPENAI_API_KEY", "test"),
                    patch.object(agents, "OpenAI") as llm,
                ):
                    self.assertEqual(app.get("/health").status_code, 200)
                    rid = app.post(
                        "/upload",
                        files={"file": ("demo.pdf", b"%PDF-demo", "application/pdf")},
                    ).json()["report_id"]
                    retr.return_value.retrieve.return_value = [
                        {"ref": 5, "text": "Synthetic background"}
                    ]
                    create = llm.return_value.chat.completions.create
                    create.return_value.choices = [Mock()]
                    for q, raw, expected in [
                        ("Is EMVI negative?", "Negative", "Negative"),
                        (
                            "What does EMVI mean?",
                            "General background [S1].",
                            "pubmed.ncbi.nlm.nih.gov/35339339/",
                        ),
                    ]:
                        create.return_value.choices[0].message.content = raw
                        result = app.post(
                            f"/chat/{rid}",
                            json={"message": q, "model_choice": "OpenAI"},
                        )
                        self.assertIn(expected, result.json()["answer"])
                    self.assertEqual(retr.call_count, 1)
            finally:
                main.engine.dispose()
