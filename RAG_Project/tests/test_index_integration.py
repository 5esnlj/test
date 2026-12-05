"""Exercise the bundled Wikipedia indexes without making Upstage requests."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss

from mmlu.data_loader import MMLU_INPUT, PROJECT_DIR, read_samples
from mmlu.evaluate_mmlu import run_trials
from mmlu.query_builder import QUERY_MODES
from mmlu.retriever import INDEX_DIR, RETRIEVAL_METHODS, RRF_CONSTANT, WikiRetriever


class IndexIntegrationTest(unittest.TestCase):
    def test_bm25_entry_point_from_repository_root(self):
        with TemporaryDirectory() as output_dir:
            completed = subprocess.run(
                [
                    sys.executable, str(Path(PROJECT_DIR.name) / "evaluate_mmlu.py"),
                    "--methods", "bm25", "--retrieval-only",
                    "--query-modes", "question", "--output-dir", output_dir,
                ],
                cwd=PROJECT_DIR.parent,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with (Path(output_dir) / "retrieval_logs.jsonl").open(encoding="utf-8") as logs:
                self.assertEqual(sum(1 for _ in logs), 25)

    def test_bm25_retrieves_passages_for_the_default_mmlu_set(self):
        samples = read_samples(MMLU_INPUT)
        expected_ids = [sample.question.question_id for sample in samples]
        self.assertEqual(len(expected_ids), 25)

        trials = run_trials(samples, ("bm25",), QUERY_MODES, INDEX_DIR, retrieval_only=True)
        for mode in QUERY_MODES:
            with self.subTest(query_mode=mode):
                results = trials["bm25", mode]
                self.assertEqual([trial.question_id for trial in results], expected_ids)
                for trial in results:
                    self.assertEqual([passage.rank for passage in trial.passages], [1, 2, 3])
                    self.assertTrue(all(p.title and p.text and p.url for p in trial.passages))
                legal_positivism = next(trial for trial in results if trial.question_id == "row-0025")
                self.assertIn("Legal positivism", [p.title for p in legal_positivism.passages])

    def test_faiss_and_hybrid_resolve_a_shared_top_passage(self):
        retriever = WikiRetriever(INDEX_DIR, RETRIEVAL_METHODS)
        query = "Legal positivism"
        keyword_hit = retriever.search(query, ("bm25",))["bm25"][0]

        metadata_path = INDEX_DIR / "faiss_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        row = metadata["row_to_chunk_id"].index(keyword_hit.chunk_id)
        index = faiss.read_index(str(INDEX_DIR / "wiki.faiss"))
        vector = (2 * index.reconstruct(row)).tolist()

        results = retriever.search(query, RETRIEVAL_METHODS, embed_query=lambda _: vector)
        for method in ("faiss", "hybrid"):
            with self.subTest(method=method):
                self.assertEqual([passage.rank for passage in results[method]], [1, 2, 3])
                hit = results[method][0]
                self.assertEqual(hit.chunk_id, keyword_hit.chunk_id)
                self.assertEqual(hit.text, keyword_hit.text)
                self.assertEqual(hit.url, keyword_hit.url)

        self.assertAlmostEqual(results["faiss"][0].score, 1.0, places=5)
        self.assertAlmostEqual(results["hybrid"][0].score, 2 / (RRF_CONSTANT + 1))
