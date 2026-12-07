"""Exercise the bundled Wikipedia indexes without making Upstage requests."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import faiss

from mmlu.data_loader import MMLU_INPUT, PROJECT_DIR, read_samples
from mmlu.evaluate_mmlu import run_trials
from mmlu.query_builder import QUERY_MODES
from mmlu.retriever import FUSION_CANDIDATES, INDEX_DIR, RETRIEVAL_METHODS, RRF_CONSTANT, TOP_K, WikiRetriever


class IndexIntegrationTest(unittest.TestCase):
    def test_bm25_entry_point_from_repository_root(self):
        with TemporaryDirectory() as output_dir:
            completed = subprocess.run(
                [
                    sys.executable, str(Path(PROJECT_DIR.name) / "evaluate_mmlu.py"),
                    "--methods", "bm25", "--retrieval-only",
                    "--query-modes", "question", "--top-k", "5", "--candidate-k", "10",
                    "--output-dir", output_dir,
                ],
                cwd=PROJECT_DIR.parent,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with (Path(output_dir) / "retrieval_logs.jsonl").open(encoding="utf-8") as logs:
                records = [json.loads(line) for line in logs]
            self.assertEqual(len(records), 25)
            for record in records:
                self.assertEqual(record["top_k"], 5)
                self.assertIsNone(record["candidate_k"])
                self.assertEqual([p["rank"] for p in record["passages"]], [1, 2, 3, 4, 5])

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

    def test_fixed_candidate_pool_keeps_top_k_passages_as_prefixes(self):
        retriever = WikiRetriever(INDEX_DIR, RETRIEVAL_METHODS)
        index = faiss.read_index(str(INDEX_DIR / "wiki.faiss"))
        vector = index.reconstruct(0).tolist()
        query = "Legal positivism"
        largest = retriever.search(
            query, RETRIEVAL_METHODS, k=7, candidate_k=FUSION_CANDIDATES, embed_query=lambda _: vector,
        )
        for method, passages in largest.items():
            self.assertEqual([p.rank for p in passages], list(range(1, 8)), method)
        for k in (3, 5):
            limited = retriever.search(
                query, RETRIEVAL_METHODS, k=k, candidate_k=FUSION_CANDIDATES, embed_query=lambda _: vector,
            )
            self.assertEqual(limited, {method: passages[:k] for method, passages in largest.items()})

    def test_candidate_k_controls_shared_hybrid_depth(self):
        retriever = WikiRetriever(INDEX_DIR, RETRIEVAL_METHODS)
        index = faiss.read_index(str(INDEX_DIR / "wiki.faiss"))
        vector = index.reconstruct(0).tolist()
        with (
            patch.object(retriever, "_search_bm25", wraps=retriever._search_bm25) as bm25,
            patch.object(retriever, "_vector_candidates", wraps=retriever._vector_candidates) as faiss_search,
        ):
            for methods, k, candidate_k, depth in (
                (("bm25", "faiss"), 3, 20, 3),
                (RETRIEVAL_METHODS, 3, 20, 20),
                (RETRIEVAL_METHODS, 7, 5, 7),
            ):
                with self.subTest(methods=methods, k=k, candidate_k=candidate_k):
                    passages = retriever.search(
                        "Legal positivism", methods, k=k, candidate_k=candidate_k, embed_query=lambda _: vector,
                    )
                    self.assertEqual(bm25.call_args.kwargs["k"], depth)
                    self.assertEqual(faiss_search.call_args.args[2], depth)
                    self.assertTrue(all(len(result) == k for result in passages.values()))

    def test_critic_still_verifies_with_three_passages(self):
        sample = next(
            sample for sample in read_samples(MMLU_INPUT, require_answers=True)
            if sample.question.question_id == "row-0025"
        )
        client = Mock()
        client.complete.side_effect = ["[ANSWER]: (A)", "Feedback", "[ANSWER]: (B)"]
        with patch("mmlu.evaluate_mmlu.SolarClient", return_value=client):
            trials = run_trials([sample], ("bm25",), ("question",), INDEX_DIR, strategy="critic", top_k=7)
        trial = trials["bm25", "question"][0]
        self.assertEqual(len(trial.passages), 7)
        self.assertEqual(len(trial.steps[1].verification_passages), TOP_K)
