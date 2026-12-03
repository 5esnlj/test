"""Check body matching, same-page deduplication, and the evaluation output."""

import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import faiss

from mmlu.data_loader import MMLU_INPUT, read_samples
from mmlu.evaluate_mmlu import run_trials, write_results
from mmlu.passage_selection import SELECTION_MODES, compare_selections, extract_phrases
from mmlu.retriever import INDEX_DIR, RETRIEVAL_METHODS, Passage


def passage(rank, text, *, article="Contract", title="Contract"):
    return Passage(rank, str(rank), text, title, f"https://en.wikipedia.org/wiki/{article}", 1 / rank)


class PassageSelectionTest(unittest.TestCase):
    def test_rerank_matches_a_phrase_in_the_body(self):
        phrases = extract_phrases("Is recognition of foreign judgments subject to the same rules?")
        self.assertIn("recognition of foreign judgments", phrases)
        results = compare_selections(
            [
                passage(1, "Recognition of domestic and foreign judgments.", title="Recognition of foreign judgments"),
                passage(2, "The RECOGNITION of foreign judgments is covered here."),
                *(passage(rank, f"Unrelated body number {rank}.") for rank in range(3, 9)),
            ],
            ("recognition of foreign judgments",),
            SELECTION_MODES,
        )
        self.assertEqual(results["rank"].passages[0].chunk_id, "1")
        self.assertEqual(results["rank"].candidates[0].matched_phrases, ())
        self.assertEqual(results["rerank"].passages[0].chunk_id, "2")
        self.assertEqual(results["rerank"].passages[0].rank, 1)

    def test_dedup_skips_a_duplicate_on_the_same_page_and_backfills(self):
        definition = "The parties accept the contractual terms and satisfy the remaining conditions."
        results = compare_selections(
            [
                passage(1, definition),
                passage(2, "One example shows that " + definition),
                passage(3, "A separate exception describes judicial notice in a later proceeding."),
                passage(4, definition, article="Common_law"),
            ],
            (),
            SELECTION_MODES,
        )
        self.assertEqual([p.chunk_id for p in results["dedup"].passages], ["1", "3", "4"])
        skipped = results["dedup"].skipped_duplicates
        self.assertEqual([(item.chunk_id, item.kept_chunk_id) for item in skipped], [("2", "1")])
        self.assertEqual(skipped[0].overlap, 1.0)

    def test_twelve_conditions_share_a_search_and_have_distinct_output(self):
        samples = read_samples(MMLU_INPUT, require_answers=True)
        index = faiss.read_index(str(INDEX_DIR / "wiki.faiss"))
        with patch("mmlu.evaluate_mmlu.SolarClient") as client:
            client.return_value.embed_query.return_value = index.reconstruct(0).tolist()
            client.return_value.complete.return_value = "[ANSWER]: (A)"
            trials = run_trials(
                samples, RETRIEVAL_METHODS, ("question",), INDEX_DIR, selection_modes=SELECTION_MODES,
            )
            self.assertEqual(client.return_value.embed_query.call_count, len(samples))

        self.assertEqual(len(trials), 12)
        self.assertTrue(all(len(group) == len(samples) for group in trials.values()))
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory)
            write_results(output, trials, retrieval_only=False)
            with (output / "experiment_results.csv").open(encoding="utf-8", newline="") as stream:
                scores = list(csv.DictReader(stream))
            self.assertEqual(len(scores), 12)
            self.assertEqual(len(list(output.glob("responses_*.csv"))), 12)
            with (output / "error_analysis.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual({row["selection_mode"] for row in csv.DictReader(stream)}, set(SELECTION_MODES))
            logs = [json.loads(line) for line in
                    (output / "retrieval_logs.jsonl").read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(logs), 12 * len(samples))
        self.assertTrue(all(len(row["passages"]) <= 3 for row in logs))
        pools = {}
        for row in logs:
            key = row["method"], row["question_id"]
            candidates = sorted(candidate["chunk_id"] for candidate in row["candidates"])
            self.assertEqual(len(candidates), 20)
            self.assertEqual(candidates, pools.setdefault(key, candidates))
