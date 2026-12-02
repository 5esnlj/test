"""Check the 18-condition evaluation with real indexes and a Solar stub."""

import csv
import hashlib
import io
import json
import sys
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mmlu import evaluate_mmlu
from mmlu.data_loader import MMLU_INPUT, read_samples, write_csv
from mmlu.query_builder import (
    KEYPHRASE_MODES,
    SOLAR_QUERY_MODES,
    build_query,
    build_search_query,
    extract_keyphrases,
)
from mmlu.retriever import RETRIEVAL_METHODS, RRF_CONSTANT


class FakeSolarClient:
    def __init__(self):
        self.query_inputs = []
        self.answer_calls = 0
        self.embedding_inputs = []

    def complete(self, system_prompt, user_prompt):
        if not system_prompt.startswith("Create English search queries"):
            self.answer_calls += 1
            return "[ANSWER]: (A)"

        self.query_inputs.append(user_prompt)
        if '{"query":' in system_prompt:
            return '{"query": "Rules for recognizing foreign judgments and incorporating treaties"}'
        if '{"terms":' in system_prompt:
            return '{"terms": ["foreign judgments", "domestic implementation"]}'
        return '{"queries": ["recognition of foreign judgments", "incorporation of treaties"]}'

    def embed_query(self, query):
        self.embedding_inputs.append(query)
        return list(hashlib.sha256(query.encode()).digest()) * 32


class QueryStrategiesTest(unittest.TestCase):
    def test_keyphrases_include_multiword_names_from_the_question(self):
        question = next(
            sample.question for sample in read_samples(MMLU_INPUT)
            if sample.question.question_id == "row-0023"
        )
        text = build_query(question, "question")
        keyphrases = extract_keyphrases(text, {"john": 6.0, "frere": 1.0})
        self.assertIn("John Frere", keyphrases)
        self.assertTrue(all(phrase in text for phrase in keyphrases))

    def test_solar_output_falls_back_to_the_question(self):
        question = read_samples(MMLU_INPUT)[0].question
        for mode, output, reason in (
            ("rewrite", "invalid JSON", "invalid_solar_output"),
            ("expand", '{"terms": []}', "no_expansion"),
            ("decompose", '{"queries": ["child consent", "Child consent?"]}', "no_decomposition"),
        ):
            with self.subTest(mode=mode):
                plan = build_search_query(question, mode, complete=lambda *_: output)
                self.assertEqual(plan.texts, (build_query(question, "question"),))
                self.assertEqual(plan.fallback_reason, reason)

    def test_cli_exports_all_eighteen_conditions_and_shares_searches(self):
        sample = next(
            sample for sample in read_samples(MMLU_INPUT, require_answers=True)
            if sample.question.question_id == "row-0021"
        )
        question = sample.question
        solar = FakeSolarClient()
        modes = ("question", *KEYPHRASE_MODES, *SOLAR_QUERY_MODES)
        conditions = {(method, mode) for method in RETRIEVAL_METHODS for mode in modes}

        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            input_file = root / "question.csv"
            write_csv(input_file, ("question_id", "prompts", "answers"), [{
                "question_id": question.question_id,
                "prompts": question.original_prompt,
                "answers": sample.answer,
            }])
            output_dir = root / "results"
            args = [
                "evaluate_mmlu", "--input", str(input_file), "--output-dir", str(output_dir),
                "--methods", *RETRIEVAL_METHODS, "--query-modes", *modes,
            ]
            with (
                patch.object(evaluate_mmlu, "SolarClient", return_value=solar),
                patch.object(sys, "argv", args),
                redirect_stdout(io.StringIO()),
            ):
                evaluate_mmlu.main()
            with (output_dir / "experiment_results.csv").open(encoding="utf-8", newline="") as stream:
                results = list(csv.DictReader(stream))
            self.assertEqual(len(results), 18)
            self.assertEqual({(row["method"], row["query_mode"]) for row in results}, conditions)
            self.assertEqual(len(list(output_dir.glob("responses_*.csv"))), 18)
            self.assertTrue((output_dir / "error_analysis.csv").exists())
            lines = (output_dir / "retrieval_logs.jsonl").read_text(encoding="utf-8").splitlines()
            logs = {(row["method"], row["query_mode"]): row for row in map(json.loads, lines)}

        self.assertEqual(len(lines), 18)
        self.assertEqual(set(logs), conditions)
        self.assertTrue(all(len(row["passages"]) == 3 for row in logs.values()))
        self.assertEqual(solar.query_inputs, [build_query(question, "question")] * 3)
        self.assertEqual(solar.answer_calls, 18)
        self.assertEqual(len(solar.embedding_inputs), 6)
        self.assertEqual(len(set(solar.embedding_inputs)), 6)

        for method in RETRIEVAL_METHODS:
            self.assertEqual(
                logs[method, "expand"]["search_queries"],
                [f'{build_query(question, "question")} domestic implementation'],
            )

        hybrid = logs["hybrid", "decompose"]
        keyword = logs["bm25", "decompose"]
        vector = logs["faiss", "decompose"]
        self.assertEqual(hybrid["candidate_rankings"], keyword["candidate_rankings"] + vector["candidate_rankings"])
        self.assertEqual(len(hybrid["candidate_rankings"]), 4)
        scores = Counter()
        for ranking in hybrid["candidate_rankings"]:
            for candidate in ranking["candidates"]:
                scores[candidate["chunk_id"]] += 1 / (RRF_CONSTANT + candidate["rank"])
        expected = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:3]
        self.assertEqual([p["chunk_id"] for p in hybrid["passages"]], expected)
