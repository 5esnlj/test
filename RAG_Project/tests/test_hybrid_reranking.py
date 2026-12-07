"""Check the candidate pool, fallback, and call budget for Experiment C."""

import json
import unittest
from unittest.mock import Mock, patch

import faiss

from mmlu.data_loader import MMLU_INPUT, read_samples
from mmlu.evaluate_mmlu import run_trials
from mmlu.reranker import rerank_passages
from mmlu.retriever import INDEX_DIR, Passage


class HybridRerankingTest(unittest.TestCase):
    def test_ties_keep_rrf_order_and_invalid_scores_restore_it(self):
        client = Mock()
        passages = [Passage(i, f"id-{i}", f"body {i}", "Title", "https://example.com", 1 / i)
                    for i in range(1, 5)]
        client.complete.return_value = '{"scores":[0,3,3,1]}'
        result = rerank_passages(client, "Question", passages)
        self.assertEqual([p.chunk_id for p in result.select(3)], ["id-2", "id-3", "id-4"])
        self.assertEqual([p.rank for p in result.select(3)], [1, 2, 3])
        self.assertEqual(result.log()["candidates"][0]["relevance_score"], 0)

        for invalid in ('{"scores":[1]}', '{"scores":[true,2,1,0]}', '{"scores":[0,1,2,4]}'):
            with self.subTest(invalid=invalid):
                client.complete.return_value = invalid
                result = rerank_passages(client, "Question", passages)
                self.assertEqual(result.select(3), tuple(passages[:3]))
                self.assertEqual(result.log()["fallback_reason"], "invalid_scores")

    def test_reranks_the_requested_window_and_sends_three_to_answer_generation(self):
        sample = read_samples(MMLU_INPUT, require_answers=True)[0]
        index = faiss.read_index(str(INDEX_DIR / "wiki.faiss"))
        for candidate_k, rerank_k in ((20, 10), (10, 5)):
            client = Mock()
            client.embed_query.return_value = index.reconstruct(0).tolist()
            with self.subTest(candidate_k=candidate_k, rerank_k=rerank_k), patch(
                "mmlu.evaluate_mmlu.SolarClient", return_value=client,
            ):
                baseline = run_trials(
                    [sample], ("hybrid",), ("question",), INDEX_DIR, candidate_k=candidate_k, retrieval_only=True,
                )["hybrid", "question"][0]
                client.complete.assert_not_called()
                scores = [0] * (rerank_k - 2) + [2, 3]
                client.complete.side_effect = [json.dumps({"scores": scores}), "[ANSWER]: (A)"]
                trial = run_trials(
                    [sample], ("hybrid",), ("question",), INDEX_DIR,
                    candidate_k=candidate_k, rerank=True, rerank_k=rerank_k,
                )["hybrid", "question"][0]

                log = trial.log()
                original = log["reranking"]["candidates"]
                self.assertEqual(log["candidate_k"], candidate_k)
                self.assertEqual(log["rerank_k"], rerank_k)
                self.assertEqual(len(original), rerank_k)
                self.assertEqual([p["chunk_id"] for p in original[:3]], [p.chunk_id for p in baseline.passages])
                self.assertEqual([p.chunk_id for p in trial.passages],
                                 [original[i]["chunk_id"] for i in (-1, -2, 0)])
                self.assertEqual(log["llm_calls"], 2)
                self.assertEqual(client.complete.call_count, 2)
                rerank_prompt = json.loads(client.complete.call_args_list[0].args[1])
                self.assertEqual(rerank_prompt["question"], sample.question.text)
                self.assertEqual(len(rerank_prompt["passages"]), rerank_k)
                answer_prompt = client.complete.call_args_list[1].args[1]
                self.assertIn(trial.passages[0].text, answer_prompt)
                self.assertNotIn("\n[4] ", answer_prompt)

    def test_five_call_strategies_reject_additional_reranking(self):
        for strategy in ("self-consistency", "self-refine"):
            with self.subTest(strategy=strategy), self.assertRaisesRegex(ValueError, "five-call budget"):
                run_trials([], ("hybrid",), ("question",), INDEX_DIR, strategy=strategy, rerank=True)
