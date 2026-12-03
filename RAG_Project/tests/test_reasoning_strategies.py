"""Check strategy behavior without sending model requests."""

import unittest
from unittest.mock import Mock, patch

from common.reasoning_strategies import solve
from common.solar_client import SolarClient
from mmlu.data_loader import Sample, parse_question
from mmlu.evaluate_mmlu import run_trials
from mmlu.retriever import INDEX_DIR, Passage


class ReasoningStrategyTest(unittest.TestCase):
    def setUp(self):
        self.question = parse_question("q1", "Which rule?\n(A) Rule one\n(B) Rule two")
        self.client = Mock(spec=SolarClient)

    def test_self_consistency_ignores_invalid_votes_and_breaks_ties_by_first_vote(self):
        self.client.complete.side_effect = [
            "[ANSWER]: (B)", "invalid", "[ANSWER]: (A)", "[ANSWER]: (A)", "[ANSWER]: (B)",
        ]
        result, steps = solve(self.client, self.question, (), "self-consistency")
        self.assertEqual(result.choice, "B")
        self.assertEqual(len(steps), 5)
        self.assertTrue(all(call.kwargs["temperature"] == 0.7
                            for call in self.client.complete.call_args_list))
        self.assertEqual(len({call.args[1] for call in self.client.complete.call_args_list}), 1)

    def test_self_refine_uses_latest_valid_answer_within_five_calls(self):
        self.client.complete.side_effect = [
            "[ANSWER]: (A)", "Check rule two.", "[ANSWER]: (B)", "Verify assumption.", "invalid",
        ]
        result, steps = solve(self.client, self.question, (), "self-refine")
        self.assertEqual(result.choice, "B")
        self.assertEqual([step.stage for step in steps],
                         ["initial", "feedback", "refine", "feedback", "refine"])
        self.assertIn("[ANSWER]: (B)", self.client.complete.call_args_list[3].args[1])

    def test_critic_verifies_with_separate_search_and_logs_evidence(self):
        self.client.complete.side_effect = ["[ANSWER]: (A)", "Passage 1 contradicts A.", "[ANSWER]: (B)"]
        hit = Passage(1, "wiki-1", "Verified rule", "Rules", "https://example.com", 1.0)
        search = Mock(return_value=[hit])
        with patch("mmlu.evaluate_mmlu.SolarClient", return_value=self.client):
            with patch("mmlu.evaluate_mmlu.WikiRetriever") as retriever:
                retriever.return_value.search.side_effect = lambda query, _: {"bm25": search(query)}
                trial = run_trials(
                    [Sample(self.question, "B")], ["llm-only"], ["question"], INDEX_DIR,
                    strategy="critic",
                )["llm-only", "none"][0]
        search.assert_called_once_with("Which rule? Rule one")
        self.assertIn("Verified rule", self.client.complete.call_args_list[1].args[1])
        log = trial.log()
        self.assertTrue(log["is_correct"])
        self.assertEqual(log["llm_calls"], 3)
        self.assertEqual(log["reasoning_steps"][1]["verification_passages"][0]["chunk_id"], "wiki-1")
