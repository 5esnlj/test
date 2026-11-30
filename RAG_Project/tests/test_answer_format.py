"""Regression tests for parsing and reporting Solar answer tags."""

import unittest
from unittest.mock import Mock

from common.answer_generator import generate_answer
from common.solar_client import SolarClient
from mmlu.data_loader import parse_question
from mmlu.error_analysis import find_errors
from mmlu.evaluate_mmlu import Trial


class AnswerFormatTest(unittest.TestCase):
    def test_final_bare_tag_is_normalized_and_raw_response_is_preserved(self):
        client = Mock(spec=SolarClient)
        question = parse_question("row-0001", "What is 2 + 2?\n(A) 3\n(B) 4")
        for tag in ("[ANSWER]: (B)", "[ANSWER]: B"):
            with self.subTest(tag=tag):
                raw = f"Two plus two equals four.\n\n{tag}\n"
                client.complete.return_value = raw
                answer = generate_answer(client, question)
                self.assertEqual(answer.response, "[ANSWER]: (B)")
                self.assertEqual(answer.raw_response, raw)
                self.assertIsNone(answer.format_error)

    def test_missing_and_invalid_tags_are_reported_separately(self):
        client = Mock(spec=SolarClient)
        question = parse_question("row-0001", "What is 2 + 2?\n(A) 3\n(B) 4")
        for raw, category in (
            ("Two plus two equals four, which is (B).", "missing_answer_tag"),
            ("[ANSWER]: B\nTwo plus two equals four.", "invalid_answer_tag"),
            ("[ANSWER]: (B", "invalid_answer_tag"),
            ("[ANSWER]: C", "invalid_answer_tag"),
            ("[ANSWER]: B\n[ANSWER]: (B)", "invalid_answer_tag"),
        ):
            with self.subTest(raw=raw):
                client.complete.return_value = raw
                answer = generate_answer(client, question)
                self.assertIsNone(answer.choice)
                self.assertEqual(answer.response, "Invalid answer format")
                trial = Trial(question.question_id, "llm-only", "none", None, (), answer, "B")
                log = trial.log()
                self.assertEqual(log["answer_format_error"], category)
                self.assertEqual(find_errors([log])[0]["review_category"], category)
