"""Check the default MMLU set against its source CSVs."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mmlu.data_loader import (
    MMLU_ADDITIONAL_INPUT,
    MMLU_INPUT,
    MMLU_PRACTICE_INPUT,
    merge_mmlu_samples,
    read_samples,
    write_csv,
)


class MMLUDatasetTest(unittest.TestCase):
    def test_default_dataset_reproduces_existing_and_new_questions(self):
        original = read_samples(MMLU_PRACTICE_INPUT, require_answers=True)
        additional = read_samples(MMLU_ADDITIONAL_INPUT, require_answers=True)
        expected = original + additional[1::2]
        self.assertEqual(len(expected), 25)
        self.assertEqual(read_samples(MMLU_INPUT, require_answers=True), expected)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "mmlu.csv"
            count = merge_mmlu_samples(MMLU_PRACTICE_INPUT, MMLU_ADDITIONAL_INPUT, output)
            self.assertEqual(count, 25)
            self.assertEqual(read_samples(output, require_answers=True), expected)

    def test_permuted_choices_deduplicate_by_answer_text(self):
        fields = ("question_id", "prompts", "answers")
        original = {"question_id": "q1", "prompts": "QUESTION1) Which?\n(A) One\n(B) Two", "answers": "(A)"}
        reordered = {"question_id": "q2", "prompts": "QUESTION2) Which?\n(A) Two\n(B) One", "answers": "(B)"}
        with TemporaryDirectory() as directory:
            practice = Path(directory) / "practice.csv"
            additional = Path(directory) / "additional.csv"
            output = Path(directory) / "merged.csv"
            write_csv(practice, fields, [original])
            write_csv(additional, fields, [reordered])
            self.assertEqual(merge_mmlu_samples(practice, additional, output), 1)
            self.assertEqual(read_samples(output, require_answers=True), read_samples(practice, require_answers=True))

            write_csv(additional, fields, [dict(reordered, answers="(A)")])
            with self.assertRaisesRegex(ValueError, "Conflicting answers"):
                merge_mmlu_samples(practice, additional, output)
            self.assertEqual(read_samples(output, require_answers=True)[0].question.question_id, "q1")
