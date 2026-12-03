"""Exercise selection of process-verification and revision calls offline."""

import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from common.reasoning_strategies import solve
from common.solar_client import ChatCompletion, SolarClient
from mmlu.data_loader import Sample, parse_question
from mmlu.evaluate_mmlu import run_trials, write_results
from mmlu.retriever import INDEX_DIR, Passage


STEP_TYPES = (
    "question_analysis",
    "knowledge_identification",
    "knowledge_application",
    "option_evaluation",
    "conclusion",
)


def solution(choice, *, revision_reason=None):
    steps = [
        {
            "id": number,
            "type": step_type,
            "content": f"Check {step_type} for option {choice}.",
            "evidence_ids": ["wiki-1"] if number == 3 else [],
        }
        for number, step_type in enumerate(STEP_TYPES, start=1)
    ]
    payload = {"steps": steps, "answer": choice}
    if revision_reason is not None:
        payload["revision_reason"] = revision_reason
    return json.dumps(payload)


def verdicts(verdict="PASS", affects_answer=False):
    return json.dumps({"steps": [
        {
            "step_id": number,
            "verdict": verdict if number == 3 else "PASS",
            "feedback": "Check the effective date in the passage.",
            "evidence_ids": ["wiki-1"] if number == 3 else [],
            "affects_answer": affects_answer if number == 3 else False,
        }
        for number in range(1, 6)
    ]})


class ProcessVerificationTest(unittest.TestCase):
    def setUp(self):
        self.question = parse_question("q1", "Which rule applies in June?\n(A) Rule one\n(B) Rule two")
        self.passages = (Passage(1, "wiki-1", "Rule two applies starting in June.",
                                 "Rules", "https://example.com", 1.0),)
        self.client = Mock(spec=SolarClient)

    def set_responses(self, *responses):
        self.client.reset_mock()
        self.client.complete_with_usage.side_effect = [ChatCompletion(response, 100, 0.25)
                                                       for response in responses]

    def test_answer_affecting_failure_triggers_one_revision(self):
        self.set_responses(solution("A"), verdicts("FAIL", True),
                           solution("B", revision_reason="Rule two applies starting in June."))
        additional_search = Mock()

        answer, steps = solve(self.client, self.question, self.passages,
                              "process-verify", additional_search)

        self.assertEqual(answer.response, "[ANSWER]: (B)")
        self.assertEqual([step.stage for step in steps], ["initial", "verify", "revise"])
        self.assertEqual(self.client.complete_with_usage.call_count, 3)
        additional_search.assert_not_called()
        for call in self.client.complete_with_usage.call_args_list:
            user_prompt = call.args[1]
            self.assertIn(self.question.original_prompt, user_prompt)
            self.assertIn(self.passages[0].text, user_prompt)
            self.assertIn(self.passages[0].chunk_id, user_prompt)

    def test_no_revision_for_pass_uncertainty_or_noncritical_failure(self):
        for verdict, affects_answer in (("PASS", False), ("UNCERTAIN", True), ("FAIL", False)):
            with self.subTest(verdict=verdict, affects_answer=affects_answer):
                self.set_responses(solution("A"), verdicts(verdict, affects_answer))

                answer, steps = solve(self.client, self.question, self.passages, "process-verify")

                self.assertEqual(answer.choice, "A")
                self.assertEqual([step.stage for step in steps], ["initial", "verify"])
                self.assertEqual(self.client.complete_with_usage.call_count, 2)

    def test_incomplete_verification_preserves_initial_answer(self):
        incomplete = json.loads(verdicts("FAIL", True))
        incomplete["steps"].pop()
        self.set_responses(solution("A"), json.dumps(incomplete))

        answer, steps = solve(self.client, self.question, self.passages, "process-verify")

        self.assertEqual(answer.choice, "A")
        self.assertEqual([step.stage for step in steps], ["initial", "verify"])
        self.assertEqual(self.client.complete_with_usage.call_count, 2)

    def test_hallucinated_citation_cannot_trigger_revision(self):
        feedback = json.loads(verdicts("FAIL", True))
        feedback["steps"][2]["evidence_ids"] = ["invented-chunk"]
        self.set_responses(solution("A"), json.dumps(feedback))

        answer, steps = solve(self.client, self.question, self.passages, "process-verify")

        self.assertEqual(answer.choice, "A")
        self.assertEqual([step.stage for step in steps], ["initial", "verify"])

    def test_unusable_initial_steps_preserve_valid_choice(self):
        self.set_responses('{"answer":"A","steps":[]}')

        answer, steps = solve(self.client, self.question, self.passages, "process-verify")

        self.assertEqual(answer.choice, "A")
        self.assertEqual([step.stage for step in steps], ["initial"])

    def test_invalid_revision_preserves_initial_answer(self):
        for revision in ("truncated JSON", solution("B"),
                         solution("C", revision_reason="Option C is unlisted.")):
            with self.subTest(revision=revision):
                self.set_responses(solution("A"), verdicts("FAIL", True), revision)

                answer, steps = solve(self.client, self.question, self.passages, "process-verify")

                self.assertEqual(answer.choice, "A")
                self.assertEqual([step.stage for step in steps], ["initial", "verify", "revise"])
                self.assertEqual(self.client.complete_with_usage.call_count, 3)

    def test_stepwise_controls_use_one_and_two_calls(self):
        self.set_responses(solution("A"))
        answer, steps = solve(self.client, self.question, self.passages, "stepwise")
        self.assertEqual(answer.choice, "A")
        self.assertEqual([step.stage for step in steps], ["initial"])
        self.assertEqual(self.client.complete_with_usage.call_count, 1)

        self.set_responses(solution("A"), solution("B"))
        answer, steps = solve(self.client, self.question, self.passages, "stepwise-review")
        self.assertEqual(answer.choice, "B")
        self.assertEqual([step.stage for step in steps], ["initial", "review"])
        self.assertEqual(self.client.complete_with_usage.call_count, 2)

    def test_evaluation_records_correction_and_corruption_separately(self):
        samples = [Sample(parse_question(f"q{number}", self.question.original_prompt), answer)
                   for number, answer in enumerate(("B", "A", "B"), start=1)]

        def no_citations(raw):
            payload = json.loads(raw)
            for step in payload["steps"]:
                step["evidence_ids"] = []
            return json.dumps(payload)

        initial, revised = solution("A"), solution("B", revision_reason="Apply the second rule.")
        fail = verdicts("FAIL", True)
        raw_responses = (initial, fail, revised, initial, fail, revised, solution("B"), verdicts())
        self.client.complete_with_usage.side_effect = [
            ChatCompletion(no_citations(raw), 100 if index < 7 else None, 0.25)
            for index, raw in enumerate(raw_responses)
        ]
        with patch("mmlu.evaluate_mmlu.SolarClient", return_value=self.client):
            trials = run_trials(samples, ["llm-only"], ["question"], INDEX_DIR,
                                strategy="process-verify")
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            directory = Path(tmp)
            write_results(directory, trials, retrieval_only=False)
            with (directory / "process_verification_metrics.csv").open(newline="", encoding="utf-8") as stream:
                metrics = next(csv.DictReader(stream))
            with (directory / "responses_llm-only_none.csv").open(newline="", encoding="utf-8") as stream:
                responses = [row["responses"] for row in csv.DictReader(stream)]

        self.assertEqual(responses, ["[ANSWER]: (B)"] * 3)
        self.assertEqual(float(metrics["initial_accuracy_pct"]), 66.67)
        self.assertEqual(float(metrics["final_accuracy_pct"]), 66.67)
        self.assertEqual(int(metrics["corrected"]), 1)
        self.assertEqual(int(metrics["corrupted"]), 1)
        self.assertEqual(int(metrics["answer_changes"]), 2)
        self.assertEqual(float(metrics["correction_rate_pct"]), 100)
        self.assertEqual(float(metrics["corruption_rate_pct"]), 50)
        self.assertEqual(float(metrics["average_llm_calls"]), 2.67)
        self.assertEqual(float(metrics["average_total_tokens"]), 300)
        self.assertEqual(int(metrics["token_usage_questions"]), 2)
        self.assertEqual(float(metrics["average_generation_seconds"]), 0.667)
