"""Give Solar the original question, all options, and any retrieved passages."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from common.solar_client import SolarClient
from mmlu.data_loader import Question
from mmlu.retriever import Passage


SYSTEM_PROMPT = (
    "Solve the multiple-choice question. First, write one short sentence giving "
    "the decisive evidence or calculation for your choice. "
    "Ground the explanation in the question and any directly relevant reference "
    "passages. Use your knowledge when the supplied information is insufficient. "
    "Then write the answer tag on a line by itself, even for a calculation question. "
    "Use exactly one tag in the form [ANSWER]: (X), where X is the uppercase letter "
    "of a listed option. End the response immediately after that line."
)
TAG = re.compile(r"\[ANSWER\]:\s*\(([A-J])\)")
BARE_TAG = re.compile(r"\[ANSWER\]:[ \t]*([A-J])")


@dataclass(frozen=True)
class GeneratedAnswer:
    raw_response: str
    choice: str | None
    parse_error: str | None = None

    @property
    def format_error(self) -> str | None:
        if self.choice is not None:
            return None
        if self.parse_error is not None:
            return self.parse_error
        return "invalid_answer_tag" if "[ANSWER]" in self.raw_response else "missing_answer_tag"

    @property
    def response(self) -> str:
        if self.choice is None:
            return "Invalid answer format"
        return f"[ANSWER]: ({self.choice})"


def question_prompt(question: Question, passages: Sequence[Passage]) -> str:
    evidence = "\n\n".join(
        f"[{passage.rank}] {passage.title}\n{passage.url}\n{passage.text}"
        for passage in passages
    )
    return f"{question.original_prompt}\n\nReference passages\n{evidence or '(none)'}"


def generate_answer(
    client: SolarClient, question: Question, passages: Sequence[Passage] = ()
) -> GeneratedAnswer:
    raw_response = client.complete(SYSTEM_PROMPT, question_prompt(question, passages))
    return parse_answer(raw_response, question)


def parse_answer(raw_response: str, question: Question) -> GeneratedAnswer:
    choice = None
    if raw_response.count("[ANSWER]") == 1:
        final_line = raw_response.rstrip().rpartition("\n")[2].strip()
        match = TAG.search(raw_response) or BARE_TAG.fullmatch(final_line)
        if match and match[1] in question.labels:
            choice = match[1]
    return GeneratedAnswer(raw_response, choice)
