"""Give Solar the original question, all options, and any retrieved passages."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from common.solar_client import SolarClient
from mmlu.data_loader import Question
from mmlu.retriever import Passage


SYSTEM_PROMPT = (
    "Solve the multiple-choice question. First, write one or two short sentences "
    "explaining the key evidence or calculation that supports your choice. "
    "Ground the explanation in the question and any directly relevant reference "
    "passages. Use your knowledge when the supplied information is insufficient. "
    "On the final line, write exactly one answer tag in the form [ANSWER]: (X), "
    "where X is the uppercase letter of a listed option."
)
TAG = re.compile(r"\[ANSWER\]:\s*\(([A-J])\)")


@dataclass(frozen=True)
class GeneratedAnswer:
    raw_response: str
    choice: str | None

    @property
    def response(self) -> str:
        if self.choice is None:
            return "Invalid answer format"
        return f"[ANSWER]: ({self.choice})"


def generate_answer(
    client: SolarClient, question: Question, passages: Sequence[Passage] = ()
) -> GeneratedAnswer:
    evidence = "\n\n".join(
        f"[{passage.rank}] {passage.title}\n{passage.url}\n{passage.text}"
        for passage in passages
    )
    user_prompt = (
        f"{question.original_prompt}\n\nReference passages\n{evidence or '(none)'}"
    )
    raw_response = client.complete(SYSTEM_PROMPT, user_prompt)
    matches = TAG.findall(raw_response)
    choice = None
    if raw_response.count("[ANSWER]") == 1 and len(matches) == 1 and matches[0] in question.labels:
        choice = matches[0]
    return GeneratedAnswer(raw_response, choice)
