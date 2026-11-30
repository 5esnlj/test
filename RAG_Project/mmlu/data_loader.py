"""Read the course CSV and extract its MMLU practice subset."""

import argparse
import csv
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_DIR = Path(__file__).resolve().parents[1]
PRACTICE_INPUT = PROJECT_DIR / "data" / "test_samples.csv"
MMLU_INPUT = PROJECT_DIR / "data" / "mmlu_samples.csv"
OPTION = re.compile(r"^\s*\(([A-J])\)\s*(.*)$")
QUESTION_PREFIXES = re.compile(r"^(?:QUESTION\s*\d+\)\s*)+", re.IGNORECASE)
QUESTION_NUMBER = re.compile(r"^\s*QUESTION\s*(\d+)\)", re.IGNORECASE)
ANSWER = re.compile(r"\(([A-J])\)|([A-J])")


@dataclass(frozen=True)
class Question:
    question_id: str
    text: str
    choices: tuple[tuple[str, str], ...]
    original_prompt: str

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(label for label, _ in self.choices)


@dataclass(frozen=True)
class Sample:
    question: Question
    answer: str | None


def parse_question(question_id: str, prompt: str) -> Question:
    question_lines: list[str] = []
    option_lines: list[tuple[str, list[str]]] = []
    for line in prompt.splitlines():
        match = OPTION.match(line)
        if match:
            option_lines.append((match[1], [match[2]]))
        elif option_lines:
            option_lines[-1][1].append(line)
        else:
            question_lines.append(line)

    question_text = QUESTION_PREFIXES.sub("", "\n".join(question_lines).strip())
    choices = tuple(
        (label, "\n".join(lines).strip()) for label, lines in option_lines
    )
    labels = "".join(label for label, _ in choices)
    if not question_text:
        raise ValueError(f"{question_id}: Missing question text.")
    if (
        len(choices) < 2
        or labels != "ABCDEFGHIJ"[:len(choices)]
        or any(not text for _, text in choices)
    ):
        raise ValueError(f"{question_id}: Expected consecutive, nonempty choices starting at (A).")
    return Question(question_id, question_text, choices, prompt)


def read_samples(path: Path, *, require_answers: bool = False) -> list[Sample]:
    samples = []
    seen_ids = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        headings = reader.fieldnames or []
        if "prompts" not in headings or (require_answers and "answers" not in headings):
            raise ValueError(f"{path}: Expected a prompts column and an answers column for grading.")
        for number, row in enumerate(reader, start=1):
            supplied_id = row.get("question_id") or ""
            question_id = supplied_id if supplied_id.strip() else f"row-{number:04d}"
            if question_id in seen_ids:
                raise ValueError(f"{path}: Duplicate question ID {question_id}.")
            seen_ids.add(question_id)
            question = parse_question(question_id, row.get("prompts") or "")

            answer = None
            if require_answers:
                raw_answer = (row.get("answers") or "").strip()
                match = ANSWER.fullmatch(raw_answer)
                answer = (match[1] or match[2]) if match else None
                if answer not in question.labels:
                    raise ValueError(f"{question_id}: Grading requires a valid answer choice.")
            samples.append(Sample(question, answer))
    if not samples:
        raise ValueError(f"{path}: No questions found.")
    return samples


def write_csv(
    path: Path,
    fields: Iterable[str],
    rows: Iterable[Mapping[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        staged_path = Path(staging) / path.name
        with staged_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(rows)
        staged_path.replace(path)


def extract_practice_mmlu(source: Path, destination: Path) -> int:
    samples = read_samples(source, require_answers=True)
    numbers = [
        QUESTION_NUMBER.match(sample.question.original_prompt) for sample in samples
    ]
    if len(samples) != 25 or any(
        match is None or int(match[1]) != number
        for number, match in enumerate(numbers, start=1)
    ):
        raise ValueError("Expected the supplied practice file with QUESTION1 through QUESTION25 in order.")
    mmlu = samples[12:]
    write_csv(
        destination,
        ("question_id", "prompts", "answers"),
        (
            {
                "question_id": sample.question.question_id,
                "prompts": sample.question.original_prompt,
                "answers": f"({sample.answer})",
            }
            for sample in mmlu
        ),
    )
    return len(mmlu)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PRACTICE_INPUT)
    parser.add_argument("--output", type=Path, default=MMLU_INPUT)
    args = parser.parse_args()
    try:
        count = extract_practice_mmlu(args.input, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {count} MMLU questions to {args.output}")


if __name__ == "__main__":
    main()
