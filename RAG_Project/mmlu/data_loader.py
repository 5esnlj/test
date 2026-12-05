"""Read question CSVs and build the deduplicated MMLU evaluation set."""

import argparse
import csv
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_DIR = Path(__file__).resolve().parents[1]
PRACTICE_INPUT = PROJECT_DIR / "data" / "test_samples.csv"
MMLU_PRACTICE_INPUT = PROJECT_DIR / "data" / "mmlu_samples.csv"
MMLU_ADDITIONAL_INPUT = PROJECT_DIR / "data" / "mmlu_testset_26_50.csv"
MMLU_INPUT = PROJECT_DIR / "data" / "mmlu_eval.csv"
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


def _write_mmlu_samples(destination: Path, samples: list[Sample]) -> int:
    write_csv(
        destination,
        ("question_id", "prompts", "answers"),
        (
            {
                "question_id": sample.question.question_id,
                "prompts": sample.question.original_prompt,
                "answers": f"({sample.answer})",
            }
            for sample in samples
        ),
    )
    return len(samples)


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
    return _write_mmlu_samples(destination, samples[12:])


def merge_mmlu_samples(practice: Path, additional: Path, destination: Path) -> int:
    """Keep the first occurrence of each question and its original choice order."""
    samples = []
    seen_answers: dict[tuple[str, tuple[str, ...]], str] = {}
    seen_ids: set[str] = set()
    for source in (practice, additional):
        for sample in read_samples(source, require_answers=True):
            question = sample.question
            choices = [(label, " ".join(text.split())) for label, text in question.choices]
            key = (" ".join(question.text.split()), tuple(sorted(text for _, text in choices)))
            correct_text = next(text for label, text in choices if label == sample.answer)
            if key in seen_answers:
                if seen_answers[key] != correct_text:
                    raise ValueError(f"{source}: Conflicting answers for repeated question {question.question_id}.")
                continue
            if question.question_id in seen_ids:
                raise ValueError(f"{source}: Duplicate question ID {question.question_id} for different questions.")
            seen_answers[key] = correct_text
            seen_ids.add(question.question_id)
            samples.append(sample)
    return _write_mmlu_samples(destination, samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Source practice CSV")
    parser.add_argument("--additional-input", type=Path, help="Additional MMLU CSV for the merge")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--practice-only", action="store_true", help="Extract MMLU from the original mixed CSV")
    args = parser.parse_args()
    try:
        if args.practice_only:
            output = args.output or MMLU_PRACTICE_INPUT
            count = extract_practice_mmlu(args.input or PRACTICE_INPUT, output)
        else:
            output = args.output or MMLU_INPUT
            count = merge_mmlu_samples(
                args.input or MMLU_PRACTICE_INPUT, args.additional_input or MMLU_ADDITIONAL_INPUT, output,
            )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {count} MMLU questions to {output}")


if __name__ == "__main__":
    main()
