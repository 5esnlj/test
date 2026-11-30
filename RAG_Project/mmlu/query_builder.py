"""Build the question-only and question-with-choices search queries."""

import argparse
import json
from pathlib import Path

from mmlu.data_loader import MMLU_INPUT, PROJECT_DIR, Question, read_samples


QUERY_MODES = ("question", "full")


def build_query(question: Question, mode: str) -> str:
    if mode not in QUERY_MODES:
        raise ValueError(f"Unknown query mode {mode!r}.")
    parts = [question.text]
    if mode == "full":
        parts.extend(text for _, text in question.choices)
    return " ".join(" ".join(parts).split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=MMLU_INPUT)
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "results" / "queries.jsonl")
    args = parser.parse_args()
    try:
        samples = read_samples(args.input)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as output:
            for sample in samples:
                question = sample.question
                record = {"question_id": question.question_id}
                record.update({mode: build_query(question, mode) for mode in QUERY_MODES})
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved both query variants for {len(samples)} questions to {args.output}")


if __name__ == "__main__":
    main()
