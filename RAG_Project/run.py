"""Generate a course-format response CSV for an MMLU input file."""

import argparse
from pathlib import Path

from common.reasoning_strategies import STRATEGIES
from mmlu.data_loader import MMLU_INPUT, read_samples
from mmlu.evaluate_mmlu import LLM_ONLY, METHODS, RESULTS_DIR, run_trials, write_responses
from mmlu.query_builder import QUERY_MODES
from mmlu.retriever import INDEX_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=MMLU_INPUT)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "responses.csv")
    parser.add_argument("--method", choices=METHODS, default=LLM_ONLY)
    parser.add_argument("--query-mode", choices=QUERY_MODES, default="question")
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--strategy", choices=STRATEGIES, default="single")
    args = parser.parse_args()
    try:
        samples = read_samples(args.input)
        trials = run_trials(samples, [args.method], [args.query_mode], args.index_dir,
                            strategy=args.strategy)
        write_responses(args.output, next(iter(trials.values())))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {len(samples)} responses to {args.output}")


if __name__ == "__main__":
    main()
