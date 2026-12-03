"""Run MMLU conditions and save retrieval logs, scores, and errors."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from common.answer_generator import GeneratedAnswer
from common.reasoning_strategies import STEPWISE_STRATEGIES, STRATEGIES, ReasoningStep, solve
from common.solar_client import SolarClient
from mmlu.data_loader import MMLU_INPUT, PROJECT_DIR, Sample, read_samples, write_csv
from mmlu.error_analysis import ERROR_FIELDS, find_errors
from mmlu.query_builder import QUERY_MODES, build_query
from mmlu.retriever import INDEX_DIR, RETRIEVAL_METHODS, Passage, WikiRetriever


LLM_ONLY = "llm-only"
METHODS = (LLM_ONLY, *RETRIEVAL_METHODS)
RESULTS_DIR = PROJECT_DIR / "results"
SCORE_FIELDS = (
    "method", "query_mode", "questions", "correct", "accuracy_pct", "invalid_responses"
)
PROCESS_FIELDS = (
    "strategy", "method", "query_mode", "questions", "initial_accuracy_pct", "final_accuracy_pct",
    "corrected", "corrupted", "answer_changes", "correction_rate_pct", "corruption_rate_pct",
    "answer_change_rate_pct", "revision_attempts", "average_llm_calls", "average_total_tokens",
    "token_usage_questions", "average_generation_seconds",
)


@dataclass(frozen=True)
class Trial:
    question_id: str
    method: str
    query_mode: str
    query: str | None
    passages: Sequence[Passage]
    generated: GeneratedAnswer | None
    expected: str | None
    strategy: str = "single"
    steps: tuple[ReasoningStep, ...] = ()

    def log(self) -> dict:
        graded = self.generated is not None and self.expected is not None
        prediction = self.generated.choice if self.generated is not None else None
        log = {
            "question_id": self.question_id,
            "method": self.method,
            "strategy": self.strategy,
            "llm_calls": len(self.steps),
            "reasoning_steps": [step.log() for step in self.steps],
            "query_mode": self.query_mode,
            "query": self.query,
            "passages": [asdict(passage) for passage in self.passages],
            "raw_response": self.generated.raw_response if self.generated is not None else None,
            "answer_format_error": self.generated.format_error if self.generated is not None else None,
            "prediction": prediction,
            "answer": self.expected if graded else None,
            "is_correct": prediction == self.expected if graded else None,
        }
        if self.strategy in STEPWISE_STRATEGIES and self.steps:
            initial_prediction = self.steps[0].choice
            log.update(
                initial_prediction=initial_prediction,
                initial_is_correct=initial_prediction == self.expected if graded else None,
                answer_changed=initial_prediction != prediction,
                revision_attempted=any(step.stage == "revise" for step in self.steps),
            )
        return log


def run_trials(
    samples: Sequence[Sample],
    methods: Sequence[str],
    query_modes: Sequence[str],
    index_dir: Path,
    *,
    retrieval_only: bool = False,
    strategy: str = "single",
) -> dict[tuple[str, str], list[Trial]]:
    methods = tuple(dict.fromkeys(methods))
    modes = tuple(dict.fromkeys(query_modes))
    if retrieval_only and LLM_ONLY in methods:
        raise ValueError("For --retrieval-only, select bm25, faiss, or hybrid with --methods.")

    search_methods = [method for method in methods if method != LLM_ONLY]
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown reasoning strategy: {strategy}")
    if retrieval_only and strategy != "single":
        raise ValueError("Reasoning strategies require answer generation.")
    index_methods = list(search_methods)
    if strategy == "critic" and "bm25" not in index_methods:
        index_methods.append("bm25")
    retriever = WikiRetriever(index_dir, index_methods) if index_methods else None

    def verify(query: str) -> Sequence[Passage]:
        assert retriever is not None
        return retriever.search(query, ("bm25",))["bm25"]

    verification_search = verify if strategy == "critic" else None
    uses_vectors = "faiss" in search_methods or "hybrid" in search_methods
    answer_client = None if retrieval_only else SolarClient()
    embed_query = None
    if uses_vectors:
        embedding_client = answer_client if answer_client is not None else SolarClient()
        embed_query = embedding_client.embed_query

    trials: dict[tuple[str, str], list[Trial]] = {}
    if LLM_ONLY in methods:
        trials[LLM_ONLY, "none"] = []
    for method in search_methods:
        for mode in modes:
            trials[method, mode] = []

    for sample in samples:
        question = sample.question
        question_id = question.question_id
        try:
            if LLM_ONLY in methods and answer_client is not None:
                answer, steps = solve(answer_client, question, (), strategy, verification_search)
                trials[LLM_ONLY, "none"].append(
                    Trial(question_id, LLM_ONLY, "none", None, (), answer, sample.answer, strategy, steps)
                )
            if retriever is None or not search_methods:
                continue
            for mode in modes:
                query = build_query(question, mode)
                passages_by_method = retriever.search(query, search_methods, embed_query=embed_query)
                for method, passages in passages_by_method.items():
                    answer, steps = (
                        solve(answer_client, question, passages, strategy, verification_search)
                        if answer_client is not None else (None, ())
                    )
                    trials[method, mode].append(
                        Trial(question_id, method, mode, query, passages, answer, sample.answer,
                              strategy, steps)
                    )
        except (RuntimeError, ValueError) as error:
            raise RuntimeError(f"{question_id}: {error}") from None
    return trials


def write_responses(path: Path, trials: Sequence[Trial]) -> None:
    rows = []
    for trial in trials:
        generated = trial.generated
        if generated is None:
            raise ValueError(f"{trial.question_id}: No generated answer to write.")
        rows.append({"question_id": trial.question_id, "responses": generated.response})
    write_csv(path, ("question_id", "responses"), rows)


def _process_metrics(logs: Sequence[dict], method: str, mode: str) -> dict:
    count = len(logs)
    initial_correct = sum(log["initial_is_correct"] is True for log in logs)
    final_correct = sum(log["is_correct"] is True for log in logs)
    corrected = sum(log["initial_is_correct"] is False and log["is_correct"] is True for log in logs)
    corrupted = sum(log["initial_is_correct"] is True and log["is_correct"] is False for log in logs)
    changes = sum(log["answer_changed"] for log in logs)
    token_totals = []
    seconds = 0.0
    for log in logs:
        steps = log["reasoning_steps"]
        tokens = [step["total_tokens"] for step in steps]
        if all(token is not None for token in tokens):
            token_totals.append(sum(tokens))
        seconds += sum(step["latency_seconds"] for step in steps)
    initially_wrong = count - initial_correct
    return {
        "strategy": logs[0]["strategy"], "method": method, "query_mode": mode, "questions": count,
        "initial_accuracy_pct": round(100 * initial_correct / count, 2),
        "final_accuracy_pct": round(100 * final_correct / count, 2),
        "corrected": corrected, "corrupted": corrupted, "answer_changes": changes,
        "correction_rate_pct": round(100 * corrected / initially_wrong, 2) if initially_wrong else None,
        "corruption_rate_pct": round(100 * corrupted / initial_correct, 2) if initial_correct else None,
        "answer_change_rate_pct": round(100 * changes / count, 2),
        "revision_attempts": sum(log["revision_attempted"] for log in logs),
        "average_llm_calls": round(sum(log["llm_calls"] for log in logs) / count, 2),
        "average_total_tokens": round(sum(token_totals) / len(token_totals), 2) if token_totals else None,
        "token_usage_questions": len(token_totals),
        "average_generation_seconds": round(seconds / count, 3),
    }


def write_results(
    directory: Path,
    trials: dict[tuple[str, str], list[Trial]],
    *,
    retrieval_only: bool,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    logs = []
    scores = []
    process_scores = []
    with TemporaryDirectory(dir=directory) as staging:
        staging_dir = Path(staging)
        for (method, mode), group in trials.items():
            run_logs = [trial.log() for trial in group]
            logs.extend(run_logs)
            if retrieval_only:
                continue
            count = len(run_logs)
            correct = sum(log["is_correct"] is True for log in run_logs)
            scores.append(
                {
                    "method": method,
                    "query_mode": mode,
                    "questions": count,
                    "correct": correct,
                    "accuracy_pct": round(100 * correct / count, 2),
                    "invalid_responses": sum(log["prediction"] is None for log in run_logs),
                }
            )
            write_responses(staging_dir / f"responses_{method}_{mode}.csv", group)
            if group[0].strategy in STEPWISE_STRATEGIES:
                process_scores.append(_process_metrics(run_logs, method, mode))

        with (staging_dir / "retrieval_logs.jsonl").open("w", encoding="utf-8") as output:
            for log in logs:
                output.write(json.dumps(log, ensure_ascii=False, allow_nan=False) + "\n")
        if not retrieval_only:
            write_csv(staging_dir / "experiment_results.csv", SCORE_FIELDS, scores)
            write_csv(staging_dir / "error_analysis.csv", ERROR_FIELDS, find_errors(logs))
            if process_scores:
                write_csv(staging_dir / "process_verification_metrics.csv", PROCESS_FIELDS, process_scores)

        for file in staging_dir.iterdir():
            file.replace(directory / file.name)

    for score in scores:
        print(
            f"{score['method']}/{score['query_mode']} "
            f"{score['correct']}/{score['questions']} ({score['accuracy_pct']:.2f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=MMLU_INPUT)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=[LLM_ONLY])
    parser.add_argument("--query-modes", choices=QUERY_MODES, nargs="+", default=QUERY_MODES)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--strategy", choices=STRATEGIES, default="single")
    args = parser.parse_args()
    default_directory = RESULTS_DIR / "retrieval" if args.retrieval_only else RESULTS_DIR
    output_dir = args.output_dir or default_directory

    try:
        samples = read_samples(args.input, require_answers=not args.retrieval_only)
        trials = run_trials(
            samples, args.methods, args.query_modes, args.index_dir,
            retrieval_only=args.retrieval_only, strategy=args.strategy,
        )
        write_results(output_dir, trials, retrieval_only=args.retrieval_only)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
