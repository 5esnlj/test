"""Run MMLU conditions and save retrieval logs, scores, and errors."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from common.answer_generator import GeneratedAnswer, generate_answer
from common.solar_client import SolarClient
from mmlu.data_loader import MMLU_INPUT, PROJECT_DIR, Sample, read_samples, write_csv
from mmlu.error_analysis import ERROR_FIELDS, find_errors
from mmlu.query_builder import (
    ALL_QUERY_MODES,
    KEYPHRASE_MODES,
    QUERY_MODES,
    SOLAR_QUERY_MODES,
    QueryPlan,
    build_query,
    build_search_query,
    extract_keyphrases,
)
from mmlu.retriever import INDEX_DIR, RETRIEVAL_METHODS, CandidateRanking, Passage, WikiRetriever


LLM_ONLY = "llm-only"
METHODS = (LLM_ONLY, *RETRIEVAL_METHODS)
RESULTS_DIR = PROJECT_DIR / "results"
SCORE_FIELDS = (
    "method", "query_mode", "questions", "correct", "accuracy_pct", "invalid_responses"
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
    query_plan: QueryPlan | None = None
    candidate_rankings: tuple[CandidateRanking, ...] = ()

    def log(self) -> dict:
        graded = self.generated is not None and self.expected is not None
        prediction = self.generated.choice if self.generated is not None else None
        log = {
            "question_id": self.question_id,
            "method": self.method,
            "query_mode": self.query_mode,
            "query": self.query,
            "passages": [asdict(passage) for passage in self.passages],
            "raw_response": self.generated.raw_response if self.generated is not None else None,
            "answer_format_error": self.generated.format_error if self.generated is not None else None,
            "prediction": prediction,
            "answer": self.expected if graded else None,
            "is_correct": prediction == self.expected if graded else None,
        }
        if self.query_plan is not None:
            log.update(
                search_queries=self.query_plan.texts,
                keyphrases=self.query_plan.keyphrases,
                query_fallback_reason=self.query_plan.fallback_reason,
                candidate_rankings=[
                    {
                        "method": ranking.method,
                        "query": ranking.query,
                        "candidates": [
                            {"rank": rank, "chunk_id": chunk_id, "score": score}
                            for rank, (chunk_id, score) in enumerate(ranking.candidates, start=1)
                        ],
                    }
                    for ranking in self.candidate_rankings
                ],
            )
        return log


def run_trials(
    samples: Sequence[Sample],
    methods: Sequence[str],
    query_modes: Sequence[str],
    index_dir: Path,
    *,
    retrieval_only: bool = False,
) -> dict[tuple[str, str], list[Trial]]:
    methods = tuple(dict.fromkeys(methods))
    modes = tuple(dict.fromkeys(query_modes))
    if retrieval_only and LLM_ONLY in methods:
        raise ValueError("For --retrieval-only, select bm25, faiss, or hybrid with --methods.")

    search_methods = [method for method in methods if method != LLM_ONLY]
    retriever = WikiRetriever(index_dir, search_methods) if search_methods else None
    uses_vectors = "faiss" in search_methods or "hybrid" in search_methods
    uses_solar_queries = retriever is not None and any(mode in SOLAR_QUERY_MODES for mode in modes)
    uses_keyphrases = retriever is not None and any(mode in KEYPHRASE_MODES for mode in modes)
    term_idf = retriever.term_idf() if retriever is not None and uses_keyphrases else {}
    client = SolarClient() if not retrieval_only or uses_vectors or uses_solar_queries else None
    answer_client = client if not retrieval_only else None
    complete_query = client.complete if client is not None and uses_solar_queries else None
    embed_query = lru_cache(maxsize=128)(client.embed_query) if client is not None and uses_vectors else None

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
                answer = generate_answer(answer_client, question)
                trials[LLM_ONLY, "none"].append(
                    Trial(question_id, LLM_ONLY, "none", None, (), answer, sample.answer)
                )
            if retriever is None:
                continue
            keyphrases = extract_keyphrases(build_query(question, "question"), term_idf) if uses_keyphrases else ()
            for mode in modes:
                plan = build_search_query(question, mode, keyphrases=keyphrases, complete=complete_query)
                results = retriever.search_plan(plan, search_methods, embed_query=embed_query)
                for method, result in results.items():
                    answer = (
                        generate_answer(answer_client, question, result.passages)
                        if answer_client is not None else None
                    )
                    trials[method, mode].append(
                        Trial(
                            question_id, method, mode, "\n".join(plan.texts), result.passages,
                            answer, sample.answer, plan, result.rankings,
                        )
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


def write_results(
    directory: Path,
    trials: dict[tuple[str, str], list[Trial]],
    *,
    retrieval_only: bool,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    logs = []
    scores = []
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

        with (staging_dir / "retrieval_logs.jsonl").open("w", encoding="utf-8") as output:
            for log in logs:
                output.write(json.dumps(log, ensure_ascii=False, allow_nan=False) + "\n")
        if not retrieval_only:
            write_csv(staging_dir / "experiment_results.csv", SCORE_FIELDS, scores)
            write_csv(staging_dir / "error_analysis.csv", ERROR_FIELDS, find_errors(logs))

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
    parser.add_argument("--query-modes", choices=ALL_QUERY_MODES, nargs="+", default=QUERY_MODES)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    default_directory = RESULTS_DIR / "retrieval" if args.retrieval_only else RESULTS_DIR
    output_dir = args.output_dir or default_directory

    try:
        samples = read_samples(args.input, require_answers=not args.retrieval_only)
        trials = run_trials(
            samples, args.methods, args.query_modes, args.index_dir,
            retrieval_only=args.retrieval_only,
        )
        write_results(output_dir, trials, retrieval_only=args.retrieval_only)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
