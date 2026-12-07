"""Run MMLU conditions and save retrieval logs, scores, and errors."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from common.answer_generator import GeneratedAnswer
from common.reasoning_strategies import STRATEGIES, ReasoningStep, solve
from common.solar_client import SolarClient
from mmlu.data_loader import MMLU_INPUT, PROJECT_DIR, Sample, read_samples, write_csv
from mmlu.error_analysis import ERROR_FIELDS, find_errors
from mmlu.query_builder import QUERY_MODES, build_query
from mmlu.reranker import RERANK_CANDIDATES, Reranking, rerank_passages
from mmlu.retriever import FUSION_CANDIDATES, INDEX_DIR, RETRIEVAL_METHODS, TOP_K, Passage, WikiRetriever


LLM_ONLY = "llm-only"
METHODS = (LLM_ONLY, *RETRIEVAL_METHODS)
RESULTS_DIR = PROJECT_DIR / "results"
SCORE_FIELDS = (
    "method", "query_mode", "questions", "correct", "accuracy_pct", "invalid_responses",
    "top_k", "candidate_k", "reranker", "rerank_k",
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
    top_k: int | None = None
    candidate_k: int | None = None
    reranking: Reranking | None = None
    rerank_k: int | None = None

    def log(self) -> dict:
        graded = self.generated is not None and self.expected is not None
        prediction = self.generated.choice if self.generated is not None else None
        rerank_calls = int(self.reranking is not None and self.reranking.raw_response is not None)
        record = {
            "question_id": self.question_id,
            "method": self.method,
            "strategy": self.strategy,
            "llm_calls": len(self.steps) + rerank_calls,
            "reasoning_steps": [step.log() for step in self.steps],
            "query_mode": self.query_mode,
            "query": self.query,
            "top_k": self.top_k,
            "candidate_k": self.candidate_k,
            "rerank_k": self.rerank_k,
            "passages": [asdict(passage) for passage in self.passages],
            "raw_response": self.generated.raw_response if self.generated is not None else None,
            "answer_format_error": self.generated.format_error if self.generated is not None else None,
            "prediction": prediction,
            "answer": self.expected if graded else None,
            "is_correct": prediction == self.expected if graded else None,
        }
        if self.reranking is not None:
            record["reranking"] = self.reranking.log()
        return record


def run_trials(
    samples: Sequence[Sample],
    methods: Sequence[str],
    query_modes: Sequence[str],
    index_dir: Path,
    *,
    retrieval_only: bool = False,
    strategy: str = "single",
    top_k: int = TOP_K,
    candidate_k: int = FUSION_CANDIDATES,
    rerank: bool = False,
    rerank_k: int = RERANK_CANDIDATES,
) -> dict[tuple[str, str], list[Trial]]:
    if top_k < 1 or candidate_k < 1:
        raise ValueError("top_k and candidate_k must be positive.")
    methods = tuple(dict.fromkeys(methods))
    modes = tuple(dict.fromkeys(query_modes))
    if retrieval_only and LLM_ONLY in methods:
        raise ValueError("For --retrieval-only, select bm25, faiss, or hybrid with --methods.")

    search_methods = [method for method in methods if method != LLM_ONLY]
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown reasoning strategy: {strategy}")
    if retrieval_only and strategy != "single":
        raise ValueError("Reasoning strategies require answer generation.")
    if rerank and "hybrid" not in search_methods:
        raise ValueError("--rerank requires hybrid retrieval.")
    if rerank_k < 1:
        raise ValueError("--rerank-k must be positive.")
    if rerank and top_k > rerank_k:
        raise ValueError("--top-k must be at most --rerank-k with --rerank.")
    if rerank and strategy in ("self-consistency", "self-refine"):
        raise ValueError("Solar reranking with this strategy exceeds the five-call budget.")
    search_k = max(top_k, min(rerank_k, candidate_k)) if rerank else top_k
    index_methods = list(search_methods)
    if strategy == "critic" and "bm25" not in index_methods:
        index_methods.append("bm25")
    retriever = WikiRetriever(index_dir, index_methods) if index_methods else None

    def verify(query: str) -> Sequence[Passage]:
        assert retriever is not None
        return retriever.search(query, ("bm25",))["bm25"]

    verification_search = verify if strategy == "critic" else None
    uses_vectors = "faiss" in search_methods or "hybrid" in search_methods
    client = SolarClient() if not retrieval_only or uses_vectors else None
    answer_client = client if not retrieval_only else None
    embed_query = client.embed_query if uses_vectors and client is not None else None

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
                candidates_by_method = retriever.search(
                    query, search_methods, k=search_k, candidate_k=candidate_k, embed_query=embed_query,
                )
                for method, candidates in candidates_by_method.items():
                    reranking = None
                    passages: Sequence[Passage] = candidates[:top_k]
                    if rerank and method == "hybrid":
                        assert client is not None
                        reranking = rerank_passages(client, question.text, candidates)
                        passages = reranking.select(top_k)
                    answer, steps = (
                        solve(answer_client, question, passages, strategy, verification_search)
                        if answer_client is not None else (None, ())
                    )
                    trials[method, mode].append(
                        Trial(
                            question_id, method, mode, query, passages, answer, sample.answer,
                            strategy, steps, top_k=top_k,
                            candidate_k=candidate_k if method == "hybrid" else None,
                            reranking=reranking,
                            rerank_k=search_k if reranking is not None else None,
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
                    "top_k": group[0].top_k,
                    "candidate_k": group[0].candidate_k,
                    "reranker": "solar" if group[0].reranking is not None else "none",
                    "rerank_k": group[0].rerank_k,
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
    parser.add_argument("--query-modes", choices=QUERY_MODES, nargs="+", default=QUERY_MODES)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--strategy", choices=STRATEGIES, default="single")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Maximum final passages per question")
    parser.add_argument(
        "--candidate-k", type=int, default=FUSION_CANDIDATES,
        help="Candidates per engine for hybrid fusion (at least top-k)",
    )
    parser.add_argument("--rerank", action="store_true", help="Score fused hybrid passages with Solar")
    parser.add_argument("--rerank-k", type=int, default=RERANK_CANDIDATES,
                        help="Maximum fused passages scored by Solar with --rerank")
    args = parser.parse_args()
    default_directory = RESULTS_DIR / "retrieval" if args.retrieval_only else RESULTS_DIR
    output_dir = args.output_dir or default_directory

    try:
        samples = read_samples(args.input, require_answers=not args.retrieval_only)
        trials = run_trials(
            samples, args.methods, args.query_modes, args.index_dir,
            retrieval_only=args.retrieval_only, strategy=args.strategy, top_k=args.top_k, candidate_k=args.candidate_k,
            rerank=args.rerank, rerank_k=args.rerank_k,
        )
        write_results(output_dir, trials, retrieval_only=args.retrieval_only)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
