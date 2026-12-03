"""Run MMLU conditions and save retrieval logs, scores, and errors."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from common.answer_generator import GeneratedAnswer, generate_answer
from common.solar_client import SolarClient
from mmlu.data_loader import MMLU_INPUT, PROJECT_DIR, Sample, read_samples, write_csv
from mmlu.error_analysis import ERROR_FIELDS, find_errors
from mmlu.passage_selection import CANDIDATE_K, SELECTION_MODES, Selection, compare_selections, extract_phrases
from mmlu.query_builder import QUERY_MODES, build_query
from mmlu.retriever import INDEX_DIR, RETRIEVAL_METHODS, TOP_K, Passage, WikiRetriever


LLM_ONLY = "llm-only"
METHODS = (LLM_ONLY, *RETRIEVAL_METHODS)
RESULTS_DIR = PROJECT_DIR / "results"
SCORE_FIELDS = (
    "method", "query_mode", "questions", "correct", "accuracy_pct", "invalid_responses"
)
TrialKey = tuple[str, str] | tuple[str, str, str]


@dataclass(frozen=True)
class Trial:
    question_id: str
    method: str
    query_mode: str
    query: str | None
    passages: Sequence[Passage]
    generated: GeneratedAnswer | None
    expected: str | None
    selection_mode: str | None = None
    selection: Selection | None = None
    phrases: tuple[str, ...] = ()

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
        if self.selection is not None:
            log.update(
                selection_mode=self.selection_mode,
                candidate_k=CANDIDATE_K,
                phrases=self.phrases,
                candidates=[
                    candidate.log(rank)
                    for rank, candidate in enumerate(self.selection.candidates, start=1)
                ],
                skipped_duplicates=[asdict(item) for item in self.selection.skipped_duplicates],
            )
        return log


def run_trials(
    samples: Sequence[Sample],
    methods: Sequence[str],
    query_modes: Sequence[str],
    index_dir: Path,
    *,
    retrieval_only: bool = False,
    selection_modes: Sequence[str] = (),
) -> dict[TrialKey, list[Trial]]:
    methods = tuple(dict.fromkeys(methods))
    modes = tuple(dict.fromkeys(query_modes))
    selection_modes = tuple(dict.fromkeys(selection_modes))
    if any(mode not in SELECTION_MODES for mode in selection_modes):
        raise ValueError("Choose a supported passage selection mode.")
    policies: Sequence[str | None] = selection_modes or (None,)
    if retrieval_only and LLM_ONLY in methods:
        raise ValueError("For --retrieval-only, select bm25, faiss, or hybrid with --methods.")

    search_methods = [method for method in methods if method != LLM_ONLY]
    retriever = WikiRetriever(index_dir, search_methods) if search_methods else None
    uses_vectors = "faiss" in search_methods or "hybrid" in search_methods
    answer_client = None if retrieval_only else SolarClient()
    embed_query = None
    if uses_vectors:
        embedding_client = answer_client if answer_client is not None else SolarClient()
        embed_query = embedding_client.embed_query

    trials: dict[TrialKey, list[Trial]] = {}
    if LLM_ONLY in methods:
        trials[LLM_ONLY, "none"] = []
    for method in search_methods:
        for mode in modes:
            for policy in policies:
                key = (method, mode, policy) if policy is not None else (method, mode)
                trials[key] = []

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
            phrases = extract_phrases(question.text) if selection_modes else ()
            for mode in modes:
                query = build_query(question, mode)
                candidates_by_method = retriever.search(
                    query, search_methods, k=CANDIDATE_K if selection_modes else TOP_K, embed_query=embed_query,
                )
                for method, candidates in candidates_by_method.items():
                    selections = compare_selections(candidates, phrases, selection_modes) if selection_modes else {}
                    for policy in policies:
                        selection = selections[policy] if policy is not None else None
                        passages = selection.passages if selection is not None else candidates
                        answer = (
                            generate_answer(answer_client, question, passages)
                            if answer_client is not None else None
                        )
                        key = (method, mode, policy) if policy is not None else (method, mode)
                        trials[key].append(
                            Trial(
                                question_id, method, mode, query, passages, answer, sample.answer,
                                selection_mode=policy, selection=selection, phrases=phrases,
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
    trials: dict[TrialKey, list[Trial]],
    *,
    retrieval_only: bool,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    logs = []
    scores = []
    has_selection_modes = any(len(key) == 3 for key in trials)
    score_fields = SCORE_FIELDS
    error_fields = ERROR_FIELDS
    if has_selection_modes:
        score_fields = (*SCORE_FIELDS[:2], "selection_mode", *SCORE_FIELDS[2:])
        error_fields = (*ERROR_FIELDS[:3], "selection_mode", *ERROR_FIELDS[3:])
    with TemporaryDirectory(dir=directory) as staging:
        staging_dir = Path(staging)
        for key, group in trials.items():
            method, mode, *selection_modes = key
            run_logs = [trial.log() for trial in group]
            logs.extend(run_logs)
            if retrieval_only:
                continue
            count = len(run_logs)
            correct = sum(log["is_correct"] is True for log in run_logs)
            score = {
                "method": method,
                "query_mode": mode,
                "questions": count,
                "correct": correct,
                "accuracy_pct": round(100 * correct / count, 2),
                "invalid_responses": sum(log["prediction"] is None for log in run_logs),
            }
            if selection_modes:
                score["selection_mode"] = selection_modes[0]
            scores.append((key, score))
            write_responses(staging_dir / f"responses_{'_'.join(key)}.csv", group)

        with (staging_dir / "retrieval_logs.jsonl").open("w", encoding="utf-8") as output:
            for log in logs:
                output.write(json.dumps(log, ensure_ascii=False, allow_nan=False) + "\n")
        if not retrieval_only:
            write_csv(staging_dir / "experiment_results.csv", score_fields, (score for _, score in scores))
            write_csv(staging_dir / "error_analysis.csv", error_fields, find_errors(logs))

        for file in staging_dir.iterdir():
            file.replace(directory / file.name)

    for key, score in scores:
        print(
            f"{'/'.join(key)} "
            f"{score['correct']}/{score['questions']} ({score['accuracy_pct']:.2f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=MMLU_INPUT)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=[LLM_ONLY])
    parser.add_argument("--query-modes", choices=QUERY_MODES, nargs="+")
    parser.add_argument("--selection-modes", choices=SELECTION_MODES, nargs="+", default=())
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    default_directory = RESULTS_DIR / "retrieval" if args.retrieval_only else RESULTS_DIR
    output_dir = args.output_dir or default_directory
    query_modes = args.query_modes or (("question",) if args.selection_modes else QUERY_MODES)

    try:
        samples = read_samples(args.input, require_answers=not args.retrieval_only)
        trials = run_trials(
            samples, args.methods, query_modes, args.index_dir,
            retrieval_only=args.retrieval_only, selection_modes=args.selection_modes,
        )
        write_results(output_dir, trials, retrieval_only=args.retrieval_only)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
