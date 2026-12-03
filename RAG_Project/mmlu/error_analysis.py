"""List incorrect answers alongside the other runs for the same question."""

from collections import defaultdict


ERROR_FIELDS = (
    "question_id",
    "method",
    "query_mode",
    "prediction",
    "answer",
    "other_correct_runs",
    "retrieved_chunk_ids",
    "review_category",
    "notes",
)


def find_errors(logs: list[dict]) -> list[dict]:
    correct_runs = defaultdict(list)
    for log in logs:
        if log["is_correct"] is True:
            label = f"{log['method']}/{log['query_mode']}"
            if log.get("selection_mode"):
                label += f"/{log['selection_mode']}"
            correct_runs[log["question_id"]].append(label)

    errors = []
    for log in logs:
        if log["is_correct"] is not False:
            continue
        question_id = log["question_id"]
        error = {
            "question_id": question_id,
            "method": log["method"],
            "query_mode": log["query_mode"],
            "prediction": log["prediction"],
            "answer": log["answer"],
            "other_correct_runs": " | ".join(correct_runs[question_id]),
            "retrieved_chunk_ids": " | ".join(
                passage["chunk_id"] for passage in log["passages"]
            ),
            "review_category": log.get("answer_format_error") or (
                "invalid_answer_tag" if log["prediction"] is None else ""
            ),
            "notes": "",
        }
        if log.get("selection_mode"):
            error["selection_mode"] = log["selection_mode"]
        errors.append(error)
    return errors
