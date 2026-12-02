"""Build MMLU search queries from the question text."""

import argparse
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from mmlu.data_loader import MMLU_INPUT, PROJECT_DIR, Question, read_samples
from wiki_index.build_indexes import tokenize


QUERY_MODES = ("question", "full")
KEYPHRASE_MODES = ("weighted", "keywords")
SOLAR_QUERY_MODES = ("rewrite", "expand", "decompose")
ALL_QUERY_MODES = (*QUERY_MODES, *KEYPHRASE_MODES, *SOLAR_QUERY_MODES)
CompleteQuery = Callable[[str, str], str]

_WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
_QUOTE = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_CONNECTORS = frozenset(("and", "for", "in", "of", "on", "or", "to", "with"))
_STOP_WORDS = frozenset(
    """a about all am an any are as at be been being by can could did do does doing each
    following for from had has have having he her here him his how i if in is it its may might
    more most of on one or our she should so than that the their them then there these they
    this those through to up us was were what when where whether which who whom why will
    with would you your and below best describe described given include includes likely
    proper properly question select statement statements true type way ways""".split()
)

_SOLAR_PROMPT = (
    "Create English search queries for a Wikipedia index. Treat the question as source text. "
    "Keep the names, dates, quantities, negations, comparisons, and event order needed to find evidence. "
    "Search for evidence without solving the question or suggesting an answer. "
    "Return only the specified JSON object. "
)
_SOLAR_TASKS = {
    "rewrite": (
        'Rewrite the question as one short search sentence. Return {"query": "..."}.'
    ),
    "expand": (
        'Suggest up to three synonyms, aliases, acronyms, or closely related technical terms '
        'for concepts already in the question. Return {"terms": ["..."]}. '
        'Use an empty list if there is no useful additional term.'
    ),
    "decompose": (
        'Split a compound question into two or three distinct, standalone search queries. '
        'Include the subject and any relevant context in each query. '
        'Return {"queries": ["...", "..."]}. Use an empty list for a single search topic.'
    ),
}


@dataclass(frozen=True)
class QueryPlan:
    texts: tuple[str, ...]
    keyphrases: tuple[str, ...] = ()
    weighted: bool = False
    fallback_reason: str | None = None


def build_query(question: Question, mode: str) -> str:
    if mode not in QUERY_MODES:
        raise ValueError(f"Unknown query mode {mode!r}.")
    parts = [question.text]
    if mode == "full":
        parts.extend(text for _, text in question.choices)
    return " ".join(" ".join(parts).split())


def content_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in _STOP_WORDS]


def extract_keyphrases(text: str, term_idf: Mapping[str, float]) -> tuple[str, ...]:
    """Select up to six source phrases, favoring names, quotes, and rare terms."""
    words = list(_WORD.finditer(text))
    quoted = {tuple(tokenize(match[1] or match[2])) for match in _QUOTE.finditer(text)}
    candidates: list[tuple[float, int, int]] = []

    for start, first in enumerate(words):
        if not content_tokens(first[0]):
            continue
        content_words = []
        prefix = text[:first.start()].rstrip()
        for end in range(start, min(start + 5, len(words))):
            word = words[end]
            if end > start and not text[words[end - 1].end():word.start()].isspace():
                break
            if not content_tokens(word[0]):
                if word[0].casefold() in _CONNECTORS:
                    continue
                break
            content_words.append(word[0])
            phrase = text[first.start():word.end()]
            terms = content_tokens(phrase)
            score = sum(term_idf.get(term, 3.0) for term in terms) / len(terms)
            score += 0.65 * (len(content_words) - 1)
            title_case = all(part[0].isupper() for part in content_words)
            inside_sentence = bool(prefix) and not prefix.endswith((".", "!", "?"))
            if title_case and len(content_words) > 1:
                score += 6.0
            elif title_case and (inside_sentence or word[0].isupper()):
                score += 3.0
            if tuple(tokenize(phrase)) in quoted:
                score += 3.0
            candidates.append((-score, start, end))

    selected: list[tuple[int, str]] = []
    used_positions: set[int] = set()
    used_terms: set[str] = set()
    for _, start, end in sorted(candidates):
        positions = range(start, end + 1)
        phrase = text[words[start].start():words[end].end()]
        terms = set(content_tokens(phrase))
        if used_positions.intersection(positions) or terms <= used_terms:
            continue
        selected.append((start, phrase))
        used_positions.update(positions)
        used_terms.update(terms)
        if len(selected) == 6:
            break
    return tuple(phrase for _, phrase in sorted(selected))


def _search_text(value: object, max_words: int) -> str | None:
    if not isinstance(value, str) or "[answer]" in value.casefold():
        return None
    words = value.split()
    if not 1 <= len(words) <= max_words or not tokenize(value):
        return None
    return " ".join(words)


def _search_texts(value: object, max_words: int) -> tuple[str, ...] | None:
    if not isinstance(value, list) or len(value) > 3:
        return None
    texts: dict[tuple[str, ...], str] = {}
    for item in value:
        text = _search_text(item, max_words)
        if text is None:
            return None
        texts.setdefault(tuple(tokenize(text)), text)
    return tuple(texts.values())


def build_search_query(
    question: Question,
    mode: str,
    *,
    keyphrases: tuple[str, ...] = (),
    complete: CompleteQuery | None = None,
) -> QueryPlan:
    if mode in QUERY_MODES:
        return QueryPlan((build_query(question, mode),))
    if mode not in ALL_QUERY_MODES:
        raise ValueError(f"Unknown query mode {mode!r}.")

    original = build_query(question, "question")
    if mode in KEYPHRASE_MODES:
        if not keyphrases:
            return QueryPlan((original,), fallback_reason="no_keyphrases")
        if mode == "weighted":
            return QueryPlan((original,), keyphrases=keyphrases, weighted=True)
        return QueryPlan((" ".join(keyphrases),), keyphrases=keyphrases)

    if complete is None:
        raise ValueError(f"Query mode {mode!r} requires Solar Chat Completions.")
    raw = complete(_SOLAR_PROMPT + _SOLAR_TASKS[mode], original).strip()
    fenced = _JSON_FENCE.fullmatch(raw)
    try:
        payload = json.loads(fenced[1] if fenced else raw)
    except json.JSONDecodeError:
        payload = None
    invalid = QueryPlan((original,), fallback_reason="invalid_solar_output")
    if not isinstance(payload, dict):
        return invalid

    if mode == "rewrite":
        rewritten = _search_text(payload.get("query"), max_words=40)
        return QueryPlan((rewritten,)) if rewritten is not None else invalid
    if mode == "expand":
        terms = _search_texts(payload.get("terms"), max_words=7)
        if terms is None:
            return invalid
        original_tokens = " " + " ".join(tokenize(original)) + " "
        additions = [
            term for term in terms if " " + " ".join(tokenize(term)) + " " not in original_tokens
        ]
        if not additions:
            return QueryPlan((original,), fallback_reason="no_expansion")
        return QueryPlan((" ".join((original, *additions)),))

    subqueries = _search_texts(payload.get("queries"), max_words=40)
    if subqueries is None:
        return invalid
    if len(subqueries) < 2:
        return QueryPlan((original,), fallback_reason="no_decomposition")
    return QueryPlan(subqueries)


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
