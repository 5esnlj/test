"""Rerank and deduplicate retrieved passages using their body text."""

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from unicodedata import normalize

from mmlu.retriever import TOP_K, Passage
from wiki_index.build_indexes import tokenize


CANDIDATE_K = 20
SELECTION_MODES = ("rank", "rerank", "dedup", "rerank-dedup")
BODY_MATCH_WEIGHT = 0.20
DUPLICATE_THRESHOLD = 0.65

_WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
_QUOTED = re.compile(r'"([^"]+)"|“([^”]+)”')
_CONNECTORS = frozenset(("and", "for", "in", "of", "on", "or", "to", "with"))
_STOP_WORDS = frozenset(
    """a about all am an any are as at be been being by can could did do does each
    following from had has have having he her here him his how i if is it its may might
    more most no not one our same she should so than that the their them then there these they
    this those through up us was were what when where whether which who whom why will
    would you your below because best describe described description differ differed during
    given include includes involving likely proper properly put question respect said say
    says select since statement statements subject true way ways while""".split()
) | _CONNECTORS


def _tokens(text: str) -> list[str]:
    return tokenize(normalize("NFKC", text))


def extract_phrases(question: str) -> tuple[str, ...]:
    """Take up to five distinct names, quoted terms, or phrases from the stem."""
    words = list(_WORD.finditer(question))
    candidates: list[tuple[int, int, int, int]] = []
    for match in _QUOTED.finditer(question):
        start, end = match.span(1 if match[1] is not None else 2)
        length = len(_tokens(question[start:end]))
        if 1 <= length <= 8:
            candidates.append((-3, -length, start, end))

    for index, first in enumerate(words):
        if first[0].casefold() in _STOP_WORDS:
            continue
        content = []
        preceding = question[:first.start()].rstrip()
        mid_sentence = bool(preceding) and not preceding.endswith((".", "?", "!"))
        for end in range(index, min(index + 5, len(words))):
            word = words[end]
            if end > index and not question[words[end - 1].end():word.start()].isspace():
                break
            term = word[0].casefold()
            if term in _STOP_WORDS:
                if term in _CONNECTORS:
                    continue
                break
            content.append(word[0])
            if all(part[0].isupper() for part in content) and (
                len(content) > 1 or word[0].isupper() or mid_sentence
            ):
                priority = 2
            elif len(content) > 1:
                priority = 1
            else:
                priority = 0
            candidates.append((-priority, -len(content), first.start(), word.end()))

    spans: list[tuple[int, int]] = []
    seen: set[tuple[str, ...]] = set()
    for _, _, start, end in sorted(candidates):
        tokens = tuple(_tokens(question[start:end]))
        if tokens in seen or any(start < right and left < end for left, right in spans):
            continue
        spans.append((start, end))
        seen.add(tokens)
        if len(spans) == 5:
            break
    return tuple(question[start:end] for start, end in sorted(spans))


@dataclass(frozen=True)
class CandidateMatch:
    passage: Passage
    matched_phrases: tuple[str, ...]
    rerank_score: float

    def log(self, selection_rank: int) -> dict:
        return {
            **asdict(self.passage),
            "selection_rank": selection_rank,
            "matched_phrases": self.matched_phrases,
            "rerank_score": self.rerank_score,
        }


@dataclass(frozen=True)
class Duplicate:
    chunk_id: str
    kept_chunk_id: str
    overlap: float


@dataclass(frozen=True)
class Selection:
    passages: tuple[Passage, ...]
    candidates: Sequence[CandidateMatch]
    skipped_duplicates: tuple[Duplicate, ...]


@dataclass(frozen=True)
class _Body:
    tokens: list[str]
    shingles: set[tuple[str, ...]]

    @classmethod
    def from_text(cls, text: str) -> "_Body":
        tokens = _tokens(text)
        shingles = {tuple(tokens[start:start + 5]) for start in range(len(tokens) - 4)}
        return cls(tokens, shingles)

    def overlap(self, other: "_Body") -> float:
        smaller = min(len(self.shingles), len(other.shingles))
        if smaller == 0:
            return float(bool(self.tokens) and self.tokens == other.tokens)
        return len(self.shingles & other.shingles) / smaller


def _find_duplicate(passage: Passage, selected: Sequence[Passage], bodies: dict[str, _Body]) -> Duplicate | None:
    for kept in selected:
        # Every chunk of a Wikipedia article has the same source URL.
        if passage.url == kept.url:
            overlap = bodies[passage.chunk_id].overlap(bodies[kept.chunk_id])
            if overlap >= DUPLICATE_THRESHOLD:
                return Duplicate(passage.chunk_id, kept.chunk_id, overlap)
    return None


def compare_selections(
    passages: Sequence[Passage], phrases: Sequence[str], modes: Sequence[str]
) -> dict[str, Selection]:
    bodies = {passage.chunk_id: _Body.from_text(passage.text) for passage in passages}
    normalized_phrases = [(phrase, " " + " ".join(_tokens(phrase)) + " ") for phrase in phrases]
    candidates = []
    for index, passage in enumerate(passages):
        body = " " + " ".join(bodies[passage.chunk_id].tokens) + " "
        matched = tuple(phrase for phrase, pattern in normalized_phrases if pattern in body)
        match_score = len(matched) / len(phrases) if phrases else 0.0
        rank_score = 1.0 - index / max(1, len(passages) - 1)
        score = (1.0 - BODY_MATCH_WEIGHT) * rank_score + BODY_MATCH_WEIGHT * match_score
        candidates.append(CandidateMatch(passage, matched, score))

    reranked = sorted(candidates, key=lambda candidate: (-candidate.rerank_score, candidate.passage.rank))
    results = {}
    for mode in modes:
        ordered = reranked if mode in ("rerank", "rerank-dedup") else candidates
        dedup = mode in ("dedup", "rerank-dedup")
        selected: list[Passage] = []
        skipped: list[Duplicate] = []
        for candidate in ordered:
            passage = candidate.passage
            duplicate = _find_duplicate(passage, selected, bodies) if dedup else None
            if duplicate is not None:
                skipped.append(duplicate)
                continue
            selected.append(replace(passage, rank=len(selected) + 1))
            if len(selected) == TOP_K:
                break
        results[mode] = Selection(tuple(selected), ordered, tuple(skipped))
    return results
