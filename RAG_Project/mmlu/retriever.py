"""Search the team's shared chunk corpus with BM25, FAISS, or RRF."""

import json
import math
import runpy
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

from mmlu.data_loader import PROJECT_DIR
from mmlu.query_builder import QueryPlan, content_tokens
from wiki_index.build_indexes import search_text, tokenize


INDEX_DIR = PROJECT_DIR / "wiki_index" / "full_build"
RETRIEVAL_METHODS = ("bm25", "faiss", "hybrid")
TOP_K = 3
FUSION_CANDIDATES = 10
RRF_CONSTANT = 60
BM25_KEYTERM_WEIGHT = 2.0
FAISS_QUESTION_WEIGHT = 0.7
FAISS_KEYPHRASE_WEIGHT = 0.3
Candidate = tuple[str, float]
EmbedQuery = Callable[[str], list[float]]


class BM25Search(Protocol):
    def __call__(
        self, query: str, index: dict[str, object], *, k: int,
        term_weights: Mapping[str, float] | None = None,
    ) -> Iterable[Candidate]: ...


@dataclass(frozen=True)
class Passage:
    rank: int
    chunk_id: str
    text: str
    title: str
    url: str
    score: float


@dataclass(frozen=True)
class CandidateRanking:
    method: str
    query: str
    candidates: Sequence[Candidate]


@dataclass(frozen=True)
class SearchResult:
    passages: list[Passage]
    rankings: tuple[CandidateRanking, ...]


def _read_json(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8-sig") as source:
        data = json.load(source)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: Expected a JSON object.")
    return data


def _read_chunks(path: Path) -> dict[str, dict]:
    chunks = {}
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            chunk = json.loads(line)
            if not isinstance(chunk, dict) or any(
                not isinstance(chunk.get(key), str) or not chunk[key].strip()
                for key in ("chunk_id", "text", "title", "url")
            ):
                raise ValueError(f"{path}:{number}: Expected chunk_id, text, title, and url.")
            chunk_id = chunk["chunk_id"]
            if chunk_id in chunks:
                raise ValueError(f"{path}:{number}: Duplicate chunk_id {chunk_id}.")
            chunks[chunk_id] = chunk
    if not chunks:
        raise ValueError(f"{path}: No search passages found.")
    return chunks


def _needs_bm25(methods: Sequence[str]) -> bool:
    return "bm25" in methods or "hybrid" in methods


def _needs_faiss(methods: Sequence[str]) -> bool:
    return "faiss" in methods or "hybrid" in methods


def _rrf(rankings: Sequence[Sequence[Candidate]]) -> list[Candidate]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        seen = set()
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            if chunk_id not in seen:
                scores[chunk_id] += 1 / (RRF_CONSTANT + rank)
                seen.add(chunk_id)
    return sorted(scores.items(), key=lambda candidate: (-candidate[1], candidate[0]))


class WikiRetriever:
    def __init__(self, index_dir: Path, methods: Sequence[str]) -> None:
        if not methods or any(method not in RETRIEVAL_METHODS for method in methods):
            raise ValueError("Choose at least one of bm25, faiss, and hybrid.")
        self._methods = frozenset(methods)

        chunks_path = index_dir / "chunks.jsonl"
        bm25_path = index_dir / "bm25_index.json"
        builder_path = index_dir.parent / "build_indexes.py"
        faiss_path = index_dir / "wiki.faiss"
        metadata_path = index_dir / "faiss_metadata.json"
        paths = [chunks_path]
        if _needs_bm25(methods):
            paths.extend((bm25_path, builder_path))
        if _needs_faiss(methods):
            paths.extend((faiss_path, metadata_path))
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing team index files:\n  " + "\n  ".join(missing)
                + "\nSelect llm-only for generation while waiting for the indexes."
            )

        self._chunks = _read_chunks(chunks_path)
        if _needs_bm25(methods):
            self._bm25_index = _read_json(bm25_path)
            self._validated_chunk_ids(self._bm25_index.get("chunk_ids"), bm25_path)
            search_bm25 = runpy.run_path(str(builder_path)).get("search_bm25")
            if not callable(search_bm25):
                raise ValueError(f"{builder_path}: Missing search_bm25(query, index, k=...).")
            self._search_bm25 = cast(BM25Search, search_bm25)

        if _needs_faiss(methods):
            import faiss

            metadata = _read_json(metadata_path)
            row_ids = metadata.get("row_to_chunk_id")
            if isinstance(row_ids, dict):
                row_ids = [row_ids.get(str(row)) for row in range(len(row_ids))]
            self._row_ids = self._validated_chunk_ids(row_ids, metadata_path)
            self._faiss_index = faiss.read_index(str(faiss_path))
            if self._faiss_index.ntotal != len(self._row_ids):
                raise ValueError("FAISS vector count does not match row_to_chunk_id.")
            if self._faiss_index.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise ValueError("The team's FAISS index must use inner-product similarity.")

    def _validated_chunk_ids(self, ids: object, path: Path) -> list[str]:
        if (
            not isinstance(ids, list)
            or any(not isinstance(chunk_id, str) for chunk_id in ids)
            or len(ids) != len(self._chunks)
            or set(ids) != set(self._chunks)
        ):
            raise ValueError(f"{path}: Expected one indexed entry for each chunk_id in chunks.jsonl.")
        return cast(list[str], ids)

    def term_idf(self) -> dict[str, float]:
        """Use the same corpus and tokenization as the BM25 index."""
        frequencies: Counter[str] = Counter()
        for chunk in self._chunks.values():
            frequencies.update(set(tokenize(search_text(chunk))))
        total = len(self._chunks)
        return {
            term: math.log1p((total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in frequencies.items()
        }

    def _keyword_candidates(
        self, query: str, count: int, weights: Mapping[str, float]
    ) -> list[Candidate]:
        if weights:
            matches = self._search_bm25(query, self._bm25_index, k=count, term_weights=weights)
        else:
            matches = self._search_bm25(query, self._bm25_index, k=count)
        return [(chunk_id, float(score)) for chunk_id, score in matches]

    def _vector_candidates(
        self, query: str, embed_query: EmbedQuery, count: int, *, focus: str | None = None
    ) -> list[Candidate]:
        import numpy as np

        def normalized_embedding(text: str) -> np.ndarray:
            vector = np.asarray(embed_query(text), dtype=np.float32)
            if vector.shape != (self._faiss_index.d,):
                raise ValueError(f"Expected a query embedding with {self._faiss_index.d} dimensions.")
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("Expected a nonzero, finite query embedding.")
            return vector / norm

        vector = normalized_embedding(query)
        if focus is not None:
            vector = FAISS_QUESTION_WEIGHT * vector + FAISS_KEYPHRASE_WEIGHT * normalized_embedding(focus)
            vector /= np.linalg.norm(vector)
        query_vector = np.ascontiguousarray(vector.reshape(1, -1))
        scores, rows = self._faiss_index.search(query_vector, count)
        return [
            (self._row_ids[row], float(score))
            for row, score in zip(rows[0], scores[0])
            if row >= 0
        ]

    def search(
        self,
        query: str,
        methods: Sequence[str],
        *,
        k: int = TOP_K,
        embed_query: EmbedQuery | None = None,
    ) -> dict[str, list[Passage]]:
        results = self.search_plan(QueryPlan((query,)), methods, k=k, embed_query=embed_query)
        return {method: result.passages for method, result in results.items()}

    def search_plan(
        self,
        plan: QueryPlan,
        methods: Sequence[str],
        *,
        k: int = TOP_K,
        embed_query: EmbedQuery | None = None,
    ) -> dict[str, SearchResult]:
        if not methods or not set(methods).issubset(self._methods):
            raise ValueError("Each search method must be loaded before searching.")
        if k < 1:
            raise ValueError("k must be positive.")
        if not plan.texts:
            raise ValueError("A search plan must include at least one query.")
        uses_fusion = "hybrid" in methods or len(plan.texts) > 1
        count = max(k, FUSION_CANDIDATES) if uses_fusion else k
        focus = " ".join(plan.keyphrases) if plan.weighted else None
        rankings: dict[str, tuple[CandidateRanking, ...]] = {}
        if _needs_bm25(methods):
            weights = {term: BM25_KEYTERM_WEIGHT for term in content_tokens(focus)} if focus else {}
            rankings["bm25"] = tuple(
                CandidateRanking("bm25", query, self._keyword_candidates(query, count, weights))
                for query in plan.texts
            )
        if _needs_faiss(methods):
            if embed_query is None:
                raise ValueError("FAISS requires an Upstage query embedding.")
            rankings["faiss"] = tuple(
                CandidateRanking("faiss", query, self._vector_candidates(query, embed_query, count, focus=focus))
                for query in plan.texts
            )

        results = {}
        for method in methods:
            source_rankings = rankings["bm25"] + rankings["faiss"] if method == "hybrid" else rankings[method]
            candidates = (
                source_rankings[0].candidates if len(source_rankings) == 1
                else _rrf([ranking.candidates for ranking in source_rankings])
            )
            passages = [
                self._passage(rank, chunk_id, score)
                for rank, (chunk_id, score) in enumerate(candidates[:k], start=1)
            ]
            results[method] = SearchResult(passages, source_rankings)
        return results

    def _passage(self, rank: int, chunk_id: str, score: float) -> Passage:
        chunk = self._chunks[chunk_id]
        return Passage(rank, chunk_id, chunk["text"], chunk["title"], chunk["url"], score)
