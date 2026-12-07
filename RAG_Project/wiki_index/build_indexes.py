"""Build MMLU Wikipedia BM25 and FAISS indexes from the collected JSONL."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PASSAGE_MODEL = "solar-embedding-2-passage"
QUERY_MODEL = "solar-embedding-2-query"
EMBEDDINGS_URL = "https://api.upstage.ai/v1/embeddings"
BATCH_SIZE = 32
CHUNK_DEFAULTS = {"legacy": (1500, 150), "paragraph": (800, 100)}

_PARAGRAPH = re.compile(r"\S.*?(?=\r?\n[^\S\r\n]*\r?\n|\Z)", re.DOTALL)
_SENTENCE_END = re.compile(r"""[.!?]["'”’)\]]*(?=\s|$)""")
_NONSPACE = re.compile(r"\S")
_SPACE = re.compile(r"\s+")


def tokenize(text):
    return re.findall(r"[^\W_]+", text.casefold())


def _validate_chunk_limits(size: int, overlap: int) -> None:
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Chunk size must be positive and overlap must be between 0 and size - 1.")


def split_text(text, size=1500, overlap=150):
    _validate_chunk_limits(size, overlap)
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            minimum = start + size * 3 // 4
            for separator in ("\n\n", "\n", ". ", " "):
                boundary = text.rfind(separator, minimum, end)
                if boundary >= 0:
                    end = boundary + len(separator)
                    break
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


def _paragraph_units(text: str, size: int) -> Iterator[tuple[int, int]]:
    """Yield complete paragraphs, splitting oversized ones at sentence or word boundaries."""
    for paragraph in _PARAGRAPH.finditer(text):
        start = paragraph.start()
        end = start + len(paragraph[0].rstrip())
        while end - start > size:
            limit = start + size
            # Inspect the next character so punctuation at the limit can end a sentence.
            sentence_end = max(
                (match.end() for match in _SENTENCE_END.finditer(text, start, limit + 1)
                 if match.end() <= limit),
                default=None,
            )
            cut = sentence_end if sentence_end is not None else max(
                (match.start() for match in _SPACE.finditer(text, start, limit + 1)),
                default=limit,
            )
            yield start, start + len(text[start:cut].rstrip())
            next_word = _NONSPACE.search(text, cut, end)
            start = next_word.start() if next_word is not None else end
        if start < end:
            yield start, end


def _overlap_start(
    text: str, previous: tuple[int, int], following: tuple[int, int], size: int, overlap: int
) -> int:
    previous_start, previous_end = previous
    next_start, next_end = following
    earliest = max(previous_start + 1, previous_end - overlap, next_end - size)
    if earliest >= previous_end:
        return next_start

    # Prefer a complete trailing sentence when one fits before the next unit.
    for boundary in _SENTENCE_END.finditer(text, previous_start, previous_end):
        word = _NONSPACE.search(text, boundary.end(), previous_end)
        if word is not None and word.start() >= earliest:
            return word.start()

    if not text[earliest - 1].isspace() and not text[earliest].isspace():
        space = _SPACE.search(text, earliest, previous_end)
        if space is None:
            return next_start
        earliest = space.end()
    word = _NONSPACE.search(text, earliest, previous_end)
    return word.start() if word is not None else next_start


def split_paragraphs(text: str, size: int = 800, overlap: int = 100) -> Iterator[tuple[int, int]]:
    """Yield half-open character offsets for paragraph-aware chunks."""
    _validate_chunk_limits(size, overlap)
    units = _paragraph_units(text, size)
    first = next(units, None)
    if first is None:
        return
    start, end = first
    for unit in units:
        if unit[1] - start > size:
            yield start, end
            start = _overlap_start(text, (start, end), unit, size, overlap)
        end = unit[1]
    yield start, end


def load_chunks(
    source: Path, *, chunk_mode: str = "legacy", chunk_size: int | None = None,
    chunk_overlap: int | None = None,
):
    if chunk_mode not in CHUNK_DEFAULTS:
        raise ValueError(f"Unknown chunk mode: {chunk_mode}")
    default_size, default_overlap = CHUNK_DEFAULTS[chunk_mode]
    size = default_size if chunk_size is None else chunk_size
    overlap = default_overlap if chunk_overlap is None else chunk_overlap
    suffix = ""
    if chunk_mode != "legacy" or (size, overlap) != CHUNK_DEFAULTS["legacy"]:
        suffix = f"-{chunk_mode}-{size}-{overlap}"

    chunks = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        text = doc["text"]
        if chunk_mode == "paragraph":
            parts = (
                (text[start:end], {"start_char": start, "end_char": end})
                for start, end in split_paragraphs(text, size, overlap)
            )
        else:
            parts = ((chunk, {}) for chunk in split_text(text, size, overlap))
        for number, (chunk_text, offsets) in enumerate(parts):
            chunk_id = f'wiki-{doc["page_id"]}{suffix}-{number:04d}'
            if chunk_id in chunks:
                raise ValueError(f"Duplicate chunk ID {chunk_id}")
            chunks[chunk_id] = {
                "chunk_id": chunk_id, "page_id": doc["page_id"], "text": chunk_text,
                "title": doc["title"], "url": doc["url"], "domain": doc["domain"],
                "retrieved_at": doc["retrieved_at"],
                **offsets,
            }
    if not chunks:
        raise ValueError("No chunks found")
    return list(chunks.values())


def search_text(chunk):
    return f'{chunk["title"]}\n{chunk["text"]}'


def build_bm25(chunks):
    postings, lengths = defaultdict(list), []
    for row, chunk in enumerate(chunks):
        counts = Counter(tokenize(search_text(chunk)))
        lengths.append(sum(counts.values()))
        for term, count in counts.items():
            postings[term].append([row, count])
    return {
        "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
        "lengths": lengths, "avg_length": sum(lengths) / len(lengths),
        "postings": dict(postings), "k1": 1.2, "b": 0.75,
    }


def search_bm25(query, index, k=10):
    """Return (chunk_id, score) pairs in descending score order."""
    if k < 1:
        raise ValueError("k must be positive")
    scores = defaultdict(float)
    n = len(index["chunk_ids"])
    k1, b = index["k1"], index["b"]
    for term in sorted(set(tokenize(query))):
        posting = index["postings"].get(term, [])
        idf = math.log1p((n - len(posting) + 0.5) / (len(posting) + 0.5))
        for row, tf in posting:
            norm = 1 - b + b * index["lengths"][row] / index["avg_length"]
            scores[row] += idf * tf * (k1 + 1) / (tf + k1 * norm)
    rows = sorted(scores, key=lambda row: (-scores[row], row))[:k]
    return [(index["chunk_ids"][row], scores[row]) for row in rows]


def embed(texts, model, key):
    request = Request(
        EMBEDDINGS_URL,
        data=json.dumps({"model": model, "input": texts}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(4):
        try:
            with urlopen(request, timeout=90) as response:
                data = sorted(json.load(response)["data"], key=lambda row: row["index"])
            break
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"Upstage embedding request failed (HTTP {error.code})") from None
            retry_after = error.headers.get("Retry-After", "")
            time.sleep(int(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1))
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))
    if [row["index"] for row in data] != list(range(len(texts))):
        raise ValueError("Unexpected embedding response indices")
    return [row["embedding"] for row in data]


def build_faiss(chunks, output, cache, key):
    import faiss
    import numpy as np

    index = faiss.IndexFlatIP(1024)
    for start in range(0, len(chunks), BATCH_SIZE):
        texts = [search_text(chunk) for chunk in chunks[start:start + BATCH_SIZE]]
        cache_id = hashlib.sha256(json.dumps([PASSAGE_MODEL, texts]).encode()).hexdigest()
        cached = cache / f"{cache_id}.npy"
        if cached.exists():
            vectors = np.load(cached, allow_pickle=False)
        else:
            vectors = np.asarray(embed(texts, PASSAGE_MODEL, key), dtype="float32")
        if (vectors.shape != (len(texts), index.d) or not np.isfinite(vectors).all()
                or (np.linalg.norm(vectors, axis=1) == 0).any()):
            raise ValueError("Invalid embedding shape or values")
        if not cached.exists():
            temp = cache / f"{cache_id}.tmp.npy"
            np.save(temp, vectors)
            temp.replace(cached)
        faiss.normalize_L2(vectors)
        index.add(vectors)
        print(f"FAISS {index.ntotal}/{len(chunks)}", flush=True)
    faiss.write_index(index, str(output / "wiki.faiss"))
    saved = faiss.read_index(str(output / "wiki.faiss"))
    if saved.ntotal != len(chunks):
        raise ValueError("FAISS count does not match chunk count")
    scores, rows = saved.search(vectors[:1], 1)
    if rows[0, 0] < 0 or scores[0, 0] < 0.999:
        raise ValueError("FAISS self-search failed")
    search_json = {
        "row_to_chunk_id": [chunk["chunk_id"] for chunk in chunks],
        "passage_model": PASSAGE_MODEL, "query_model": QUERY_MODEL,
        "metric": "cosine", "normalize_queries": True, "dimension": index.d,
    }
    write_json(output / "faiss_metadata.json", search_json)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bm25-only", action="store_true")
    parser.add_argument(
        "--chunk-mode", choices=CHUNK_DEFAULTS, default="legacy",
        help="legacy uses 1500/150 characters and paragraph uses 800/100",
    )
    parser.add_argument("--chunk-size", type=int, help="Override the maximum chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, help="Override the maximum overlap in characters")
    args = parser.parse_args()
    key = os.getenv("UPSTAGE_API_KEY")
    if not args.bm25_only and not key:
        parser.error("Set UPSTAGE_API_KEY for FAISS or use --bm25-only")
    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Use a new or empty output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        chunks = load_chunks(
            args.input, chunk_mode=args.chunk_mode, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
        )
    except ValueError as error:
        parser.error(str(error))
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "index"
        staging.mkdir()
        with (staging / "chunks.jsonl").open("w", encoding="utf-8") as stream:
            for chunk in chunks:
                stream.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        bm25 = build_bm25(chunks)
        write_json(staging / "bm25_index.json", bm25)
        if not args.bm25_only:
            cache = output.parent / ".wiki_embedding_cache"
            cache.mkdir(exist_ok=True)
            build_faiss(chunks, staging, cache, key)
        staging.replace(output)
    print(f"{len(chunks)} chunks from {len({c['page_id'] for c in chunks})} pages → {output}")


if __name__ == "__main__":
    main()
