"""Build MMLU Wikipedia BM25 and FAISS indexes from the collected JSONL."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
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


def tokenize(text):
    return re.findall(r"[^\W_]+", text.casefold())


def split_text(text, size=1500, overlap=150):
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
        start = end - overlap


def load_chunks(source):
    chunks = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        for number, text in enumerate(split_text(doc["text"])):
            chunk_id = f'wiki-{doc["page_id"]}-{number:04d}'
            if chunk_id in chunks:
                raise ValueError(f"Duplicate chunk ID {chunk_id}")
            chunks[chunk_id] = {
                "chunk_id": chunk_id, "page_id": doc["page_id"], "text": text,
                "title": doc["title"], "url": doc["url"], "domain": doc["domain"],
                "retrieved_at": doc["retrieved_at"],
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


def search_bm25(query, index, k=10, *, term_weights: Mapping[str, float] | None = None):
    """Return (chunk_id, score) pairs in descending score order."""
    if k < 1:
        raise ValueError("k must be positive")
    scores = defaultdict(float)
    n = len(index["chunk_ids"])
    k1, b = index["k1"], index["b"]
    weights = term_weights or {}
    for term in sorted(set(tokenize(query))):
        posting = index["postings"].get(term, [])
        idf = math.log1p((n - len(posting) + 0.5) / (len(posting) + 0.5))
        weight = weights.get(term, 1.0)
        for row, tf in posting:
            norm = 1 - b + b * index["lengths"][row] / index["avg_length"]
            scores[row] += weight * (idf * tf * (k1 + 1) / (tf + k1 * norm))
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
    args = parser.parse_args()
    key = os.getenv("UPSTAGE_API_KEY")
    if not args.bm25_only and not key:
        parser.error("Set UPSTAGE_API_KEY for FAISS or use --bm25-only")
    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Use a new or empty output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(args.input)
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
