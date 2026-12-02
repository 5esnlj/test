"""Expand the Wikipedia corpus by collecting the least covered topics first."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parent
ENDPOINT = "https://en.wikipedia.org/w/api.php"


class CollectionPaused(Exception):
    pass


def read_documents(folder):
    path = folder / "wiki_documents.jsonl"
    if not path.exists():
        return {}
    return {doc["page_id"]: doc for doc in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def write_atomic(path, text):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)


def collect_page(title, user_agent):
    params = {
        "action": "query", "prop": "extracts|info|pageprops",
        "explaintext": 1, "inprop": "url", "ppprop": "disambiguation",
        "titles": title, "redirects": 1, "format": "json", "formatversion": 2,
        "maxlag": 5,
    }
    url = f"{ENDPOINT}?{urlencode(params)}"
    try:
        request = Request(url, headers={"User-Agent": user_agent})
        with urlopen(request, timeout=30) as response:
            raw = response.read()
    except HTTPError as error:
        if error.code in {429, 503}:
            delay = error.headers.get("Retry-After", "")
            hint = f" (Retry-After: {delay})" if delay else ""
            raise CollectionPaused(f"HTTP {error.code}{hint}") from None
        raise CollectionPaused(f"HTTP {error.code}") from None
    except (URLError, TimeoutError) as error:
        raise CollectionPaused(str(error)) from error
    try:
        response = json.loads(raw)
        if "error" in response:
            raise CollectionPaused(response["error"].get("info", "MediaWiki error"))
        page = response["query"]["pages"][0]
    except (ValueError, KeyError, IndexError) as error:
        raise CollectionPaused("Invalid MediaWiki response") from error
    if not page.get("extract", "").strip() or "disambiguation" in page.get("pageprops", {}):
        return None
    return page, url, raw


def coverage(documents):
    return Counter((doc["domain"], doc["subtopic"]) for doc in documents.values())


def next_candidate(topics, documents, unavailable, quota):
    counts = coverage(documents)
    used = {doc["title"].casefold() for doc in documents.values()} | unavailable
    domains = sorted(topics, key=lambda domain: sum(counts[domain, s] for s in topics[domain]))
    for domain in domains:
        for subtopic in sorted(topics[domain], key=lambda topic: counts[domain, topic]):
            if counts[domain, subtopic] >= quota:
                continue
            for title in topics[domain][subtopic]:
                if title.casefold() not in used:
                    return domain, subtopic, title
    return None


def save(output, documents, unavailable, topics, quota):
    ordered = sorted(documents.values(), key=lambda doc: (doc["domain"], doc["subtopic"], doc["title"]))
    counts = coverage(documents)
    write_atomic(output / "wiki_documents.jsonl", "".join(
        json.dumps(doc, ensure_ascii=False) + "\n" for doc in ordered
    ))
    manifest = {
        "endpoint": ENDPOINT, "target_per_subtopic": quota,
        "coverage": {d: {s: counts[d, s] for s in topics[d]} for d in topics},
        "sources": [{k: v for k, v in doc.items() if k != "text"} for doc in ordered],
        "unavailable": sorted(unavailable),
    }
    write_atomic(output / "sources.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def initialize(seed, output, topics):
    documents = read_documents(output)
    labels = {(d, title.casefold()): s for d, groups in topics.items()
              for s, titles in groups.items() for title in titles}
    for page_id, doc in read_documents(seed).items():
        if page_id in documents:
            continue
        source = seed / doc["raw_file"]
        raw = source.read_bytes()
        page = json.loads(raw)["query"]["pages"][0]
        if page["pageid"] != page_id or page["extract"] != doc["text"]:
            raise ValueError(f"Seed response does not match page {page_id}")
        target = output / "raw" / f"{page_id}.json"
        if not target.exists():
            write_atomic(target, raw.decode("utf-8"))
        subtopic = labels[doc["domain"], doc["title"].casefold()]
        documents[page_id] = {**doc, "subtopic": subtopic, "raw_file": f"raw/{page_id}.json"}
    return documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/wiki/balanced")
    parser.add_argument("--target-per-subtopic", type=int, default=4)
    parser.add_argument("--max-new", type=int, default=10, help="New pages per run, 0 prepares the seed offline")
    parser.add_argument("--user-agent", help="Wikimedia User-Agent with a contact email or project URL")
    args = parser.parse_args()
    if args.target_per_subtopic < 1 or args.max_new < 0:
        parser.error("Invalid target or request budget")
    if args.max_new and not args.user_agent:
        parser.error("--user-agent is required for live collection")

    topics = json.loads((PROJECT / "data/wiki/topics.json").read_text(encoding="utf-8"))
    output, quota = args.output_dir, args.target_per_subtopic
    (output / "raw").mkdir(parents=True, exist_ok=True)
    manifest = output / "sources.json"
    unavailable = set(json.loads(manifest.read_text(encoding="utf-8"))["unavailable"]) if manifest.exists() else set()
    documents = initialize(PROJECT / "data/wiki/seed", output, topics)
    save(output, documents, unavailable, topics, quota)
    added = 0
    while added < args.max_new:
        candidate = next_candidate(topics, documents, unavailable, quota)
        if candidate is None:
            break
        domain, subtopic, title = candidate
        try:
            result = collect_page(title, args.user_agent)
        except CollectionPaused as error:
            print(f"Collection paused: {error}. Saved progress in {output}.")
            break
        if result is None or result[0]["pageid"] in documents:
            unavailable.add(title.casefold())
        else:
            page, url, raw = result
            page_id = page["pageid"]
            raw_file = f"raw/{page_id}.json"
            write_atomic(output / raw_file, raw.decode("utf-8"))
            documents[page_id] = {
                "page_id": page_id, "revision_id": page.get("lastrevid"), "title": page["title"],
                "domain": domain, "subtopic": subtopic, "url": page["fullurl"],
                "retrieved_at": datetime.now(ZoneInfo("Asia/Seoul")).date().isoformat(),
                "api_url": url, "raw_file": raw_file, "text": page["extract"],
            }
            added += 1
        save(output, documents, unavailable, topics, quota)
        if added < args.max_new:
            time.sleep(2)
    print(f"{len(documents)} documents (+{added}). Coverage: {manifest}")


if __name__ == "__main__":
    main()
