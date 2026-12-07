"""Exercise the shape and source offsets of the paragraph chunk index."""

import json
import unittest

from mmlu.data_loader import PROJECT_DIR
from mmlu.retriever import INDEX_DIR
from wiki_index.build_indexes import load_chunks, split_paragraphs


class ParagraphChunkingTest(unittest.TestCase):
    def test_packs_whole_paragraphs_and_retains_a_complete_overlap_sentence(self):
        first = "The introduction gives context. Shared ending."
        second = "The next paragraph contains the applicable exception."
        separator = "\r\n \r\n"
        text = "\t" + first + separator + second + "\n"
        spans = list(split_paragraphs(text, size=75, overlap=20))
        self.assertEqual(
            [text[start:end] for start, end in spans],
            [first, "Shared ending." + separator + second],
        )
        self.assertEqual(spans[0][0], 1)
        self.assertEqual(spans[-1][1], len(text) - 1)
        self.assertEqual(
            [text[start:end] for start, end in split_paragraphs(text)],
            [first + separator + second],
        )

    def test_long_paragraph_prefers_sentences_then_words(self):
        text = "The rule applies. Exceptions require several conditions."
        spans = list(split_paragraphs(text, size=26, overlap=0))
        self.assertEqual([text[start:end] for start, end in spans], [
            "The rule applies.", "Exceptions require several", "conditions.",
        ])

    def test_long_word_and_invalid_limits(self):
        text = "가" * 103
        spans = list(split_paragraphs(text, size=40, overlap=10))
        self.assertEqual(spans, [(0, 40), (40, 80), (80, 103)])
        for size, overlap in ((0, 0), (10, 10), (10, -1)):
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                list(split_paragraphs(text, size=size, overlap=overlap))

    def test_build_uses_same_source_and_preserves_legacy_records(self):
        source = PROJECT_DIR / "data" / "wiki" / "seed" / "wiki_documents.jsonl"
        with (INDEX_DIR / "chunks.jsonl").open(encoding="utf-8") as existing:
            self.assertEqual(load_chunks(source), [json.loads(line) for line in existing])
        with source.open(encoding="utf-8") as stream:
            originals = {doc["page_id"]: doc["text"] for doc in map(json.loads, stream)}

        chunks = load_chunks(source, chunk_mode="paragraph")
        previous_ends = dict.fromkeys(originals, 0)
        source_ids = set()
        for chunk in chunks:
            page_id = chunk["page_id"]
            source_ids.add(page_id)
            text = originals[page_id]
            start, end = chunk["start_char"], chunk["end_char"]
            previous_end = previous_ends[page_id]
            self.assertGreater(end, previous_end)
            self.assertTrue(0 < end - start <= 800)
            self.assertLessEqual(previous_end - start, 100)
            self.assertEqual(chunk["text"], text[start:end])
            self.assertEqual(text[previous_end:start].strip(), "")
            previous_ends[page_id] = end
        self.assertEqual(source_ids, set(originals))
        self.assertTrue(all(not text[previous_ends[page_id]:].strip() for page_id, text in originals.items()))
