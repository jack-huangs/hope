"""Read MedRAG snippets or locally supplied textbook sections without rewriting them."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..state import ConfigurationError, digest

DATASET_URL = "https://huggingface.co/datasets/MedRAG/textbooks"
EXCLUDED_SECTIONS = re.compile(
    r"^(?:references|bibliography|table of contents|contents|review questions|"
    r"self.assessment(?: questions)?|questions and answers|answers(?: and explanations)?)$", re.I)


def records(stream, origin: str, version: str):
    """JSONL fields: id, title, content/text; optional book/chapter/section/edition/url."""
    for line_number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise ConfigurationError(f"Invalid textbook JSON at {origin}:{line_number}") from exc
        text = item.get("content", item.get("text"))
        title = item.get("title", item.get("book", ""))
        if not isinstance(text, str) or not text.strip() or not isinstance(title, str) or not title.strip():
            raise ConfigurationError(f"Textbook section needs title and content: {origin}:{line_number}")
        section = str(item.get("section", ""))
        if EXCLUDED_SECTIONS.fullmatch(section.strip()):
            continue
        raw_id = str(item.get("id", f"{Path(origin).stem}:{line_number}"))
        book = str(item.get("book", title.split(" -- ", 1)[0]))
        chapter = str(item.get("chapter", ""))
        edition = str(item.get("edition", ""))
        document = digest([book, edition, chapter])[:24]
        parent = "textbooks:" + digest([version, origin, raw_id])[:24]
        row = {"chunk_id": parent, "document_id": "textbooks:" + document,
               "text": text, "title": title, "source": "textbooks",
               "position": section or f"snippet {raw_id}", "content_hash": digest(text.encode()),
               "retrieved_at": "", "derived_from": None}
        metadata = {"source_type": "textbooks", "corpus_version": version,
                    "book": book, "chapter": chapter, "section": section, "edition": edition,
                    "year": item.get("year"), "updated_at": item.get("updated_at"),
                    "page": item.get("page"), "page_start": item.get("page_start"), "page_end": item.get("page_end"),
                    "url": item.get("url", DATASET_URL), "license": item.get("license", ""),
                    "raw_id": raw_id, "origin": origin, "line": line_number,
                    "canonical_document_id": row["document_id"], "aliases": [],
                    "normalization": "original-json-string-v1"}
        yield row, metadata
