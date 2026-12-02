"""Import Bookshelf chapter XML, including official bulk .nxml files."""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET

from .textbooks import EXCLUDED_SECTIONS
from ..state import ConfigurationError, digest

ARCHIVE_URL = "https://ftp.ncbi.nlm.nih.gov/pub/litarch/3d/12/statpearls_NBK430685.tar.gz"
SKIP_TAGS = {"ref-list", "fn-group", "permissions", "supplementary-material"}


def title_alias(title):
    return "statpearls-title:" + digest(" ".join(title.casefold().split()))


def archived(title):
    return bool(re.search(r"\(archived\)|\[archived\]", title, re.I))


def clean_text(node):
    """Keep inline medical text and tails; omit citation labels and back matter."""
    parts = [node.text or ""]
    for child in node:
        if child.tag in {"td", "th"}:
            parts.append(" | ")
        elif child.tag in {"tr", "list-item", "p"}:
            parts.append(" ")
        if child.tag not in SKIP_TAGS and not (child.tag == "xref" and child.get("ref-type") == "bibr"):
            parts.append(clean_text(child))
        parts.append(child.tail or "")
    return " ".join("".join(parts).split())


def section_blocks(body, path=()):
    """Visit each nested section once, preserving the order of paragraphs and lists."""
    heading = clean_text(body.find("title")) if body.find("title") is not None else ""
    if EXCLUDED_SECTIONS.fullmatch(heading) or heading.casefold() in {
            "continuing education activity", "disclosure", "author information"}:
        return
    path = path + ((heading,) if heading else ())
    blocks = []
    for child in body:
        if child.tag in {"sec", "section"}:
            if blocks:
                yield path, "\n\n".join(blocks)
                blocks = []
            yield from section_blocks(child, path)
        elif child.tag in {"p", "list", "table-wrap", "def-list", "boxed-text"}:
            value = clean_text(child)
            if value:
                blocks.append(value)
    if blocks:
        yield path, "\n\n".join(blocks)


def xml_records(raw: bytes, origin: str, version: str, *, include_archived=False):
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ConfigurationError(f"Invalid StatPearls XML: {origin}") from exc
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    # Official archives also contain contributor lists and other front matter.
    # Their declared structure is distinct from a malformed medical chapter.
    if (root.find("front-matter-part") is not None or root.find("toc") is not None) and not list(root.iter("book-part")):
        return
    parts = [node for node in root.iter("book-part")
             if node.find("body") is not None or node.find("book-part-body") is not None]
    if not parts:
        parts = [root]
    produced, eligible = False, False
    for part in parts:
        meta = next((node for tag in ("book-part-meta", "article-meta", "book-meta")
                     if (node := part.find(".//" + tag)) is not None), part)
        title_node = next((node for tag in ("title-group/title", "title-group/article-title",
                                            "book-title-group/book-title", "title")
                           if (node := meta.find(".//" + tag)) is not None), None)
        if title_node is None:
            raise ConfigurationError(f"StatPearls chapter has no title: {origin}")
        title = clean_text(title_node)
        if archived(title) and not include_archived:
            continue
        eligible = True
        identifiers = {node.get("book-part-id-type", node.get("pub-id-type", "")): clean_text(node)
                       for tag in ("book-part-id", "article-id") for node in meta.iter(tag)}
        nbk_match = re.search(r"NBK\d+", " ".join([part.get("id", ""), origin, *identifiers.values()]), re.I)
        nbk = nbk_match.group().upper() if nbk_match else None
        pmid = identifiers.get("pmid")
        publisher_id = identifiers.get("publisher-id") or part.get("id") or root.get("id")
        canonical_id = nbk or "statpearls:" + (publisher_id or digest([title, origin])[:24])
        body = next((node for tag in ("body", "book-part-body", "book-body")
                     if (node := part.find(".//" + tag)) is not None), None)
        if body is None:
            raise ConfigurationError(f"StatPearls chapter has no body: {origin}")
        permissions = meta.find(".//permissions")
        if permissions is None:
            permissions = root.find(".//book-meta/permissions")
        updated = [{"type": n.get("date-type", ""),
                    "value": "-".join(str(n.findtext(tag, "")).zfill(4 if tag == "year" else 2)
                                      for tag in ("year", "month", "day") if n.findtext(tag))}
                   for n in meta.iter("date")]
        year = root.findtext(".//book-meta/pub-date/year")
        for number, (section_path, text) in enumerate(section_blocks(body)):
            produced = True
            section = " / ".join(section_path)
            parent = "statpearls:" + digest([version, origin, canonical_id, number])[:24]
            row = {"chunk_id": parent, "document_id": "Bookshelf:" + canonical_id,
                   "text": text, "title": title + (" -- " + section if section else ""),
                   "source": f"https://www.ncbi.nlm.nih.gov/books/{nbk}/" if nbk else "statpearls",
                   "position": section or f"section {number}", "content_hash": digest(text.encode()),
                   "retrieved_at": "", "derived_from": None}
            yield row, {"source_type": "statpearls", "corpus_version": version, "book": "StatPearls",
                        "chapter": title, "section": section, "nbk_id": nbk, "pmid": pmid,
                        "publisher_id": publisher_id, "year": year, "archived": archived(title),
                        "canonical_document_id": canonical_id,
                        "aliases": (["PMID:" + pmid] if pmid else []) + ([nbk] if nbk else []) + [title_alias(title)],
                        "updated_at": updated, "license": clean_text(permissions) if permissions is not None else "",
                        "url": row["source"] if nbk else ARCHIVE_URL, "origin": origin, "raw_sha256": digest(raw),
                        "normalization": "bookshelf-xml-text-v1"}
    if eligible and not produced:
        raise ConfigurationError(f"StatPearls XML contains no usable chapter sections: {origin}")


def json_records(stream, origin: str, version: str):
    """Also accept an authorized JSONL export or already chunked MedRAG corpus."""
    for line_number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        item = json.loads(line)
        text, title = item.get("content", item.get("text")), item.get("title")
        if not isinstance(text, str) or not text.strip() or not isinstance(title, str) or not title.strip():
            raise ConfigurationError(f"StatPearls snippet needs title and content: {origin}:{line_number}")
        section = str(item.get("section", title.rsplit(" -- ", 1)[-1] if " -- " in title else ""))
        if EXCLUDED_SECTIONS.fullmatch(section) or archived(title):
            continue
        raw_id = str(item.get("id", f"{origin}:{line_number}"))
        match = re.search(r"NBK\d+", str(item.get("nbk_id", "")) + " " + raw_id, re.I)
        nbk = match.group().upper() if match else None
        pmid = str(item["pmid"]) if item.get("pmid") else None
        canonical_id = nbk or "statpearls:" + digest(title.split(" -- ")[0])[:24]
        parent = "statpearls:" + digest([version, origin, raw_id])[:24]
        url = f"https://www.ncbi.nlm.nih.gov/books/{nbk}/" if nbk else "statpearls"
        yield {"chunk_id": parent, "document_id": "Bookshelf:" + canonical_id, "text": text,
               "title": title, "source": url, "position": section or raw_id,
               "retrieved_at": "", "content_hash": digest(text.encode()), "derived_from": None}, {
                   "source_type": "statpearls", "corpus_version": version, "book": "StatPearls",
                   "chapter": item.get("chapter", title.split(" -- ")[0]), "section": section,
                   "nbk_id": nbk, "pmid": pmid, "canonical_document_id": canonical_id,
                   "aliases": (["PMID:" + pmid] if pmid else []) + ([nbk] if nbk else []) + [title_alias(title.split(" -- ")[0])],
                   "updated_at": item.get("updated_at"), "license": item.get("license", ""),
                   "url": item.get("url", url), "origin": origin, "line": line_number,
                   "normalization": "original-json-string-v1"}
