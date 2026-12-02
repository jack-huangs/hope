"""PubMed keeps its existing E-utilities fetcher and supplies shared provenance."""
from ..corpus import fetch_pubmed


def metadata(row):
    pmid = row["document_id"].removeprefix("PMID:")
    return {"source_type": "pubmed", "pmid": pmid, "url": row.get("source", ""),
            "record_type": "book_article" if row.get("position", "").startswith("book_abstract") else "journal_article",
            "canonical_document_id": row["document_id"], "aliases": [row["document_id"]]}
