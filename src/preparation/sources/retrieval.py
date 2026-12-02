"""Fuse independent source rankings, deduplicate, then use one shared reranker."""
from collections import Counter
import math
import time

from evidence_mdt.retrieval import INITIAL_EVIDENCE_LIMIT, article_text
from ..corpus import check_lengths
from ..state import ConfigurationError, digest
from .index import local_query
from .pubmed import metadata as pubmed_metadata


class MultiSourceRetriever:
    def __init__(self, pubmed, local_indexes, dense, *, pubmed_metadata=None):
        self.pubmed, self.local_indexes, self.dense = pubmed, local_indexes, dense
        self.pubmed_metadata = pubmed_metadata or {}
        self.selected = {}
        self.last_trace = {}

    def search(self, query, limit=INITIAL_EVIDENCE_LIMIT, exclude=None):
        started = time.monotonic()
        rankings, records, source_trace = [], {}, {}
        providers = {**({"pubmed": self.pubmed} if self.pubmed is not None else {}), **self.local_indexes}
        for source, provider in providers.items():
            try:
                hits = provider.recall(query, exclude)
            except Exception as exc:
                raise ConfigurationError(f"{source} source retrieval failed: {exc}") from exc
            source_trace[source] = {"status": "ok" if any(hits) else "empty",
                **{name: [{"chunk_id": e.chunk_id, "score": score} for e, score in values]
                   for name, values in zip(("bm25_top50", "dense_top50"), hits)}}
            rankings.extend((source, name, values) for name, values in zip(("bm25", "dense"), hits))
            for values in hits:
                for evidence, _ in values:
                    metadata = (self.pubmed_metadata.get(evidence.chunk_id, pubmed_metadata(evidence.__dict__))
                                if source == "pubmed" else provider.metadata(evidence.chunk_id))
                    old = records.get(evidence.chunk_id)
                    if old and old[0] != evidence:
                        raise ConfigurationError("Conflicting cross-source chunk ID: " + evidence.chunk_id)
                    records[evidence.chunk_id] = evidence, metadata, source
        # A Bookshelf abstract and its chapter are one publication, even with different text.
        fulltext_aliases = set()
        for evidence, meta, source in records.values():
            if source == "statpearls":
                fulltext_aliases.update([meta.get("canonical_document_id"), *meta.get("aliases", [])])
        canonical, content_ids, duplicates = {}, {}, []
        for cid, (evidence, meta, source) in records.items():
            aliases = {meta.get("canonical_document_id"), *meta.get("aliases", [])}
            if source == "pubmed" and meta.get("record_type") == "book_article" and aliases & fulltext_aliases:
                canonical[cid] = None
                duplicates.append({"chunk_id": cid, "reason": "abstract_of_retrieved_statpearls_chapter",
                                   "document_id": meta.get("canonical_document_id")})
                continue
            # Case can distinguish medical units; normalize whitespace only.
            key = digest(" ".join(evidence.text.split()))
            previous = content_ids.get(key)
            if previous:
                canonical[cid] = previous
                duplicates.append({"chunk_id": cid, "kept_chunk_id": previous, "reason": "same_text"})
            else:
                canonical[cid] = cid
                content_ids[key] = cid
        rrf, votes = Counter(), {}
        for source, channel, values in rankings:
            seen = set()
            for rank, (evidence, _) in enumerate(values, 1):
                cid = canonical[evidence.chunk_id]
                if cid is not None and cid not in seen:
                    # Identical text in two corpora supplies one vote per channel.
                    votes[cid, channel] = max(votes.get((cid, channel), 0), 1 / (60 + rank))
                    seen.add(cid)
        for (cid, _channel), score in votes.items():
            rrf[cid] += score
        candidates = [records[cid][0] for cid, _ in rrf.most_common(30)]
        rerank_query = local_query(query)
        check_lengths(self.dense, rerank_query, candidates)
        scores = self.dense.rerank_scores(rerank_query, [article_text(e) for e in candidates]) if candidates else []
        if len(scores) != len(candidates) or any(not math.isfinite(score) for score in scores):
            raise ConfigurationError("Invalid multi-source reranker scores")
        ranked = sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)
        result = [e for _, e in ranked[:max(0, limit)]]
        for evidence in result:
            self.selected[evidence.chunk_id] = records[evidence.chunk_id]
        self.last_trace = {"policy": "multisource-rrf-v1", "query": query, "local_query": rerank_query,
            "sources": source_trace, "deduplicated": duplicates,
            "rrf_top30": [{"chunk_id": e.chunk_id, "score": rrf[e.chunk_id]} for e in candidates],
            "reranked": [{"chunk_id": e.chunk_id, "score": float(score)} for score, e in ranked],
            "returned_chunk_ids": [e.chunk_id for e in result],
            "source_counts": dict(Counter(records[e.chunk_id][2] for e in result)),
            "document_counts": dict(Counter(records[e.chunk_id][1].get("canonical_document_id", e.document_id) for e in result)),
            "elapsed_seconds": time.monotonic() - started}
        return result
