"""Export a self-contained batch snapshot, reusing existing local passage vectors."""
from dataclasses import asdict

from evidence_mdt.retrieval import MockDense
from ..state import digest, jsonl, save
from .pubmed import metadata as pubmed_metadata


def pubmed_chunk_metadata(records, children, spans):
    parents = {cid: value for row in records for cid, value in row.get("source_metadata", {}).items()}
    return {child["chunk_id"]: {**parents.get(span["parent_chunk_id"], pubmed_metadata(child)),
                "chunk_id": child["chunk_id"], "parent_chunk_id": span["parent_chunk_id"],
                "parent_content_sha256": span["parent_content_sha256"],
                "char_start": span["char_start"], "char_end": span["char_end"],
                "content_sha256": child["content_hash"]}
            for child, span in zip(children, spans)}


def export_snapshot(output, children, base_metadata, retriever, local_indexes, dense, index, source_config):
    ids = {row["chunk_id"] for row in children}
    extras = [value for cid, value in retriever.selected.items() if cid not in ids]
    final = children + [asdict(e) for e, _, _ in extras]
    metadata = [base_metadata[row["chunk_id"]] for row in children] + [meta for _, meta, _ in extras]
    jsonl(output / "corpus.jsonl", final)
    jsonl(output / "source_metadata.jsonl", metadata)
    save(output / "source_manifest.json", {"config": source_config,
        "indexes": {name: provider.state for name, provider in local_indexes.items()}})
    index.update(sha256=digest((output / "corpus.jsonl").read_bytes()), chunks=len(final), indexed_chunks=len(final),
                 retrieval_policy="multisource-rrf-v1", frozen_top10="initial_top10.jsonl",
                 evidence_sources=source_config,
                 source_metadata_sha256=digest((output / "source_metadata.jsonl").read_bytes()),
                 source_manifest_sha256=digest((output / "source_manifest.json").read_bytes()))
    if not isinstance(dense, MockDense):
        parts = [dense.vectors] if dense.vectors is not None and len(dense.vectors) else []
        parts.extend(dense.torch.from_numpy(local_indexes[source].vector_for(e.chunk_id)).reshape(1, -1)
                     for e, _, source in extras)
        vectors = dense.torch.cat(parts) if parts else dense.torch.empty((0, 768))
        vector_path = output / "index_manifest.vectors.pt"
        dense.torch.save(vectors, vector_path)
        index.update(vectors=str(vector_path), vectors_sha256=digest(vector_path.read_bytes()))
    save(output / "index_manifest.json", index)
