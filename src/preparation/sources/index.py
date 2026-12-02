"""Persistent SQLite BM25 and resumable MedCPT vectors for large local corpora."""
from __future__ import annotations

from itertools import zip_longest
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from evidence_mdt.retrieval import MockDense, article_text, tokens
from evidence_mdt.schema import Evidence
from ..corpus import check_lengths
from ..state import ConfigurationError, canonical, digest, save
from . import file_sha256, read_jsonl


def local_query(query):
    """Convert PubMed field labels/operators to keywords for both local encoders."""
    return " ".join(re.sub(r"\b(?:AND|OR|NOT)\b", " ", re.sub(r"\[[^\]]*\]", " ", query)).split())


def _array(value):
    import numpy as np
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2 or not array.shape[1] or not np.isfinite(array).all():
        raise ConfigurationError("Invalid source embedding matrix")
    return array


def _verify_files(folder, artifacts):
    for name, expected in artifacts.items():
        if Path(name).name != name or not (folder / name).is_file() or file_sha256(folder / name) != expected:
            raise ConfigurationError("Source index artifact hash mismatch: " + name)


def build_index(corpus, output, dense, *, batch_size=256):
    corpus, output = Path(corpus).resolve(), Path(output).resolve()
    if batch_size < 1 or corpus == output or corpus in output.parents or output in corpus.parents:
        raise ConfigurationError("Index output must be separate from corpus; batch size must be positive")
    parent_path = corpus / "corpus_manifest.json"
    parent = json.loads(parent_path.read_bytes())
    if parent.get("status") != "complete":
        raise ConfigurationError("Source corpus is incomplete")
    _verify_files(corpus, parent["artifacts"])
    backend = "mock" if isinstance(dense, MockDense) else "medcpt"
    if backend == "medcpt" and not all(hasattr(dense, name) for name in ("encode_evidence", "encode_query")):
        raise ConfigurationError("Source indexing requires the MedCPT encoder API")
    config = {"index_version": 1, "source_type": parent["config"]["source_type"],
              "index_code_sha256": file_sha256(Path(__file__)),
              "version": parent["config"]["version"], "corpus_manifest_sha256": file_sha256(parent_path),
              "corpus_sha256": parent["artifacts"]["corpus.jsonl"],
              "metadata_sha256": parent["artifacts"]["metadata.jsonl"],
              "backend": backend, "model_revisions": getattr(dense, "revisions", None),
              "lexical": "sqlite-fts5-unicode61-bm25", "embedding": "title-text-pair-cls-inner-product"}
    path = output / "source_index.json"
    if path.exists():
        state = json.loads(path.read_bytes())
        if state["fingerprint"] != digest(config):
            raise ConfigurationError("Source index configuration changed; use a new output directory")
        _verify_files(output, state.get("artifacts", {}))
        if state["status"] == "complete":
            return state
    else:
        if output.exists() and any(output.iterdir()):
            raise ConfigurationError("Source index output is nonempty without a manifest")
        state = {"status": "building", "fingerprint": digest(config), "config": config,
                 "chunks": parent["chunks"], "completed_rows": 0, "blocks": [], "artifacts": {},
                 "corpus_manifest": parent}
        save(path, state)
    state["execution"] = getattr(dense, "execution", {"backend": backend})
    db = output / "passages.sqlite3"
    if "passages.sqlite3" not in state["artifacts"]:
        temporary = output / "passages.sqlite3.tmp"
        temporary.unlink(missing_ok=True)
        with closing(sqlite3.connect(temporary)) as connection:
            connection.execute("CREATE TABLE passages (id INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE, evidence TEXT, metadata TEXT)")
            connection.execute("CREATE VIRTUAL TABLE lexical USING fts5(title, text, content='')")
            count = 0
            for row, metadata in zip_longest(read_jsonl(corpus / "corpus.jsonl"), read_jsonl(corpus / "metadata.jsonl")):
                if row is None or metadata is None or row["chunk_id"] != metadata["chunk_id"]:
                    raise ConfigurationError("Source corpus and metadata order differ")
                evidence = Evidence(**row)
                if metadata.get("source_type") != config["source_type"] or digest(evidence.text.encode()) != evidence.content_hash:
                    raise ConfigurationError("Invalid source provenance or content hash")
                check_lengths(dense, "", [evidence])
                count += 1
                connection.execute("INSERT INTO passages VALUES (?,?,?,?)",
                                   (count, evidence.chunk_id, canonical(row).decode(), canonical(metadata).decode()))
                connection.execute("INSERT INTO lexical(rowid,title,text) VALUES (?,?,?)",
                                   (count, " ".join(tokens(evidence.title)), " ".join(tokens(evidence.text))))
            if count != state["chunks"]:
                raise ConfigurationError("Source corpus chunk count mismatch")
            connection.commit()
        # The database is finalized before expensive embeddings start.
        temporary.replace(db)
        state["artifacts"][db.name] = file_sha256(db)
        save(path, state)
    if backend == "medcpt":
        import numpy as np
        vector_path = output / "vectors.npy"
        vectors = None
        if state.get("dimensions"):
            vectors = np.load(vector_path, mmap_mode="r+")
            if vectors.shape != (state["chunks"], state["dimensions"]):
                raise ConfigurationError("Source vector shape mismatch")
            committed = 0
            for block in state["blocks"]:
                if block["start"] != committed or not committed < block["end"] <= state["chunks"]:
                    raise ConfigurationError("Source vector checkpoint ranges differ")
                if digest(vectors[block["start"]:block["end"]].tobytes()) != block["sha256"]:
                    raise ConfigurationError("Incomplete source vector block hash mismatch")
                committed = block["end"]
            if committed != state["completed_rows"]:
                raise ConfigurationError("Source vector checkpoint progress differs")
        with closing(sqlite3.connect(db)) as connection:
            start = state["completed_rows"]
            while start < state["chunks"]:
                rows = connection.execute("SELECT evidence FROM passages WHERE id>? ORDER BY id LIMIT ?",
                                          (start, batch_size)).fetchall()
                evidence = [Evidence(**json.loads(row[0])) for row in rows]
                values = _array(dense.encode_evidence(evidence))
                if len(values) != len(evidence):
                    raise ConfigurationError("Source embedding row count mismatch")
                if vectors is None:
                    vectors = np.lib.format.open_memmap(vector_path, mode="w+", dtype="float32",
                                                        shape=(state["chunks"], values.shape[1]))
                    state["dimensions"] = values.shape[1]
                if values.shape[1] != state["dimensions"]:
                    raise ConfigurationError("Source embedding dimension changed")
                end = start + len(values)
                vectors[start:end] = values
                vectors.flush()
                state["blocks"].append({"start": start, "end": end, "sha256": digest(values.tobytes())})
                state["completed_rows"] = end
                save(path, state)
                start = end
        del vectors
        state["artifacts"][vector_path.name] = file_sha256(vector_path)
    else:
        state["completed_rows"] = state["chunks"]
    state["status"] = "complete"
    save(path, state)
    return state


class PersistentSourceIndex:
    """One reusable source index. Encoders are shared, passage vectors stay separate."""
    def __init__(self, folder, dense):
        self.folder = Path(folder).resolve()
        self.state = json.loads((self.folder / "source_index.json").read_bytes())
        config = self.state["config"]
        if self.state["fingerprint"] != digest(config):
            raise ConfigurationError("Source index configuration hash mismatch")
        backend = "mock" if isinstance(dense, MockDense) else "medcpt"
        if self.state["status"] != "complete" or config["backend"] != backend:
            raise ConfigurationError("Source index is incomplete or backend differs")
        if config["model_revisions"] != getattr(dense, "revisions", None):
            raise ConfigurationError("Source index MedCPT revisions differ")
        _verify_files(self.folder, self.state["artifacts"])
        self.dense, self.source_type = dense, config["source_type"]
        self.connection = sqlite3.connect((self.folder / "passages.sqlite3").as_uri() + "?mode=ro", uri=True)
        self.vectors = None
        if backend == "medcpt":
            import numpy as np
            self.vectors = np.load(self.folder / "vectors.npy", mmap_mode="r")
            if self.vectors.shape != (self.state["chunks"], self.state["dimensions"]):
                self.close()
                raise ConfigurationError("Source index vector shape mismatch")
        self.cache = {}

    def close(self):
        self.connection.close()
        self.vectors = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _record(self, index):
        if index not in self.cache:
            row = self.connection.execute("SELECT evidence,metadata FROM passages WHERE id=?", (index,)).fetchone()
            if row is None:
                raise ConfigurationError("Source index points to a missing passage")
            self.cache[index] = Evidence(**json.loads(row[0])), json.loads(row[1])
        return self.cache[index]

    def metadata(self, chunk_id):
        row = self.connection.execute("SELECT id FROM passages WHERE chunk_id=?", (chunk_id,)).fetchone()
        if row is None:
            raise ConfigurationError("Source metadata is missing: " + chunk_id)
        return self._record(row[0])[1]

    def vector_for(self, chunk_id):
        row = self.connection.execute("SELECT id FROM passages WHERE chunk_id=?", (chunk_id,)).fetchone()
        if row is None or self.vectors is None:
            raise ConfigurationError("Source vector is missing: " + chunk_id)
        return self.vectors[row[0] - 1].copy()

    def recall(self, query, exclude=None):
        query = local_query(query)
        words = sorted(set(tokens(query)))
        if not words:
            return [[], []]
        excluded = {row[0] for cid in (exclude or ()) for row in
                    self.connection.execute("SELECT id FROM passages WHERE chunk_id=?", (cid,))}
        condition = " AND rowid NOT IN (" + ",".join("?" for _ in excluded) + ")" if excluded else ""
        sql = "SELECT rowid,bm25(lexical) FROM lexical WHERE lexical MATCH ?" + condition + " ORDER BY 2,rowid LIMIT 50"
        lexical = [(row[0], -row[1]) for row in self.connection.execute(sql, [" OR ".join('"' + w + '"' for w in words), *sorted(excluded)])]
        dense_hits = []
        if self.vectors is None:
            # Explicit offline fixture backend only; live runs always use saved MedCPT vectors.
            word_set = set(words)
            for index, text in self.connection.execute("SELECT id,evidence FROM passages ORDER BY id"):
                if index not in excluded:
                    e = Evidence(**json.loads(text))
                    dense_hits.append((index, float(len(word_set & set(tokens(article_text(e)))))))
            dense_hits = sorted(dense_hits, key=lambda hit: (-hit[1], hit[0]))[:50]
        else:
            import numpy as np
            query_vector = _array(self.dense.encode_query(query).reshape(1, -1))[0]
            for start in range(0, len(self.vectors), 4096):
                scores = self.vectors[start:start + 4096] @ query_vector
                if not np.isfinite(scores).all():
                    raise ConfigurationError("Nonfinite source retrieval scores")
                indices = np.arange(start + 1, start + 1 + len(scores))
                keep = np.array([i not in excluded for i in indices], dtype=bool)
                order = np.lexsort((indices[keep], -scores[keep]))[:50]
                dense_hits.extend((int(i), float(s)) for i, s in zip(indices[keep][order], scores[keep][order]))
                dense_hits = sorted(dense_hits, key=lambda hit: (-hit[1], hit[0]))[:50]
        return [[(self._record(index)[0], score) for index, score in hits] for hits in (lexical, dense_hits)]
