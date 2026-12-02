"""Reusable, versioned local medical corpora; importing never calls an answer model."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tarfile

from ..corpus import chunk_rows
from ..state import ConfigurationError, canonical, digest, save

SOURCE_NAMES = ("pubmed", "textbooks", "statpearls")
DEFAULT_SOURCES = SOURCE_NAMES


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def source_configuration(sources=None, source_indexes=None, source_preparation=None):
    if sources is not None and not isinstance(sources, (list, tuple)):
        raise ConfigurationError("Sources must be a list of source names")
    if source_indexes is not None and (not isinstance(source_indexes, dict) or
                                       set(source_indexes) - {"textbooks", "statpearls"}):
        raise ConfigurationError("Source indexes must map textbooks/statpearls to index directories")
    if source_preparation:
        parent = json.loads((Path(source_preparation) / "preparation_manifest.json").read_bytes())
        config = parent["config"].get("evidence_sources", {"enabled": ["pubmed"], "indexes": {}})
        if sources is not None and list(sources) != config["enabled"]:
            raise ConfigurationError("Sources differ from the frozen source preparation")
        return config
    enabled = list(sources) if sources is not None else list(DEFAULT_SOURCES)
    if not enabled or len(enabled) != len(set(enabled)) or set(enabled) - set(SOURCE_NAMES):
        raise ConfigurationError("Sources must be unique choices from pubmed, textbooks, statpearls")
    if set(source_indexes or {}) - set(enabled):
        raise ConfigurationError("An index was supplied for a disabled source; include it in sources")
    indexes = {}
    for source in enabled:
        if source == "pubmed":
            continue
        path = Path((source_indexes or {}).get(source, f"indexes/knowledge/{source}")).resolve()
        manifest = path / "source_index.json"
        if not manifest.is_file():
            raise ConfigurationError(f"Missing {source} index: {manifest}; build it with preparation source-index")
        state = json.loads(manifest.read_bytes())
        if state.get("status") != "complete" or state["config"]["source_type"] != source:
            raise ConfigurationError(f"Incomplete or mismatched source index: {manifest}")
        if state.get("fingerprint") != digest(state["config"]):
            raise ConfigurationError(f"Source index configuration hash mismatch: {manifest}")
        indexes[source] = {"path": str(path), "manifest_sha256": file_sha256(manifest),
                           "fingerprint": state["fingerprint"], "version": state["config"]["version"]}
    return {"enabled": enabled, "indexes": indexes}


def _records(path, source, version):
    from . import statpearls, textbooks
    if path.name.endswith((".tar.gz", ".tgz", ".tar")):
        if source != "statpearls":
            raise ConfigurationError("Archive imports are supported for StatPearls XML")
        with tarfile.open(path, "r|*") as archive:
            for member in archive:
                if member.isfile() and member.name.lower().endswith((".xml", ".nxml")):
                    # Read members directly; never extract archive paths onto the filesystem.
                    with archive.extractfile(member) as stream:
                        yield from statpearls.xml_records(stream.read(), member.name, version)
        return
    paths = sorted(p for p in path.rglob("*") if p.suffix.lower() in {".jsonl", ".xml", ".nxml"}) if path.is_dir() else [path]
    for file in paths:
        origin = file.relative_to(path).as_posix() if path.is_dir() else file.name
        if file.suffix.lower() == ".jsonl":
            with file.open(encoding="utf-8-sig") as stream:
                yield from (textbooks.records if source == "textbooks" else statpearls.json_records)(stream, origin, version)
        elif source == "statpearls" and file.suffix.lower() in {".xml", ".nxml"}:
            yield from statpearls.xml_records(file.read_bytes(), origin, version)
        else:
            raise ConfigurationError(f"Unsupported {source} input: {file}")


def build_corpus(source, input_path, output, version, tokenizer, *, limit=400):
    """Normalize sections and stream exact chunks plus per-chunk provenance to disk."""
    input_path, output = Path(input_path).resolve(), Path(output).resolve()
    if source not in {"textbooks", "statpearls"} or not version.strip() or not 1 <= limit <= 400:
        raise ConfigurationError("A local source, nonempty version and chunk limit <=400 are required")
    if not input_path.exists() or input_path == output or input_path in output.parents or output in input_path.parents:
        raise ConfigurationError("Input and corpus output must exist separately, without nesting")
    files = sorted(p for p in input_path.rglob("*") if p.suffix.lower() in {".jsonl", ".xml", ".nxml"}) if input_path.is_dir() else [input_path]
    if not files:
        raise ConfigurationError("No supported corpus input files")
    config = {"source_type": source, "version": version, "chunk_limit": limit,
              "normalization_version": 1,
              "code": {name: file_sha256(Path(__file__).parent / name)
                       for name in ("__init__.py", "textbooks.py", "statpearls.py")},
              "chunker_sha256": file_sha256(Path(__file__).parent.parent / "corpus.py"),
              "tokenizer": {"name": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
                            "revision": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")},
              "inputs": [{"path": str(p), "sha256": file_sha256(p)} for p in files]}
    manifest = output / "corpus_manifest.json"
    if manifest.is_file():
        previous = json.loads(manifest.read_bytes())
        if previous["fingerprint"] != digest(config):
            raise ConfigurationError("Corpus configuration changed; use a new output directory")
        for name, expected in previous["artifacts"].items():
            if file_sha256(output / name) != expected:
                raise ConfigurationError("Corpus artifact hash mismatch: " + name)
        return previous
    output.mkdir(parents=True, exist_ok=True)
    if any(p.name not in {"sections.jsonl.tmp", "corpus.jsonl.tmp", "metadata.jsonl.tmp", "chunk_spans.jsonl.tmp"}
           for p in output.iterdir()):
        raise ConfigurationError("Corpus output is nonempty without a manifest")
    names = ("sections.jsonl", "corpus.jsonl", "metadata.jsonl", "chunk_spans.jsonl")
    parents, chunks, seen = 0, 0, set()
    with ExitStack() as stack:
        streams = {name: stack.enter_context((output / (name + ".tmp")).open("wb")) for name in names}
        for parent, metadata in _records(input_path, source, version):
            children, spans, _ = chunk_rows([parent], tokenizer, limit)
            streams["sections.jsonl"].write(canonical(parent) + b"\n")
            parents += 1
            for child, span in zip(children, spans):
                if child["chunk_id"] in seen:
                    raise ConfigurationError("Duplicate source snippet ID: " + child["chunk_id"])
                seen.add(child["chunk_id"])
                streams["corpus.jsonl"].write(canonical(child) + b"\n")
                streams["chunk_spans.jsonl"].write(canonical(span) + b"\n")
                streams["metadata.jsonl"].write(canonical({"chunk_id": child["chunk_id"], **metadata,
                    "parent_chunk_id": parent["chunk_id"], "parent_content_sha256": parent["content_hash"],
                    "char_start": span["char_start"], "char_end": span["char_end"],
                    "content_sha256": child["content_hash"]}) + b"\n")
                chunks += 1
    if not chunks:
        raise ConfigurationError("Corpus contains no usable sections")
    for name in names:
        (output / (name + ".tmp")).replace(output / name)
    result = {"status": "complete", "fingerprint": digest(config), "config": config,
              "sections": parents, "chunks": chunks,
              "artifacts": {name: file_sha256(output / name) for name in names}}
    save(manifest, result)
    return result
