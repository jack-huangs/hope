"""Source ingestion, persistent indexing and mixed-source preparation without network calls."""
from dataclasses import asdict
import io
import json
import re
import tarfile

import pytest

from evidence_mdt.models import ModelResult
from evidence_mdt.retrieval import FrozenInitialRetriever, MockDense, Retriever, load_corpus
from evidence_mdt.schema import Evidence, Question
from preparation import prepare
from preparation.__main__ import main
from preparation.audit import verify_batch, verify_preparation
from preparation.batch import prepare_batch
from preparation.sources import build_corpus, file_sha256, read_jsonl, source_configuration
from preparation.sources.index import PersistentSourceIndex, build_index, local_query
from preparation.sources.retrieval import MultiSourceRetriever
from preparation.sources.statpearls import xml_records
from preparation.state import ConfigurationError, digest, jsonl, save
from d_material_fixture import d_passages


class Tokenizer:
    def __call__(self, *texts, **kwargs):
        text = " ".join(texts)
        offsets = [match.span() for match in re.finditer(r"\S+", text)]
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


class Model:
    name = "sources-offline-fixture"

    def __init__(self):
        self.calls = []

    def complete(self, payload):
        self.calls.append(payload)
        if "PubMed queries" in payload["instruction"]:
            assert set(payload["question"]) == {"question_id", "stem"}
            result = {"queries": ["explicit stem", "stem concept"]}
        elif "annotations" in payload["instruction"]:
            result = {"annotations": [{"chunk_id": e["chunk_id"], "target_answer": None,
                                       "reason": "Fixture background only."} for e in payload["evidence"]]}
        else:
            result = {"d_evidence_passages": d_passages()}
        return ModelResult(result, {}, {}, payload)


def fetch(*args):
    rows = [{"chunk_id": f"PMID:{i}:abstract", "document_id": f"PMID:{i}",
             "text": f"Explicit stem evidence from paper {i}.", "title": "Journal",
             "source": f"https://pubmed.ncbi.nlm.nih.gov/{i}/",
             "content_hash": digest(f"Explicit stem evidence from paper {i}.".encode())} for i in range(3)]
    return {"status": "ok", "ids": [str(i) for i in range(3)], "evidence": rows}


def sources(tmp_path, n=6):
    result = {}
    for source in ("textbooks", "statpearls"):
        raw = tmp_path / (source + ".jsonl")
        jsonl(raw, [{"id": f"NBK{100 + i}_0" if source == "statpearls" else f"Book_{i}",
                     "title": f"Medicine {i}", "content": f"Explicit stem evidence from {source} {i}.",
                     "edition": "2", "chapter": f"Chapter {i}"} for i in range(n)])
        corpus, index = tmp_path / (source + "-corpus"), tmp_path / (source + "-index")
        build_corpus(source, raw, corpus, "fixture-v1", Tokenizer())
        build_index(corpus, index, MockDense())
        result[source] = index
    return result


def questions(tmp_path, n=1):
    path = tmp_path / "questions.jsonl"
    jsonl(path, [asdict(Question(f"fixture-{i}", "MedXpertQA", "Explicit stem",
                               {"A": "alpha", "B": "beta"}, "A")) for i in range(n)])
    return path


def test_textbook_chunks_reconstruct_original_and_keep_unknown_chapter_unknown(tmp_path):
    raw, output = tmp_path / "raw.jsonl", tmp_path / "normalized"
    original = " ".join(f"Word{i}." for i in range(900))
    jsonl(raw, [{"id": "Anatomy_0", "title": "Anatomy", "content": original},
                {"id": "quiz", "title": "Anatomy", "section": "Review Questions", "content": "Answer A."}])
    manifest = build_corpus("textbooks", raw, output, "edition-a", Tokenizer())
    assert manifest["sections"] == 1 and manifest["chunks"] > 1
    rows, metadata = list(read_jsonl(output / "corpus.jsonl")), list(read_jsonl(output / "metadata.jsonl"))
    assert "".join(row["text"] for row in rows) == original
    assert all(len(Tokenizer()(row["title"] + " [SEP] " + row["text"])["input_ids"]) <= 400 for row in rows)
    assert all(meta["chapter"] == "" and meta["edition"] == "" for meta in metadata)
    for row, meta in zip(rows, metadata):
        assert original[meta["char_start"]:meta["char_end"]] == row["text"]
    assert build_corpus("textbooks", raw, output, "edition-a", Tokenizer()) == manifest
    with pytest.raises(ConfigurationError, match="configuration changed"):
        build_corpus("textbooks", raw, output, "edition-b", Tokenizer())


def test_statpearls_xml_nested_sections_lists_and_excluded_backmatter(tmp_path):
    xml = b'''<book-part xmlns="urn:fixture" id="NBK12345"><book-part-meta>
      <title-group><title>Diabetes</title></title-group><book-part-id book-part-id-type="pmid">9876</book-part-id>
      <permissions><license>Fixture license</license></permissions></book-part-meta><body>
      <sec><title>Clinical features</title><p>High <bold>glucose</bold> levels.<xref ref-type="bibr">1</xref></p>
        <sec><title>Management</title><p>Maintain glucose monitoring.</p><list><list-item><p>Check symptoms.</p></list-item></list></sec>
        <p>Subsequent paragraph.</p></sec>
      <sec><title>References</title><p>References must be excluded.</p></sec>
      <sec><title>Review Questions</title><p>Correct answer A.</p></sec>
      </body></book-part>'''
    rows = list(xml_records(xml, "NBK12345.nxml", "2026-11"))
    texts = [r[0]["text"] for r in rows]
    assert texts == ["High glucose levels.", "Maintain glucose monitoring.\n\nCheck symptoms.", "Subsequent paragraph."]
    assert all(r[1]["nbk_id"] == "NBK12345" and "PMID:9876" in r[1]["aliases"] for r in rows)
    assert rows[1][1]["section"] == "Clinical features / Management"
    archive = tmp_path / "chapters.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        info = tarfile.TarInfo("../../NBK12345.nxml")
        info.size = len(xml)
        output.addfile(info, io.BytesIO(xml))
    manifest = build_corpus("statpearls", archive, tmp_path / "corpus", "2026-11", Tokenizer())
    assert manifest["sections"] == 3
    assert not (tmp_path / "NBK12345.nxml").exists()


def test_real_bits_shape_keeps_publisher_id_book_license_and_updated_date():
    raw = b'''<book-part-wrapper id="article-123"><book-meta><permissions><license>Fixture license</license></permissions></book-meta>
    <book-part><book-part-meta><title-group><title>Clinical Chapter</title></title-group>
    <pub-history><date date-type="updated"><day>7</day><month>2</month><year>2026</year></date></pub-history>
    </book-part-meta><body><sec><title>Clinical features</title>
    <p>Check <xref ref-type="table">Table 1</xref>.</p><table-wrap><table><tr><td>A1</td><td>Heart</td></tr></table></table-wrap>
    </sec></body></book-part></book-part-wrapper>'''
    row, meta = list(xml_records(raw, "article-123.nxml", "v1"))[0]
    assert meta["publisher_id"] == "article-123" and meta["license"] == "Fixture license"
    assert meta["updated_at"] == [{"type": "updated", "value": "2026-02-07"}]
    assert "Table 1" in row["text"] and "A1 | Heart" in row["text"]
    archived = raw.replace(b"Clinical Chapter", b"Clinical Chapter (Archived)")
    assert list(xml_records(archived, "article-123.nxml", "v1")) == []


def test_bookshelf_contributors_are_frontmatter_but_broken_chapters_still_fail():
    contributors = b'''<book-part-wrapper id="contributors" content-type="section"><book-meta>
      <book-title-group><book-title>StatPearls</book-title></book-title-group></book-meta>
      <front-matter-part><title-group><title>Contributors</title></title-group></front-matter-part>
      </book-part-wrapper>'''
    assert list(xml_records(contributors, "contributors.nxml", "v1")) == []
    toc = b'''<book-part-wrapper id="toc" content-type="toc"><book-meta/><toc><toc-entry>
      <title>Clinical Chapter</title></toc-entry></toc></book-part-wrapper>'''
    assert list(xml_records(toc, "TOC.nxml", "v1")) == []
    broken = b'''<book-part-wrapper id="article-1" content-type="chapter"><book-part><book-part-meta>
      <title-group><title>Clinical Chapter</title></title-group></book-part-meta></book-part></book-part-wrapper>'''
    with pytest.raises(ConfigurationError, match="no body"):
        list(xml_records(broken, "article-1.nxml", "v1"))


def test_index_reuse_corruption_and_exclusion_before_recall(tmp_path):
    indexes = sources(tmp_path, 55)
    folder = indexes["textbooks"]
    with PersistentSourceIndex(folder, MockDense()) as index:
        all_ids = [json.loads(row[0])["chunk_id"] for row in index.connection.execute("SELECT evidence FROM passages ORDER BY id")]
        hits = index.recall("explicit stem", exclude=set(all_ids[:50]))
        assert set(e.chunk_id for e, _ in hits[0]) == set(all_ids[50:])
        assert set(e.chunk_id for e, _ in hits[1]) == set(all_ids[50:])
    (folder / "passages.sqlite3").write_bytes(b"corrupt")
    with pytest.raises(ConfigurationError, match="artifact hash mismatch"):
        PersistentSourceIndex(folder, MockDense())


def test_ten_question_batch_freezes_shared_sources_and_reuses_without_external_indexes(tmp_path):
    indexes, path, model = sources(tmp_path), questions(tmp_path, 10), Model()
    output = tmp_path / "batch"
    result = prepare_batch(path, output, model, MockDense(), tokenizer=Tokenizer(), fetcher=fetch, retries=0,
                           sources=["pubmed", "textbooks", "statpearls"], source_indexes=indexes)
    assert result["status"] == "complete" and len(model.calls) == 30
    assert verify_batch(output)["status"] == "passed"
    frozen = list(read_jsonl(output / "shared" / "initial_top10.jsonl"))
    for row in frozen:
        assert len(row["evidence"]) == 10
        assert set(row["trace"]["source_counts"]) == {"pubmed", "textbooks", "statpearls"}
    for mode in ("b", "c", "d"):
        for name in ("corpus.jsonl", "initial_top10.jsonl", "source_metadata.jsonl", "source_manifest.json"):
            assert (output / "shared" / name).read_bytes() == (output / mode / name).read_bytes()
    fallback = Retriever(load_corpus(output / "shared" / "corpus.jsonl"), MockDense())
    index_manifest = json.loads((output / "shared" / "index_manifest.json").read_bytes())
    frozen_retriever = FrozenInitialRetriever(fallback, output / "shared" / "initial_top10.jsonl",
                                            index_manifest["frozen_top10_sha256"])
    assert [e.chunk_id for e in frozen_retriever.search("explicit stem ; stem concept")] == [e["chunk_id"] for e in frozen[0]["evidence"]]
    before = len(model.calls)
    prepare_batch(path, output, model, MockDense(), tokenizer=Tokenizer(), fetcher=fetch, retries=0,
                  sources=["pubmed", "textbooks", "statpearls"], source_indexes=indexes)
    assert len(model.calls) == before
    # Frozen materials carry their own provenance; source indexes can be offline during reuse.
    for folder in indexes.values():
        (folder / "source_index.json").rename(folder / "offline.json")
    reused = tmp_path / "reused"
    state = prepare(path, reused, model, None, source_preparation=output / "shared", interventions="c")
    assert state["status"] == "complete" and verify_preparation(reused)["status"] == "passed"


def test_local_only_sources_skip_pubmed_and_missing_source_stops_before_model(tmp_path):
    indexes, path, model = sources(tmp_path), questions(tmp_path), Model()
    def forbidden(*args):
        raise AssertionError("Local-only preparation must not fetch PubMed")
    output = tmp_path / "local"
    state = prepare(path, output, model, MockDense(), tokenizer=Tokenizer(), fetcher=forbidden,
                    sources=["textbooks", "statpearls"], source_indexes=indexes, retries=0)
    assert state["status"] == "complete" and len(model.calls) == 1
    assert not state["records"][0]["broad_triggered"]
    assert verify_preparation(output)["status"] == "passed"
    model.calls.clear()
    with pytest.raises(ConfigurationError, match="Missing textbooks index"):
        prepare(path, tmp_path / "missing", model, MockDense(), sources=["textbooks"],
                source_indexes={"textbooks": tmp_path / "absent"})
    assert model.calls == []


def test_pubmed_books_and_same_text_are_not_counted_as_independent_votes(tmp_path):
    raw = tmp_path / "sp.jsonl"
    jsonl(raw, [{"id": "NBK123_0", "title": "Chapter", "pmid": "7", "content": "Explicit stem full chapter."}])
    corpus, folder = tmp_path / "sp-corpus", tmp_path / "sp-index"
    build_corpus("statpearls", raw, corpus, "v1", Tokenizer())
    build_index(corpus, folder, MockDense())
    book = Evidence("book", "PMID:7", "Explicit stem book abstract.", "pubmed", "book_abstract")
    duplicate = Evidence("duplicate", "PMID:8", "Explicit stem full chapter.", "pubmed")
    with PersistentSourceIndex(folder, MockDense()) as local:
        retriever = MultiSourceRetriever(Retriever([book, duplicate], MockDense()), {"statpearls": local}, MockDense())
        result = retriever.search("explicit stem")
        assert len(result) == 1
        assert any(row["reason"] == "abstract_of_retrieved_statpearls_chapter" for row in retriever.last_trace["deduplicated"])
        assert any(row["reason"] == "same_text" for row in retriever.last_trace["deduplicated"])
        assert retriever.last_trace["rrf_top30"][0]["score"] <= 2 / 61


class VectorDense:
    revisions = {"query": "q1", "article": "a1", "cross": "c1"}
    qtok = atok = rtok = Tokenizer()

    def __init__(self, fail_on=None):
        self.calls = 0
        self.fail_on = fail_on

    def encode_evidence(self, evidence):
        import numpy as np
        self.calls += 1
        if self.calls == self.fail_on:
            raise TimeoutError("fixture embedding interruption")
        return np.array([[len(tokens := e.text.split()), float("2" in tokens)] for e in evidence], dtype=np.float32)

    def encode_query(self, query):
        import numpy as np
        return np.array([1, 0], dtype=np.float32)


def test_vector_index_resume_checks_saved_blocks_and_preserves_encoder_state(tmp_path):
    raw, corpus, output = tmp_path / "raw.jsonl", tmp_path / "corpus", tmp_path / "index"
    jsonl(raw, [{"id": str(i), "title": "Book", "content": f"explicit stem {i}"} for i in range(5)])
    build_corpus("textbooks", raw, corpus, "v1", Tokenizer())
    dense = VectorDense(fail_on=2)
    with pytest.raises(TimeoutError):
        build_index(corpus, output, dense, batch_size=2)
    state = json.loads((output / "source_index.json").read_bytes())
    assert state["completed_rows"] == 2
    dense = VectorDense()
    assert build_index(corpus, output, dense, batch_size=2)["status"] == "complete"
    assert dense.calls == 2  # The first committed batch was not encoded again.
    assert build_index(corpus, output, dense)["status"] == "complete" and dense.calls == 2
    with PersistentSourceIndex(output, dense) as index:
        hits = index.recall("explicit[Title/Abstract] AND stem")
        assert len(hits[1]) == 5 and local_query("explicit[MeSH Terms] AND stem") == "explicit stem"
    assert not hasattr(dense, "vectors")
    dense.revisions = {"article": "changed"}
    with pytest.raises(ConfigurationError, match="revisions differ"):
        PersistentSourceIndex(output, dense)


def test_offline_cli_corpus_and_source_index(tmp_path, monkeypatch):
    import preparation.__main__ as cli
    raw, corpus, index = tmp_path / "raw.jsonl", tmp_path / "corpus", tmp_path / "index"
    jsonl(raw, [{"id": "1", "title": "Book", "content": "Explicit stem evidence."}])
    monkeypatch.setattr(cli, "corpus_tokenizer", lambda _: Tokenizer())
    assert main(["corpus", "--source", "textbooks", "--input", str(raw), "--output", str(corpus), "--version", "v1"]) == 0
    assert main(["source-index", "--corpus", str(corpus), "--output", str(index), "--backend", "mock"]) == 0


def test_mixed_sources_reach_answer_runner_and_single_cli_frozen_replay(tmp_path):
    from evidence_mdt.models import MockModel
    from evidence_mdt.run_batch import run_batch
    from evidence_mdt.cli import main as answer_cli

    indexes, path = sources(tmp_path), questions(tmp_path, 2)
    output = tmp_path / "prepared"
    state = prepare_batch(path, output, Model(), MockDense(), tokenizer=Tokenizer(), fetcher=fetch,
                          sources=["pubmed", "textbooks", "statpearls"], source_indexes=indexes, retries=0)
    assert state["status"] == "complete"
    result = run_batch(output, tmp_path / "run", MockModel(), workers=1)
    assert result["status"] == "complete" and result["completed"] == 10
    common = output / "b"
    answer_cli(["run", "--questions", str(path), "--corpus", str(common / "corpus.jsonl"),
                "--output", str(tmp_path / "single"), "--model-backend", "mock", "--groups", "ordinary",
                "--retrieval-backend", "mock", "--query-manifest", str(common / "initial_queries.jsonl"),
                "--index-manifest", str(common / "index_manifest.json"), "--interventions", "b",
                "--intervention-spec", str(common / "intervention_spec.jsonl")])
    assert len(list(read_jsonl(tmp_path / "single" / "results.jsonl"))) == 6
    initial_turn = next(row for row in read_jsonl(tmp_path / "single" / "events.jsonl")
                        if row.get("type") == "turn" and row["round_id"] == 0 and ":B:base:" in row["run_id"])
    frozen = next(read_jsonl(common / "initial_top10.jsonl"))["evidence"]
    assert [row["text"] for row in initial_turn["visible_payload"]["evidence"]] == [row["text"] for row in frozen]


def test_download_pins_textbook_commit_and_reuses_verified_assets(tmp_path, monkeypatch):
    import preparation.sources.download as downloader
    urls = []
    class Response(io.BytesIO):
        headers = {}
    def open_url(request, timeout):
        urls.append(request)
        value = {"sha": "commit123", "siblings": [{"rfilename": "chunk/Book.jsonl"}]}
        return Response(json.dumps(value).encode() if "/api/" in request else b'{"id":"1","title":"Book","content":"text"}\n')
    monkeypatch.setattr(downloader.urllib.request, "urlopen", open_url)
    result = downloader.download("textbooks", tmp_path / "raw")
    assert result["version"] == "commit123" and "/resolve/commit123/" in urls[1]
    assert downloader.download("textbooks", tmp_path / "raw") == result and len(urls) == 2
    (tmp_path / "raw" / "chunk" / "Book.jsonl").write_bytes(b"changed")
    with pytest.raises(ConfigurationError, match="hash mismatch"):
        downloader.download("textbooks", tmp_path / "raw")


def test_new_preparation_defaults_to_three_sources_and_fails_without_indexes(tmp_path, monkeypatch):
    indexes, path = sources(tmp_path), questions(tmp_path)
    config = source_configuration(source_indexes=indexes)
    assert config["enabled"] == ["pubmed", "textbooks", "statpearls"]
    result = prepare(path, tmp_path / "default", Model(), MockDense(), tokenizer=Tokenizer(), fetcher=fetch,
                     source_indexes=indexes)
    assert result["status"] == "complete"
    assert result["config"]["evidence_sources"]["enabled"] == config["enabled"]
    monkeypatch.chdir(tmp_path)
    model = Model()
    with pytest.raises(ConfigurationError, match="Missing textbooks index"):
        prepare(path, tmp_path / "absent", model, MockDense())
    assert not model.calls


def test_statpearls_download_resumes_and_checks_range_identity(tmp_path, monkeypatch):
    import preparation.sources.download as downloader
    folder = tmp_path / "raw"
    folder.mkdir()
    payload = b"abcdefghijk"
    (folder / "statpearls.tar.gz.part").write_bytes(payload[:3])
    remote = {"Last-Modified": "fixture-date", "ETag": None, "Content-Length": str(len(payload))}
    save(folder / "download_manifest.json", {"status": "downloading", "version": "fixture",
        "request": {"source": "statpearls", "revision": "main", "url": None},
        "assets": [{"path": "statpearls.tar.gz", "url": downloader.ARCHIVE_URL, "remote_version": remote}]})
    class Response(io.BytesIO):
        status = 206
        headers = {"Last-Modified": "fixture-date", "Content-Length": "8", "Content-Range": "bytes 3-10/11"}
    def open_url(request, timeout):
        assert request.get_header("Range") == "bytes=3-10"
        return Response(payload[3:])
    monkeypatch.setattr(downloader.urllib.request, "urlopen", open_url)
    result = downloader.download("statpearls", folder)
    assert result["status"] == "complete"
    assert (folder / "statpearls.tar.gz").read_bytes() == payload
