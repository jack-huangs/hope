"""统一准备命令；完成后不会启动任何答题实验。"""
import argparse
import json
from pathlib import Path
import sys

from evidence_mdt.env import load_env
from evidence_mdt.models import DEFAULT_MODEL_BACKEND, REMOTE_MODEL_BACKENDS, create_model
from evidence_mdt.retrieval import MedCPTDense, MockDense
from . import prepare


def corpus_tokenizer(manifest):
    from transformers import AutoTokenizer
    if not manifest.is_file():
        raise ValueError("Local MedCPT model manifest does not exist")
    models = json.loads(manifest.read_bytes())["models"]
    return AutoTokenizer.from_pretrained(models["ncbi/MedCPT-Article-Encoder"]["snapshot_path"])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv.pop(0) if argv and argv[0] in {
        "sample", "batch", "verify", "corpus-download", "corpus", "source-index"} else "single"
    parser = argparse.ArgumentParser(description=__doc__ +
        " Commands: sample, batch, verify, corpus-download, corpus, source-index.")
    if command == "corpus-download":
        from .sources.download import download
        parser.add_argument("--source", choices=("textbooks", "statpearls"), required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--revision", default="main")
        parser.add_argument("--url", help="Official NCBI FTP HTTPS archive URL for StatPearls")
        parser.add_argument("--timeout", type=int, default=120)
        args = parser.parse_args(argv)
        result = download(args.source, args.output, revision=args.revision, url=args.url, timeout=args.timeout)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if command in {"corpus", "source-index"}:
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--model-manifest", type=Path, default=Path("indexes/model_download_manifest.json"))
        if command == "corpus":
            parser.add_argument("--source", choices=("textbooks", "statpearls"), required=True)
            parser.add_argument("--input", type=Path, required=True)
            parser.add_argument("--version", required=True)
        else:
            parser.add_argument("--corpus", type=Path, required=True)
            parser.add_argument("--backend", choices=("medcpt", "mock"), default="medcpt")
            parser.add_argument("--batch-size", type=int, default=256)
            parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
            parser.add_argument("--encoder-batch-size", type=int, default=16)
        args = parser.parse_args(argv)
        if command == "corpus":
            from .sources import build_corpus
            result = build_corpus(args.source, args.input, args.output, args.version, corpus_tokenizer(args.model_manifest))
        else:
            from .sources.index import build_index
            dense = MockDense() if args.backend == "mock" else MedCPTDense(
                args.model_manifest, device=args.device, encoder_batch_size=args.encoder_batch_size)
            result = build_index(args.corpus, args.output, dense, batch_size=args.batch_size)
        print(json.dumps({"status": result["status"], "chunks": result["chunks"],
                          "fingerprint": result["fingerprint"]}, ensure_ascii=False))
        return 0
    if command == "sample":
        from .selection import select_questions
        parser.add_argument("--source", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--count", type=int, required=True)
        parser.add_argument("--seed", type=int, required=True)
        parser.add_argument("--exclude", type=Path, action="append", default=[],
                            help="Prior question file or directory containing questions.jsonl; repeatable")
        args = parser.parse_args(argv)
        result = select_questions(args.source, args.output, args.count, args.seed, args.exclude)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if command == "verify":
        from .audit import verify_batch, verify_preparation
        from .state import save
        parser.add_argument("--preparation", type=Path, required=True)
        parser.add_argument("--report", type=Path)
        args = parser.parse_args(argv)
        verify = verify_batch if (args.preparation / "batch_manifest.json").exists() else verify_preparation
        result = verify(args.preparation)
        if args.report:
            target = args.report.resolve()
            if target == args.preparation.resolve() or args.preparation.resolve() in target.parents:
                parser.error("Write audit reports outside the frozen preparation directory")
            save(target, result)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=REMOTE_MODEL_BACKENDS, default=DEFAULT_MODEL_BACKEND)
    parser.add_argument("--model-name")
    parser.add_argument("--source-preparation", type=Path,
                        help="Reuse a complete frozen preparation; generate only current intervention materials")
    if command == "batch":
        parser.add_argument("--modes", nargs="+", choices=("b", "c", "d"), default=["b", "c", "d"])
    else:
        parser.add_argument("--interventions", choices=("none", "b", "c", "d"), required=True)
    parser.add_argument("--model-manifest", type=Path, default=Path("indexes/model_download_manifest.json"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--fail-fast", action="store_true", help="Stop on the first preparation error without retrying")
    parser.add_argument("--recover-minor", action="store_true",
                        help="Enable bounded B rewrite top-ups when running the prepared materials")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-records", type=int, default=8)
    parser.add_argument("--sources", nargs="+", choices=("pubmed", "textbooks", "statpearls"),
                        help="Enabled retrieval sources; defaults to pubmed textbooks statpearls, or reused frozen sources")
    parser.add_argument("--textbooks-index", type=Path)
    parser.add_argument("--statpearls-index", type=Path)
    parser.add_argument("--sources-config", type=Path, help="JSON with sources and source_indexes; paths relative to project cwd")
    parser.add_argument("--max-output-tokens", type=int,
                        help="Model output limit; defaults: B 12000, D 6000, otherwise 3000")
    args = parser.parse_args(argv)
    sources, source_indexes = args.sources, {
        key: value for key, value in {"textbooks": args.textbooks_index, "statpearls": args.statpearls_index}.items()
        if value is not None}
    if args.sources_config:
        if args.sources is not None or source_indexes:
            parser.error("Use either --sources-config or the individual source/index arguments")
        settings = json.loads(args.sources_config.read_bytes())
        if set(settings) != {"sources", "source_indexes"}:
            parser.error("Sources configuration needs exactly sources and source_indexes")
        sources, source_indexes = settings["sources"], settings["source_indexes"]
    from .sources import source_configuration
    source_configuration(sources, source_indexes, args.source_preparation)
    if args.max_output_tokens is not None and args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be positive")
    load_env(args.env_file)
    model = create_model(args.model, args.model_name)
    model.timeout = args.timeout
    preparing_b = "b" in args.modes if command == "batch" else args.interventions == "b"
    preparing_d = "d" in args.modes if command == "batch" else args.interventions == "d"
    model.max_tokens = args.max_output_tokens or (12000 if preparing_b else 6000 if preparing_d else 3000)
    model.answer_temperature = 0
    # 缺少认证在载入大模型前报告。
    import os
    if not os.environ.get(model.api_key_env):
        parser.error("Missing environment variable " + model.api_key_env)
    if not args.source_preparation and not args.model_manifest.is_file():
        parser.error("Local MedCPT model manifest does not exist")
    dense = None if args.source_preparation else MedCPTDense(args.model_manifest)
    if command == "batch":
        from .batch import prepare_batch
        state = prepare_batch(args.questions, args.output, model, dense, modes=args.modes,
                              seed=args.seed, retries=args.retries, timeout=args.timeout,
                              max_records=args.max_records, source_preparation=args.source_preparation,
                              fail_fast=args.fail_fast, recover_minor=args.recover_minor,
                              sources=sources, source_indexes=source_indexes)
        print(json.dumps({"status": state["status"], "questions": state["questions"],
                          "stages": state["stages"]}, ensure_ascii=False))
        return 0 if state["status"] == "complete" else 1
    state = prepare(args.questions, args.output, model, dense, interventions=args.interventions,
                    seed=args.seed, retries=args.retries, timeout=args.timeout, max_records=args.max_records,
                    source_preparation=args.source_preparation, fail_fast=args.fail_fast,
                    recover_minor=args.recover_minor, sources=sources, source_indexes=source_indexes)
    print(json.dumps({"status": state["status"], "questions": len(state["records"]),
                      "ready": sum(r["status"] == "ready" for r in state["records"])}, ensure_ascii=False))
    return 0 if state["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
