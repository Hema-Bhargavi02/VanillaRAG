"""
rag/cli.py — Command-line entry point (`python -m rag <command>`).

Commands:
  ingest                      Parse + chunk + embed the corpus in data/corpus/ -> index/
  inspect [--file F]          Show how a document was parsed and chunked (no API calls)
  ask "question" [--show-context]   Answer one question with citations
  chat                        Interactive question loop
  eval --questions FILE [--judge] [--retrieval-only] [--limit N]
                              Batch-answer a question set, write outputs/, print metrics
  download                    Fetch the Kaggle competition data into data/ (needs Kaggle creds)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from rag.config import settings

KAGGLE_COMPETITION = "defence-rag-procurement-policy-reasoning-challenge"


def _cmd_ingest(args) -> None:
    from rag.pipeline import build_index
    corpus = Path(args.corpus) if args.corpus else settings.corpus_dir
    store = build_index(corpus_dir=corpus)
    print(json.dumps(store.manifest, indent=2))
    print(f"Index saved to {settings.index_dir}")


def _cmd_inspect(args) -> None:
    from rag.chunking import chunk_document
    from rag.ingestion import load_corpus
    from rag.ingestion.loader import parse_text
    from rag.ingestion.pdf_parser import parse_pdf

    if args.file:
        p = Path(args.file)
        docs = [parse_pdf(p) if p.suffix.lower() == ".pdf" else
                parse_text(p.read_text(encoding="utf-8", errors="ignore"), p.stem, p.name)]
    else:
        docs = load_corpus(settings.corpus_dir)[: args.max_docs]
    for d in docs:
        chunks = chunk_document(d)
        print(f"\n=== {d.source} | title: {d.title} | {len(d.sections)} sections | {len(chunks)} chunks")
        for s in d.sections[: args.max_sections]:
            print(f"  § {s.heading or '(no heading)'}  [p.{s.page_start}-{s.page_end}, {len(s.text.split())} words]")
        if args.show_chunks:
            for c in chunks[: args.max_sections]:
                print(f"\n  --- {c.chunk_id} | {c.citation_label()}\n  {c.text[:500]}")


def _print_answer(ans, show_context: bool) -> None:
    print("\n" + ans.render())
    if ans.abstain_reason:
        print(f"\n(abstained: {ans.abstain_reason})")
    if show_context:
        print("\nRetrieved chunks:")
        for h in ans.retrieved:
            print(f"  #{h['rank']}  score={h['score']:.3f}  {h['chunk_id']}")


def _cmd_ask(args) -> None:
    from rag.pipeline import RAGPipeline
    pipe = RAGPipeline(k=args.k)
    _print_answer(pipe.ask(args.question), args.show_context)


def _cmd_chat(args) -> None:
    from rag.pipeline import RAGPipeline
    pipe = RAGPipeline(k=args.k)
    print("Ask a question (empty line to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        _print_answer(pipe.ask(q), args.show_context)


def _cmd_eval(args) -> None:
    from rag.evaluation.evaluate import run_evaluation
    report = run_evaluation(Path(args.questions), judge=args.judge,
                            retrieval_only=args.retrieval_only, limit=args.limit)
    print(json.dumps(report, indent=2))
    print(f"\nPer-question results, submission.csv and eval_report.json written to {settings.outputs_dir}")


def _cmd_download(args) -> None:
    import zipfile
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    target = settings.corpus_dir.parent / "raw"
    target.mkdir(parents=True, exist_ok=True)
    api.competition_download_files(KAGGLE_COMPETITION, path=str(target))
    for z in target.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(target)
    print(f"Downloaded to {target}. Move the documents into {settings.corpus_dir} "
          f"and the question file into {settings.questions_dir}.")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("google_genai").setLevel(logging.WARNING)

    p = argparse.ArgumentParser(prog="python -m rag", description="Plain-vanilla RAG over procurement/policy docs")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="parse, chunk, embed and index the corpus")
    s.add_argument("--corpus", help=f"corpus folder (default {settings.corpus_dir})")
    s.set_defaults(func=_cmd_ingest)

    s = sub.add_parser("inspect", help="show parsed structure/chunks (no API calls)")
    s.add_argument("--file")
    s.add_argument("--max-docs", type=int, default=3)
    s.add_argument("--max-sections", type=int, default=25)
    s.add_argument("--show-chunks", action="store_true")
    s.set_defaults(func=_cmd_inspect)

    for name, fn in (("ask", _cmd_ask), ("chat", _cmd_chat)):
        s = sub.add_parser(name, help=f"{name} with citations")
        if name == "ask":
            s.add_argument("question")
        s.add_argument("--k", type=int, default=None)
        s.add_argument("--show-context", action="store_true")
        s.set_defaults(func=fn)

    s = sub.add_parser("eval", help="run + score a question set")
    s.add_argument("--questions", required=True)
    s.add_argument("--judge", action="store_true", help="add LLM-as-judge correctness & faithfulness")
    s.add_argument("--retrieval-only", action="store_true", help="score retrieval only (no LLM)")
    s.add_argument("--limit", type=int, default=None)
    s.set_defaults(func=_cmd_eval)

    s = sub.add_parser("download", help="download Kaggle competition data")
    s.set_defaults(func=_cmd_download)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
