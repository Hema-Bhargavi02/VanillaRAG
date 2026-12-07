# Vanilla RAG: Defence Procurement & Policy QA

A plain-vanilla Retrieval-Augmented Generation system. It answers questions over a corpus of
procurement and policy documents, grounds each answer in retrieved passages, cites them, and
says so when the corpus can't answer.

**Stack:** Python 3.11 · PyMuPDF (structural PDF parsing) · Gemini Embedding 2 · numpy
vector index · Gemini 3.1 Flash Lite (generation).

## Quick start

```powershell
# 1. Environment (already created in .venv/)
py -3.11 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# 2. API key: edit .env and set GEMINI_API_KEY=...

# 3. Data: from https://www.kaggle.com/competitions/defence-rag-procurement-policy-reasoning-challenge/data
#    put the documents in data/corpus/ and the question file in data/questions/
#    (or, with ~/.kaggle/kaggle.json configured: .\.venv\Scripts\python -m rag download)

# 4. Build the index (parse -> chunk -> embed -> save to index/)
.\.venv\Scripts\python -m rag ingest

# 5. Ask
.\.venv\Scripts\python -m rag ask "What approval is needed for a single-source award?" --show-context
.\.venv\Scripts\python -m rag chat

# 6. Evaluate on the provided questions
.\.venv\Scripts\python -m rag eval --questions data/questions/<file>.csv            # core metrics
.\.venv\Scripts\python -m rag eval --questions data/questions/<file>.csv --judge    # + LLM judge
.\.venv\Scripts\python -m rag eval --questions data/questions/<file>.csv --retrieval-only

# Offline checks (no API key needed)
.\.venv\Scripts\python -m rag inspect --show-chunks      # see how docs were parsed/chunked
.\.venv\Scripts\python -m pytest -q
```

Example output:

```
Single-source awards above GBP 10,000 require written approval from the Head of Commercial [1].

Sources:
  [1] policy.pdf, § 2 Thresholds > 2.1 Single-source threshold, p.12
       "Single-source awards above GBP 10,000 require written approval"
```

## Web UI

```powershell
.\.venv\Scripts\streamlit run app.py      # http://localhost:8501
```

Upload PDF, TXT or MD files in the sidebar, click **Index uploaded files**, then ask questions.
Answers show their citations and the retrieved chunks. Only the uploaded files are embedded;
re-uploading a file with the same name replaces it. Restart the app after editing `.env`.

## Project layout

```
app.py                   Streamlit UI (upload + ask), port set in .streamlit/config.toml
rag/
  config.py              all settings + rationale; reads .env
  gemini_client.py       shared Gemini client, retry/backoff on 429/5xx
  ingestion/
    models.py            Section / Document / Chunk dataclasses
    pdf_parser.py        structural PDF parsing (headings, tables, header/footer removal, pages)
    loader.py            walks data/corpus; dispatches pdf / md / txt / csv / jsonl
  chunking/chunker.py    section-aware, sentence-aligned sliding window with overlap
  embedding/embedder.py  Gemini Embedding 2 (document vs query task types, 768-d, normalised)
  store/vector_store.py  numpy exact-cosine index persisted to index/
  retrieval/retriever.py top-k retrieval; guards against index/query model mismatch
  generation/
    prompts.py           grounded system prompt, JSON schema, judge prompts
    generator.py         Gemini 3.1 Flash Lite call (temp 0, JSON output)
    citations.py         citation validation, renumbering, quote verification
  pipeline.py            build_index() and RAGPipeline.ask() (abstention logic)
  evaluation/
    questions.py         question-file loader (auto-detects columns)
    metrics.py           retrieval / answer / grounding / abstention metrics
    evaluate.py          batch runner -> outputs/results.jsonl, submission.csv, eval_report.json
  cli.py, __main__.py    `python -m rag ...`
tests/                   offline unit tests (parser, chunker, citations, metrics, pipeline)
```

## Design choices (and why)

| Choice | Value | Why |
|---|---|---|
| Parsing | Structural (PyMuPDF font and layout analysis) | Policy PDFs are organised by clauses. Recovering headings means chunks never mix two clauses, and each chunk can cite "§ 4.2, p.12". Running headers, footers and page numbers are removed so they don't pollute embeddings. Tables are kept as Markdown so rows stay together. |
| Chunk size | 300 words (~400 tokens) | Big enough for a clause plus its conditions, small enough for precise retrieval and a compact prompt. |
| Overlap | 60 words (20%), sentence-aligned | A fact that straddles a boundary is complete in at least one chunk, and no chunk starts mid-sentence. |
| Chunk boundaries | Never cross sections | Each chunk is about exactly one heading, so its citation is unambiguous. |
| Embedded text | `Document title + section path + passage` | Passages often omit their topic ("the threshold is £10k"). The heading path supplies it. |
| Embedding model | `gemini-embedding-2`, 768-d | Strong retrieval model. Uses asymmetric `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types. 768-d (Matryoshka) keeps quality at ¼ the size, re-normalised. |
| Index | numpy exact cosine | About 10⁴ chunks searches in ~1 ms with no approximation error and no infrastructure. |
| k | 6 | Enough recall for multi-clause questions without diluting the prompt. Tune with `eval --retrieval-only`. |
| LLM | `gemini-3.1-flash-lite`, temperature 0 | Cheap and fast. Deterministic, extractive answers. |
| Prompt | Context-only, cite every sentence `[n]`, verbatim quote per citation, `answerable` flag, JSON schema | Makes grounding explicit and machine-checkable. |
| Abstention | (1) top score < 0.45 → abstain with no LLM call; (2) LLM `answerable=false`; (3) answer with no valid citation → rejected | Several checks against confident guessing. |

## Citations

The LLM sees passages labelled `[1]..[k]`, each with its source, section and page. It returns
an answer with inline `[n]` markers and one verbatim quote per cited passage.
`citations.py` then processes them:

1. Removes any `[n]` outside the retrieved set, so hallucinated sources never appear.
2. Maps each citation to its file, section path, page span and chunk id.
3. Checks that the quote really occurs in the cited chunk (`quote_verified`).
4. Renumbers the citations `[1]..[m]` in order of appearance, matching the "Sources" list.

## Evaluation

| Area | Metric | Needs labels? | Why it matters |
|---|---|---|---|
| Retrieval | Hit@k, Recall@k, MRR (vs gold source docs) | gold docs | If the right document isn't retrieved, the LLM can't answer. These isolate retrieval from generation. |
| Answer quality | Token-F1 vs gold answer | gold answer | Cheap and deterministic, but sensitive to wording. |
| Answer quality | LLM judge: correct / partial / incorrect (`--judge`) | gold answer | Tolerates paraphrase. Checks key facts such as numbers, thresholds and roles. |
| Grounding | Citation validity (cited passage was actually provided) | none | Catches invented sources. |
| Grounding | Quote support (verbatim quote found in cited chunk) | none | A mechanical check that each citation supports the answer. |
| Grounding | Citation doc precision (cited docs ∈ gold docs) | gold docs | Checks that the right document was cited. |
| Grounding | LLM faithfulness: supported claims / total claims (`--judge`) | none | Claim-level hallucination check. |
| Unanswerable | Abstain precision / recall / F1, false-answer rate, false-abstain rate | answerable flag | Answering an unanswerable question is the most harmful failure. Refusing too often makes the system useless. Both rates are reported. |

The evaluator auto-detects column names in the Kaggle question file (`question`, `id`,
`answer`, `source`/`doc_id`, `answerable`, `type`, …). Metrics whose labels are missing are
skipped. The grounding metrics always run. Outputs go to `outputs/`.

## Limitations / next steps

- Scanned (image-only) PDFs produce no text. They are logged during ingest and would need OCR.
- Heading detection is heuristic, based on font size, bold and clause numbering. Check with
  `python -m rag inspect`.
- Natural extensions beyond the vanilla baseline: hybrid BM25 + dense retrieval, a
  cross-encoder re-ranker, and threshold calibration on the labelled set.
- If Google changes the model id (e.g. a `-preview` suffix), set `GEMINI_LLM_MODEL` in `.env`.
