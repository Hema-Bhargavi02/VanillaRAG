"""
app.py — Streamlit web UI for the RAG system (http://localhost:8501).

Run:  .\\.venv\\Scripts\\streamlit run app.py     (port is set in .streamlit/config.toml)

- Sidebar : upload PDF/TXT/MD files, index them (only the new files are embedded), and see
            what is already in the index. Uploads are saved to data/corpus/, so a later
            `python -m rag ingest` includes them too.
- Main    : ask questions; each answer shows its [n] citations (file, section, page,
            supporting quote) and, in an expander, the retrieved chunks.

This file is only presentation; parsing, retrieval and generation live in the `rag` package.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from rag.config import settings
from rag.pipeline import RAGAnswer, RAGPipeline, add_files
from rag.store import VectorStore

st.set_page_config(page_title="Procurement Policy Q&A", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner="Loading index...")
def load_pipeline(index_stamp: float) -> RAGPipeline:
    """Cached per index version: `index_stamp` changes whenever the index is rewritten."""
    return RAGPipeline()


def index_stamp() -> float | None:
    path = settings.index_dir / "manifest.json"
    return path.stat().st_mtime if path.exists() else None


def md(text: str) -> str:
    return text.replace("$", "\\$")   # stop Streamlit reading money amounts as LaTeX


def index_uploads(uploads) -> None:
    settings.corpus_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in uploads:
        path = settings.corpus_dir / Path(f.name).name   # drop any directory components
        path.write_bytes(f.getvalue())
        paths.append(path)
    # st.status shows each step as it happens, so the page never looks frozen
    with st.status("Indexing...", expanded=True) as status:
        def progress(msg: str) -> None:
            status.write(msg)
            status.update(label=msg)
        _, added = add_files(paths, progress=progress)
        status.update(label="Indexing complete", state="complete", expanded=False)
    for name, n in added.items():
        if n:
            st.success(f"{name}: indexed {n} chunks")
        else:
            st.warning(f"{name}: no text found (scanned PDFs need OCR)")


def show_answer(ans: RAGAnswer) -> None:
    if not ans.answerable:
        st.info(ans.answer)
    else:
        st.markdown(md(ans.answer))
        st.markdown("**Sources**")
        for c in ans.citations:
            st.markdown(md(f"**[{c.number}]** {c.label}"))
            if c.quote:
                st.caption(md(f"“{c.quote}”" + ("" if c.quote_verified else "  ⚠️ quote not verified")))
    with st.expander("Retrieved chunks"):
        st.dataframe(ans.retrieved, hide_index=True)


# ---------- sidebar: upload & index ----------
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("Index uploaded files", type="primary", disabled=not uploads):
        try:
            index_uploads(uploads)
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")

    stamp = index_stamp()
    if stamp:
        try:
            sources = sorted({c.source for c in VectorStore.load(settings.index_dir).chunks})
            st.caption(f"{len(sources)} document(s) in the index")
            with st.expander("Indexed documents"):
                st.text("\n".join(sources))
        except Exception as exc:
            st.error(f"Could not read the index: {exc}")

# ---------- main: ask ----------
st.title("Procurement Policy Q&A")
st.caption("Answers come only from your documents, with citations.")

if not settings.gemini_api_key:
    st.error("GEMINI_API_KEY is empty. Add it to .env and restart the app.")
    st.stop()
if not stamp:
    st.info("Upload a document in the sidebar and click **Index uploaded files** to begin.")
    st.stop()

history: list[RAGAnswer] = st.session_state.setdefault("history", [])
for past in history:
    with st.chat_message("user"):
        st.markdown(md(past.question))
    with st.chat_message("assistant"):
        show_answer(past)

question = st.chat_input("Ask a question about your documents")
if question:
    with st.chat_message("user"):
        st.markdown(md(question))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching and answering..."):
                answer = load_pipeline(stamp).ask(question)
            history.append(answer)
            show_answer(answer)
        except Exception as exc:
            st.error(f"Could not answer: {exc}")
