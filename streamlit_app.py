"""Streamlit dashboard for the Company Brain knowledge base."""

from __future__ import annotations

import asyncio
from pathlib import Path

import streamlit as st

from config import settings
from ingestion.chunker import chunk_markdown_document
from ingestion.embedder import embed_texts
from ingestion.parser import parse_document
from retrieval.cache import get_cache
from retrieval.rag_pipeline import (
    NO_CONTEXT_ANSWER,
    clear_session,
    generate_answer_with_usage,
)
from retrieval.reranker import is_confident, rerank_with_metadata
from retrieval.vector_store import (
    get_stats,
    get_store,
    get_top_questions,
    list_documents,
)

st.set_page_config(page_title=settings.APP_TITLE, page_icon="🧠", layout="wide")

WORKSPACE = settings.WORKSPACE_ID


@st.cache_resource
def setup_environment():
    Path("data").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    get_store().ensure_collection()


try:
    setup_environment()
except Exception as exc:  # pragma: no cover - infrastructure guard
    st.error(f"Could not initialise Qdrant: {exc}")

if "session_id" not in st.session_state:
    st.session_state.session_id = "streamlit_session"
if "messages" not in st.session_state:
    st.session_state.messages = []


def ingest_upload(uploaded_file) -> None:
    data = uploaded_file.read()
    parsed = parse_document(uploaded_file.name, data)
    store = get_store()

    if store.get_document_hash(parsed.doc_name, WORKSPACE) == parsed.doc_id:
        st.info(f"'{parsed.doc_name}' is already indexed (SHA-256 match).")
        return

    chunks = chunk_markdown_document(
        parsed.markdown,
        parsed.doc_name,
        max_chars=settings.MAX_CHARS,
        overlap=settings.CHUNK_OVERLAP,
        doc_id=parsed.doc_id,
    )
    if not chunks:
        st.error("No extractable text found.")
        return

    embeddings = asyncio.run(embed_texts([chunk.content for chunk in chunks]))
    store.upsert_chunks(
        chunks,
        embeddings,
        doc_id=parsed.doc_id,
        filename=parsed.doc_name,
        workspace_id=WORKSPACE,
    )
    get_cache().bump_corpus_version(WORKSPACE)
    st.success(f"'{parsed.doc_name}' indexed successfully ({len(chunks)} chunks)")


with st.sidebar:
    st.title("🧠 Company Brain")
    st.write("Upload SOPs, policies, manuals and FAQs — ask grounded questions.")

    st.header("📄 Upload Document")
    uploaded = st.file_uploader("Upload PDF, TXT, or MD", type=["pdf", "txt", "md"])
    if uploaded:
        with st.spinner("Parsing and indexing document..."):
            try:
                ingest_upload(uploaded)
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

    st.header("📚 Knowledge Base")
    documents = list_documents(WORKSPACE)
    if documents:
        for document in documents:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"**{document['doc_name']}** ({document['chunks']} chunks)")
            with col2:
                if st.button("🗑️", key=f"del_{document['doc_name']}"):
                    get_store().delete_document(document["doc_name"], WORKSPACE)
                    get_cache().bump_corpus_version(WORKSPACE)
                    st.rerun()
    else:
        st.info("No documents uploaded yet.")

    st.header("📊 Stats")
    stats = get_stats(WORKSPACE)
    st.metric("Total Documents", stats["total_documents"])
    st.metric("Knowledge Chunks", stats["total_chunks"])

    if st.button("Clear Conversation"):
        clear_session(st.session_state.session_id)
        st.session_state.messages = []
        st.rerun()

st.title("💬 Ask a Question")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption(f"**Sources:** {', '.join(message['sources'])}")

if prompt := st.chat_input("What is our refund policy?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving, reranking and generating..."):
            try:
                query_embedding = get_cache().get_query_embedding(WORKSPACE, prompt)
                if query_embedding is None:
                    query_embedding = asyncio.run(embed_texts([prompt]))[0]
                    get_cache().set_query_embedding(WORKSPACE, prompt, query_embedding)

                candidates = get_store().hybrid_search(
                    prompt,
                    query_embedding,
                    top_k=settings.INITIAL_TOP_K,
                    workspace_id=WORKSPACE,
                )
                if not candidates:
                    answer = NO_CONTEXT_ANSWER
                    sources: list[str] = []
                    chunks = []
                else:
                    outcome = rerank_with_metadata(
                        prompt,
                        candidates,
                        top_k=settings.FINAL_TOP_K,
                    )
                    if outcome.used_cross_encoder and not is_confident(outcome.top_score):
                        answer = NO_CONTEXT_ANSWER
                        sources = []
                        chunks = []
                    else:
                        generation = asyncio.run(
                            generate_answer_with_usage(
                                prompt,
                                outcome.results,
                                st.session_state.session_id,
                            )
                        )
                        answer = generation.answer
                        sources = list(
                            dict.fromkeys(
                                chunk.filename or chunk.doc_name
                                for chunk in outcome.results
                            )
                        )
                        chunks = outcome.results

                st.markdown(answer)
                if sources:
                    st.caption(f"**Sources:** {', '.join(sources)}")

                if chunks:
                    with st.expander("Pipeline Trace (exact chunks used)"):
                        for index, chunk in enumerate(chunks):
                            st.write(
                                f"**Chunk {index + 1} from `{chunk.filename or chunk.doc_name}`**"
                            )
                            st.write(
                                f"*Section: {chunk.section_path or '—'} | "
                                f"Semantic: {chunk.semantic_score:.3f} | "
                                f"BM25: {chunk.bm25_score:.3f} | "
                                f"Hybrid: {chunk.hybrid_score:.3f} | "
                                f"Rerank: {chunk.rerank_score:.3f}*"
                            )
                            st.info(chunk.content)
            except Exception as exc:
                answer = f"Request failed: {exc}"
                sources = []
                st.error(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )

with st.sidebar:
    st.header("🔥 Most Asked")
    for item in get_top_questions(5):
        st.caption(f"{item['question'][:50]} — {item['count']}×")
