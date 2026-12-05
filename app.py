"""Run with: python -m streamlit run app.py"""

import hashlib

import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from src.pipeline import SearchIndex, extract_pdf
from src.answer import answer_with_sources


load_dotenv()

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 DocuMind AI")
st.caption(
    "Search and compare PDFs with traceable source passages."
)


# Load the embedding model.
@st.cache_resource
def get_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


# PDF upload sidebar.
with st.sidebar:
    st.header("Your documents")

    uploads = st.file_uploader(
        "Upload text-based PDFs",
        type="pdf",
        accept_multiple_files=True
    )

    st.caption(
        "Scanned or image-only PDFs need OCR (not included)."
    )

    st.caption(
        "Files are processed in memory during this session."
    )


# Check whether documents have been uploaded.
if not uploads:
    for key in (
        "signature",
        "index",
        "messages",
        "upload_errors",
        "selected_docs"
    ):
        st.session_state.pop(key, None)

    st.info("Upload one or more PDFs to begin.")
    st.stop()


# Detect changes to uploaded documents.
signature = tuple(
    (f.name, hashlib.sha256(f.getvalue()).hexdigest())
    for f in uploads
)


# Extract and index documents.
if st.session_state.get("signature") != signature:

    all_chunks = []
    errors = []
    used_names = set()

    for f in uploads:

        if f.name in used_names:
            errors.append(
                f"{f.name}: Duplicate filename; "
                "rename it and upload again."
            )
            continue

        used_names.add(f.name)

        if len(f.getvalue()) > 15 * 1024 * 1024:
            errors.append(
                f"{f.name}: Larger than 15 MB; skipped."
            )
            continue

        try:
            chunks = extract_pdf(
                f.getvalue(),
                f.name
            )

            if chunks:
                all_chunks.extend(chunks)
            else:
                errors.append(
                    f"{f.name}: No searchable text found."
                )

        except Exception as exc:
            errors.append(f"{f.name}: {exc}")

    if not all_chunks:
        for error in errors:
            st.warning(error)

        st.error("No searchable text found in these PDFs.")
        st.stop()

    with st.spinner("Indexing your documents..."):
        st.session_state["index"] = SearchIndex(
            all_chunks,
            get_model()
        )

    st.session_state["signature"] = signature
    st.session_state["messages"] = []
    st.session_state["upload_errors"] = errors

    st.session_state.pop("selected_docs", None)


index = st.session_state["index"]

for error in st.session_state.get("upload_errors", []):
    st.warning(error)


# Research mode and document selection.
with st.sidebar:

    st.subheader("Research mode")

    mode = st.radio(
        "Choose a mode",
        ["Ask PDFs", "Compare PDFs"]
    )

    if mode == "Compare PDFs":

        selected = st.multiselect(
            "Select 2 or 3 documents",
            index.documents,
            default=index.documents[:2],
            key="selected_docs"
        )

        per_document = st.slider(
            "Sources per document",
            min_value=1,
            max_value=3,
            value=2
        )

    else:

        top_k = st.slider(
            "Sources per answer",
            min_value=1,
            max_value=6,
            value=3
        )

    st.subheader("Indexed documents")

    for name in index.documents:

        count = sum(
            c.source == name
            for c in index.chunks
        )

        st.write(f"{name} ({count} chunks)")

    if st.button("Clear chat"):
        st.session_state["messages"] = []


# Display indexing status.
st.success(
    f"Indexed {len(index.chunks)} chunks from "
    f"{len(index.documents)} PDF(s)."
)


# Validate comparison mode.
ready = True

if mode == "Compare PDFs":

    ready = 2 <= len(selected) <= 3

    if not ready:
        st.info(
            "Select two or three indexed PDFs to compare."
        )


# Display previous messages and citations.
for message in st.session_state.get("messages", []):

    with st.chat_message(message["role"]):

        st.markdown(message["text"])

        if message.get("hits"):

            with st.expander(
                "Sources and relevant excerpts"
            ):

                for i, (chunk, score) in enumerate(
                    message["hits"], 1
                ):

                    st.markdown(
                        f"**[S{i}] {chunk.source} - "
                        f"page {chunk.page}** "
                        f"(similarity {score:.2f})"
                    )

                    st.write(chunk.text)


# Accept the user's question.
question = st.chat_input(
    "Ask a question about your PDFs",
    disabled=not ready
)


if question and ready:

    st.session_state["messages"].append({
        "role": "user",
        "text": question
    })

    with st.spinner(
        "Searching documents and generating an answer..."
    ):

        # Balanced multi-document retrieval.
        if mode == "Compare PDFs":

            hits = index.compare(
                question,
                selected,
                per_document
            )

            model_question = (
                f"{question}\n\nCompare only these documents: "
                + ", ".join(selected)
                + ". Explain each document separately, "
                  "then give relevant similarities or differences. "
                  "Cite the correct source after each claim. "
                  "If a document lacks evidence, say so. "
                  "Keep the answer concise and focused."
            )

        # Regular semantic search.
        else:

            hits = index.search(
                question,
                top_k=top_k
            )

            model_question = question

        # Generate an answer using Ollama.
        try:

            answer = answer_with_sources(
                model_question,
                hits
            )

            if not isinstance(answer, str) or not answer.strip():
                answer = (
                    "No answer was generated. "
                    "Please try again."
                )

        except Exception as exc:

            answer = (
                f"Answer generation failed "
                f"({type(exc).__name__}). "
                "Check that Ollama is running "
                "and your model is installed."
            )

    # Save the answer and its sources.
    st.session_state["messages"].append({
        "role": "assistant",
        "text": answer,
        "hits": hits
    })

    st.rerun()