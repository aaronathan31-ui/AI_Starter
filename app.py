"""DocuMind AI: research chat and local-model evaluation dashboard."""

import hashlib
import os
from time import perf_counter
from uuid import uuid4

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from src.pipeline import SearchIndex, extract_pdf
from src.answer import MODELS, answer_with_sources
from src.evaluation import (
    BENCHMARK_DOCS,
    make_cases,
    evaluate_case,
    summarize,
    timed_answer
)


load_dotenv()

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 DocuMind AI")

st.caption(
    "Search, compare and evaluate PDF answers using local AI."
)


# Load the embedding model.
@st.cache_resource
def get_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


# Display retrieved source passages.
def show_sources(hits):

    for i, (chunk, score) in enumerate(hits, 1):

        st.markdown(
            f"**[S{i}] {chunk.source} - page {chunk.page}** "
            f"(similarity {score:.2f})"
        )

        st.write(chunk.text)


# Evaluation dashboard.
def render_dashboard(index):

    st.header("Model evaluation dashboard")

    st.caption(
        "Six controlled questions per model. "
        "The same retrieved passages are reused for both models."
    )

    if not all(
        name in index.documents
        for name in BENCHMARK_DOCS
    ):
        st.info(
            "Upload the original DocuMind_Test_A.pdf "
            "and DocuMind_Test_B.pdf to enable the benchmark."
        )
        return

    st.write(
        "Run the benchmark with the original synthetic test PDFs. "
        "Results are stored for this session only."
    )

    st.caption(
        "Generation time includes any model-loading time. "
        "Retrieval is measured separately in research chat."
    )

    if st.button(
        "Run benchmark: both models",
        type="primary"
    ):

        cases = make_cases(index)
        rows = []

        progress = st.progress(0.0)

        total = len(MODELS) * len(cases)

        with st.spinner("Evaluating local models..."):

            for model in MODELS:

                for case in cases:

                    rows.append(
                        evaluate_case(
                            case,
                            model,
                            answer_with_sources
                        )
                    )

                    progress.progress(
                        len(rows) / total
                    )

        st.session_state["benchmark_rows"] = rows
        st.session_state["benchmark_id"] = uuid4().hex

        st.success(
            "Benchmark finished. Review the generated answers below."
        )

    rows = st.session_state.get("benchmark_rows", [])

    if not rows:
        return

    # Manual answer grading.
    st.subheader("Review and score the answers")

    st.caption(
        "Pass correctness only if all essential facts are correct, "
        "or if a missing-information question is correctly refused. "
        "For citation support, pass only if all important claims "
        "have valid citations that support them."
    )

    run_id = st.session_state["benchmark_id"]

    grades = ["Unreviewed", "Pass", "Fail"]

    for row in rows:

        key = f"{run_id}_{row['model']}_{row['id']}"

        with st.expander(
            f"{row['model']} | {row['id']} | "
            f"{row['seconds']:.2f} s | {row['status']}"
        ):

            st.write("Question:", row["question"])

            st.write("Reference:", row["reference"])

            st.markdown("**Generated answer**")

            st.markdown(row["answer"])

            st.write(
                "Citation markers:",
                row["marker_check"]
            )

            show_sources(row["hits"])

            if row["status"] == "OK":

                row["correctness"] = st.selectbox(
                    "Answer correctness",
                    grades,
                    index=grades.index(
                        row["correctness"]
                    ),
                    key=key + "_answer"
                )

                if row["answerable"]:

                    row["citation_support"] = st.selectbox(
                        "Citation support",
                        grades,
                        index=grades.index(
                            row["citation_support"]
                        ),
                        key=key + "_citation"
                    )

            else:

                st.warning(
                    "Generation error; excluded from "
                    "manual accuracy rates."
                )

    # Display measured results.
    st.subheader("Measured model comparison")

    summary = pd.DataFrame([
        summarize(rows, model)
        for model in MODELS
    ])

    st.dataframe(
        summary,
        hide_index=True
    )

    st.caption(
        "Accuracy and citation support use reviewed answers only. "
        "Missing-information questions are excluded from citation rates. "
        "Valid markers check IDs only, not factual support. "
        "Page recall measures expected evidence pages retrieved, "
        "not answer accuracy."
    )

    # Response time chart.
    st.markdown(
        "**Average generation time (seconds)**"
    )

    latency = summary.set_index("Model")[
        ["Avg generation (s)"]
    ].astype(float)

    if latency.notna().any().any():
        st.bar_chart(latency)

    # Accuracy chart.
    st.markdown(
        "**Manually reviewed accuracy and citation support (%)**"
    )

    accuracy = summary.set_index("Model")[
        [
            "Answer accuracy %",
            "Citation support %"
        ]
    ].astype(float)

    if accuracy.notna().any().any():

        st.markdown("**Answer accuracy (%)**")
        st.bar_chart(accuracy[["Answer accuracy %"]])

        st.markdown("**Citation support (%)**")
        st.bar_chart(accuracy[["Citation support %"]])

    else:

        st.info(
            "Grade answers to populate the accuracy chart."
        )

    # Export benchmark data.
    export = []

    for row in rows:

        record = {
            k: v
            for k, v in row.items()
            if k != "hits"
        }

        record["run_id"] = run_id

        record["sources"] = "\n\n".join(
            f"[S{i}] {c.source}, page {c.page}: {c.text}"
            for i, (c, _) in enumerate(row["hits"], 1)
        )

        export.append(record)

    st.download_button(
        "Download benchmark results (CSV)",
        pd.DataFrame(export).to_csv(
            index=False
        ).encode("utf-8"),
        "documind_benchmark.csv",
        "text/csv"
    )


# Sidebar: file upload and AI settings.
with st.sidebar:

    st.header("Your documents")

    uploads = st.file_uploader(
        "Upload text-based PDFs",
        type="pdf",
        accept_multiple_files=True
    )

    st.caption(
        "Scanned PDFs need OCR. "
        "Files are processed in memory."
    )

    st.subheader("AI model settings")

    default = os.getenv(
        "OLLAMA_MODEL",
        "gemma3:4b"
    )

    model = st.selectbox(
        "Local AI model",
        MODELS,
        index=MODELS.index(default)
        if default in MODELS
        else 1
    )

    workspace = st.radio(
        "Workspace",
        [
            "Research chat",
            "Evaluation dashboard"
        ]
    )


# Stop if no PDFs are uploaded.
if not uploads:

    for key in (
        "signature",
        "index",
        "messages",
        "upload_errors",
        "selected_docs",
        "benchmark_rows",
        "benchmark_id"
    ):

        st.session_state.pop(key, None)

    st.info("Upload one or more PDFs to begin.")

    st.stop()


# Detect changes to uploaded documents.
signature = tuple(
    (
        f.name,
        hashlib.sha256(f.getvalue()).hexdigest()
    )
    for f in uploads
)


# Build the search index.
if st.session_state.get("signature") != signature:

    all_chunks = []
    errors = []
    used_names = set()

    for f in uploads:

        if f.name in used_names:

            errors.append(
                f"{f.name}: Duplicate filename. "
                "Rename and upload again."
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

        st.error(
            "No searchable text found in these PDFs."
        )

        st.stop()

    with st.spinner("Indexing documents..."):

        st.session_state["index"] = SearchIndex(
            all_chunks,
            get_model()
        )

    st.session_state.update(
        signature=signature,
        messages=[],
        upload_errors=errors
    )

    for key in (
        "selected_docs",
        "benchmark_rows",
        "benchmark_id"
    ):

        st.session_state.pop(key, None)


index = st.session_state["index"]

for error in st.session_state.get("upload_errors", []):

    st.warning(error)


# Sidebar: research mode.
with st.sidebar:

    st.subheader("Research mode")

    mode = st.radio(
        "Choose a mode",
        [
            "Ask PDFs",
            "Compare PDFs"
        ]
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
            1,
            3,
            2
        )

    else:

        top_k = st.slider(
            "Sources per answer",
            1,
            6,
            3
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


# Show indexing status.
st.success(
    f"Indexed {len(index.chunks)} chunks "
    f"from {len(index.documents)} PDF(s)."
)


# Open evaluation dashboard when selected.
if workspace == "Evaluation dashboard":

    render_dashboard(index)

    st.stop()


# Check whether comparison mode is ready.
ready = (
    mode != "Compare PDFs"
    or 2 <= len(selected) <= 3
)

if not ready:

    st.info(
        "Select two or three indexed PDFs to compare."
    )


# Display previous chat messages.
for message in st.session_state.get("messages", []):

    with st.chat_message(message["role"]):

        st.markdown(message["text"])

        if "model" in message:

            st.caption(
                f"{message['model']} | "
                f"Retrieval: {message['retrieval_seconds']:.2f}s | "
                f"Generation: {message['seconds']:.2f}s | "
                f"Total: {message['total_seconds']:.2f}s"
            )

        if message.get("hits"):

            with st.expander(
                "Sources and relevant excerpts"
            ):

                show_sources(message["hits"])


# Accept a new question.
question = st.chat_input(
    "Ask a question about your PDFs",
    disabled=not ready
)


if question and ready:

    st.session_state["messages"].append({
        "role": "user",
        "text": question
    })

    start = perf_counter()

    with st.spinner(
        "Searching and generating an answer..."
    ):

        # Multi-document comparison.
        if mode == "Compare PDFs":

            hits = index.compare(
                question,
                selected,
                per_document
            )

            model_question = (
                f"{question}\n\nCompare only these documents: "
                + ", ".join(selected)
                + ". Explain each separately, "
                  "then give relevant similarities or differences. "
                  "Cite each claim. If a document lacks evidence, "
                  "say so. Keep it concise."
            )

        # Regular PDF search.
        else:

            hits = index.search(
                question,
                top_k=top_k
            )

            model_question = question

        retrieval_seconds = perf_counter() - start

        answer, seconds, status = timed_answer(
            answer_with_sources,
            model_question,
            hits,
            model
        )

        total_seconds = perf_counter() - start

    # Store the answer and performance information.
    st.session_state["messages"].append({
        "role": "assistant",
        "text": answer,
        "hits": hits,
        "model": model,
        "seconds": seconds,
        "retrieval_seconds": retrieval_seconds,
        "total_seconds": total_seconds,
        "status": status,
    })

    st.rerun()