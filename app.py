"""DocuMind AI — research workspace and evaluation dashboards."""

import hashlib
import os

from pathlib import Path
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
    timed_answer,
    marker_check
)

from src.presentation import (
    source_rows,
    research_report,
    printable_report,
    saved_runs,
    load_retrieval_summary
)


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "eval" / "results"

load_dotenv(ROOT / ".env")

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)


# --------------------------------------------------
# SHARED UI COMPONENTS
# --------------------------------------------------

@st.cache_resource
def get_model():

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


def heading(title, subtitle):

    st.caption("DOCUMIND AI  /  LOCAL RESEARCH WORKSPACE")
    st.title(title)
    st.caption(subtitle)
    st.divider()


def metrics(items):

    for col, (label, value) in zip(
        st.columns(len(items)),
        items
    ):

        with col:
            with st.container(border=True):
                st.metric(label, value)


def show_sources(answer, hits):

    rows = source_rows(answer, hits)

    if not rows:

        st.caption("No source passages retrieved.")
        return

    referenced = sum(r["cited"] for r in rows)

    st.caption(
        f"{referenced} of {len(rows)} retrieved passages "
        "referenced by the model. "
        "References are not verified claims."
    )

    for row in rows:

        label = (
            "Referenced"
            if row["cited"]
            else "Retrieved only"
        )

        with st.expander(
            f"[{row['id']}] {row['source']} · "
            f"page {row['page']} · {label}"
        ):

            st.caption(
                f"Similarity: {row['score']:.3f} "
                "(not a confidence probability)"
            )

            st.text(row["text"])


def percent_chart(
    df,
    x,
    y,
    color=None,
    line=False,
    height=250
):
    """Percentage charts with a fixed 0-100 scale."""

    enc = {
        "x": {
            "field": x,
            "type": (
                "ordinal" if x == "k"
                else "nominal"
            ),
            "title": (
                "Top K passages" if x == "k"
                else "Model"
            )
        },
        "y": {
            "field": y,
            "type": "quantitative",
            "title": y,
            "scale": {
                "domain": [0, 100]
            }
        },
        "tooltip": [
            {"field": x},
            {
                "field": y,
                "type": "quantitative",
                "format": ".2f"
            }
        ]
    }

    if color:

        enc["color"] = {
            "field": color,
            "type": "nominal"
        }

        enc["tooltip"].insert(
            0,
            {"field": color}
        )

    st.vega_lite_chart(
        df,
        {
            "mark": (
                {
                    "type": "line",
                    "point": True
                }
                if line
                else {"type": "bar"}
            ),
            "encoding": enc,
            "height": height
        },
        use_container_width=True
    )


# --------------------------------------------------
# RETRIEVAL ANALYTICS WORKSPACE
# --------------------------------------------------

def render_retrieval():

    heading(
        "Retrieval analytics",
        "Saved TF-IDF versus semantic search experiments. "
        "No model calls required."
    )

    runs = saved_runs(RESULTS)

    if not runs:

        st.info(
            "Run the expanded benchmark from your "
            "project terminal to create results."
        )

        st.code(
            "python -m eval.run_retrieval_benchmark",
            language="powershell"
        )

        return

    run = st.selectbox(
        "Saved benchmark run",
        runs,
        format_func=lambda p: p.name
    )

    try:

        df = load_retrieval_summary(
            run / "summary.csv"
        )

    except (OSError, ValueError) as exc:

        st.error(f"Unable to read summary: {exc}")
        return

    categories = list(
        dict.fromkeys(df["category"])
    )

    labels = {
        "all_answerable": "All answerable",
        "single": "Single-document",
        "cross": "Cross-document"
    }

    category = st.selectbox(
        "Question category",
        categories,
        index=(
            categories.index("all_answerable")
            if "all_answerable" in categories
            else 0
        ),
        format_func=lambda c: labels.get(c, c)
    )

    view = df[
        df["category"] == category
    ].copy()

    top = view[
        view["k"] == view["k"].max()
    ]

    metrics([
        (
            "Retrieval methods",
            view["method"].nunique()
        ),
        (
            "Questions in category",
            int(view["questions"].max())
        ),
        (
            "Best recall at largest K",
            f"{top['page_recall_pct'].max():.2f}%"
        )
    ])

    st.caption(
        "Metrics exclude unanswerable questions. "
        "Page recall measures expected evidence pages, "
        "not answer accuracy."
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Page recall by K")

        percent_chart(
            view,
            "k",
            "page_recall_pct",
            "method",
            line=True
        )

    with right:

        st.subheader("Page hit rate by K")

        percent_chart(
            view,
            "k",
            "hit_rate_pct",
            "method",
            line=True
        )

    st.subheader(
        "Average top-5 search latency (ms)"
    )

    latency = view[
        view["k"] == 5
    ]

    if latency.empty:

        st.info(
            "This run has no top-5 row."
        )

    else:

        st.bar_chart(
            latency.set_index("method")[
                ["avg_top5_query_ms"]
            ]
        )

    st.caption(
        "Lower is better. The original script times "
        "one top-5 query and reuses that measurement "
        "at each K."
    )

    st.dataframe(
        view,
        hide_index=True,
        use_container_width=True
    )

    a, b = st.columns(2)

    a.download_button(
        "Download full summary CSV",
        (run / "summary.csv").read_bytes(),
        "summary.csv",
        "text/csv"
    )

    if (run / "details.csv").is_file():

        b.download_button(
            "Download question details CSV",
            (run / "details.csv").read_bytes(),
            "details.csv",
            "text/csv"
        )


# --------------------------------------------------
# MODEL EVALUATION WORKSPACE
# --------------------------------------------------

def render_evaluation(index):

    heading(
        "Model evaluation",
        "Compare Gemma models under the same "
        "retrieval and generation settings."
    )

    if not all(
        name in index.documents
        for name in BENCHMARK_DOCS
    ):

        st.info(
            "Upload the original DocuMind_Test_A.pdf "
            "and DocuMind_Test_B.pdf to enable this "
            "six-question benchmark."
        )

        return

    st.caption(
        "Six questions per model. Timing includes possible "
        "model loading. Export results before changing "
        "uploads or restarting."
    )

    if st.button(
        "Run benchmark: both models",
        type="primary"
    ):

        cases = make_cases(index)
        rows = []

        progress = st.progress(0.0)

        with st.spinner(
            "Evaluating local models..."
        ):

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
                        len(rows) /
                        (len(MODELS) * len(cases))
                    )

        st.session_state["benchmark_rows"] = rows

        st.session_state["benchmark_id"] = (
            uuid4().hex
        )

    rows = st.session_state.get(
        "benchmark_rows",
        []
    )

    if not rows:
        return

    run_id = st.session_state["benchmark_id"]

    st.subheader("Review answers")

    st.caption(
        "Pass only if all essential facts are correct. "
        "Citation support requires valid references "
        "that substantiate the claims."
    )

    grades = [
        "Unreviewed",
        "Pass",
        "Fail"
    ]

    for row in rows:

        key = (
            f"{run_id}_{row['model']}_{row['id']}"
        )

        with st.expander(
            f"{row['model']} · {row['id']} · "
            f"{row['seconds']:.2f}s · {row['status']}"
        ):

            st.write(
                "Question:",
                row["question"]
            )

            st.write(
                "Reference:",
                row["reference"]
            )

            st.markdown(row["answer"])

            st.caption(
                f"Citation marker check: "
                f"{row['marker_check']}"
            )

            for s in source_rows(
                row["answer"],
                row["hits"]
            ):

                st.text(
                    f"[{s['id']}] {s['source']} · "
                    f"page {s['page']}\n{s['text']}"
                )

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

                    row["citation_support"] = (
                        st.selectbox(
                            "Citation support",
                            grades,
                            index=grades.index(
                                row["citation_support"]
                            ),
                            key=key + "_citation"
                        )
                    )

            else:

                st.warning(
                    "Generation failed; excluded from "
                    "reviewed accuracy rates."
                )

    summary = pd.DataFrame([
        summarize(rows, model)
        for model in MODELS
    ])

    st.subheader("Measured results")

    metrics([
        (
            "Total responses",
            len(rows)
        ),
        (
            "Generation errors",
            int(summary["Errors"].sum())
        ),
        (
            "Answers reviewed",
            f"{int(summary['Answers reviewed'].sum())}"
            f"/{len(rows)}"
        )
    ])

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Accuracy uses reviewed successful answers. "
        "Citation support uses reviewed answerable "
        "questions only. Valid markers do not establish "
        "factual support."
    )

    a, b = st.columns(2)

    for col, field in [
        (a, "Answer accuracy %"),
        (b, "Citation support %")
    ]:

        with col:

            st.markdown(f"**{field}**")

            if summary[field].notna().any():

                percent_chart(
                    summary,
                    "Model",
                    field
                )

            else:

                st.info(
                    "Review answers to populate this chart."
                )

    st.markdown(
        "**Average generation time (seconds)**"
    )

    if summary["Avg generation (s)"].notna().any():

        st.bar_chart(
            summary.set_index("Model")[
                ["Avg generation (s)"]
            ].astype(float)
        )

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


# --------------------------------------------------
# DOCUMENT PROCESSING
# --------------------------------------------------

def clear_document_state():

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


def build_index(uploads):

    signature = tuple(
        (
            f.name,
            hashlib.sha256(
                f.getvalue()
            ).hexdigest()
        )
        for f in uploads
    )

    if st.session_state.get("signature") == signature:

        return st.session_state["index"]

    chunks = []
    errors = []
    names = set()

    for file in uploads:

        if file.name in names:

            errors.append(
                f"{file.name}: Duplicate filename; "
                "rename and upload again."
            )

            continue

        names.add(file.name)

        raw = file.getvalue()

        if len(raw) > 15 * 1024 * 1024:

            errors.append(
                f"{file.name}: Larger than 15 MB; skipped."
            )

            continue

        try:

            extracted = extract_pdf(
                raw,
                file.name
            )

            chunks.extend(extracted)

            if not extracted:

                errors.append(
                    f"{file.name}: No searchable text found."
                )

        except Exception as exc:

            errors.append(
                f"{file.name}: {exc}"
            )

    if not chunks:

        clear_document_state()

        for error in errors:

            st.warning(error)

        st.error(
            "No searchable text found in these PDFs."
        )

        st.stop()

    with st.spinner(
        "Indexing documents..."
    ):

        index = SearchIndex(
            chunks,
            get_model()
        )

    clear_document_state()

    st.session_state.update(
        signature=signature,
        index=index,
        messages=[],
        upload_errors=errors
    )

    return index


# --------------------------------------------------
# MAIN SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("DocuMind AI")

    st.caption(
        "LOCAL MODEL · RESEARCH TOOLS"
    )

    workspace = st.radio(
        "Workspace",
        [
            "Research chat",
            "Model evaluation",
            "Retrieval analytics"
        ]
    )

    st.divider()

    uploads = st.file_uploader(
        "Upload text-based PDFs",
        type="pdf",
        accept_multiple_files=True,
        key="pdf_uploads"
    )

    st.caption(
        "Text PDFs only · 15 MB per file · "
        "processed in memory"
    )

    default = os.getenv(
        "OLLAMA_MODEL",
        "gemma3:4b"
    )

    model = st.selectbox(
        "Local AI model",
        MODELS,
        index=(
            MODELS.index(default)
            if default in MODELS
            else 1
        )
    )

    st.caption(
        "Model selection applies to research chat. "
        "Evaluation runs both models."
    )


if not uploads:

    clear_document_state()


# Retrieval analytics does not require PDF uploads.
if workspace == "Retrieval analytics":

    render_retrieval()

    st.stop()


if workspace == "Research chat":

    heading(
        "Research assistant",
        "Ask questions, compare documents and export "
        "a traceable research report."
    )


if not uploads:

    if workspace == "Model evaluation":

        heading(
            "Model evaluation",
            "Compare the two local models using "
            "controlled questions."
        )

    st.info(
        "Upload one or more text PDFs "
        "using the sidebar to begin."
    )

    st.stop()


index = build_index(uploads)


for error in st.session_state.get(
    "upload_errors",
    []
):

    st.warning(error)


if workspace == "Model evaluation":

    render_evaluation(index)

    st.stop()


# --------------------------------------------------
# RESEARCH MODE SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.divider()

    mode = st.radio(
        "Research mode",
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

        st.text(
            f"{name} · {count} chunks"
        )

    if st.button("Clear chat"):

        st.session_state["messages"] = []


# --------------------------------------------------
# RESEARCH CHAT INTERFACE
# --------------------------------------------------

metrics([
    (
        "Indexed PDFs",
        len(index.documents)
    ),
    (
        "Searchable chunks",
        len(index.chunks)
    ),
    (
        "Active model",
        model
    )
])


ready = (
    mode != "Compare PDFs"
    or 2 <= len(selected) <= 3
)


if not ready:

    st.info(
        "Select two or three indexed PDFs to compare."
    )


if not st.session_state["messages"]:

    st.caption(
        "Try asking for a summary, a specific fact, "
        "or a comparison with citations."
    )


# Display chat history.
for i, message in enumerate(
    st.session_state["messages"]
):

    with st.chat_message(message["role"]):

        st.markdown(message["text"])

        if message["role"] == "assistant":

            st.caption(
                f"{message['model']} · "
                f"Retrieval {message['retrieval_seconds']:.2f}s · "
                f"Generation {message['seconds']:.2f}s · "
                f"Total {message['total_seconds']:.2f}s"
            )

            if message["status"] == "OK":

                citation_status = marker_check(
                    message["text"],
                    message["hits"]
                )

                st.caption(
                    f"Citation IDs: {citation_status} · "
                    "Check evidence for factual support."
                )

            show_sources(
                message["text"],
                message["hits"]
            )

            if message["status"] == "OK":

                a, b = st.columns(2)

                a.download_button(
                    "Research report (.md)",
                    research_report(message),
                    f"documind_report_{i}.md",
                    "text/markdown",
                    key=f"md_{i}"
                )

                b.download_button(
                    "Printable report (.html)",
                    printable_report(message),
                    f"documind_report_{i}.html",
                    "text/html",
                    key=f"html_{i}"
                )


# Accept a new question.
question = st.chat_input(
    "Ask about your documents…",
    disabled=not ready
)


if question and ready:

    st.session_state["messages"].append({
        "role": "user",
        "text": question
    })

    start = perf_counter()

    with st.spinner(
        "Retrieving evidence and generating an answer…"
    ):

        if mode == "Compare PDFs":

            hits = index.compare(
                question,
                selected,
                per_document
            )

            model_question = (
                f"{question}\n\nCompare only these documents: "
                + ", ".join(selected)
                + ". Explain each separately, then give "
                  "relevant similarities or differences. "
                  "Cite each claim. If a document lacks "
                  "evidence, say so. Keep it concise."
            )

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

        total = perf_counter() - start

    st.session_state["messages"].append(
        dict(
            role="assistant",
            text=answer,
            question=question,
            mode=mode,
            hits=hits,
            model=model,
            seconds=seconds,
            retrieval_seconds=retrieval_seconds,
            total_seconds=total,
            status=status
        )
    )

    st.rerun()
