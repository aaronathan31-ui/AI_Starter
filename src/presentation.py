"""Presentation helpers for source displays, reports and saved benchmarks."""

from html import escape
from pathlib import Path

import pandas as pd

from src.evaluation import citation_markers


def source_rows(answer, hits):
    """Preserve citation IDs and identify referenced passages."""

    cited = citation_markers(answer)

    return [
        dict(
            id=f"S{i}",
            source=c.source,
            page=c.page,
            text=c.text,
            score=float(score),
            cited=i in cited
        )
        for i, (c, score) in enumerate(hits, 1)
    ]


def research_report(message):
    """Generate a Markdown research report."""

    lines = [
        "# DocuMind AI | Research report",
        "",
        f"Model: {message['model']}",
        f"Mode: {message.get('mode', 'Research chat')}",
        f"Generation status: {message.get('status', 'Unknown')}",
        f"Retrieval: {message['retrieval_seconds']:.3f} s",
        f"Generation: {message['seconds']:.3f} s",
        f"Total: {message['total_seconds']:.3f} s",
        "",
        "## Question",
        "",
        message.get("question", ""),
        "",
        "## Generated answer",
        "",
        message["text"],
        "",
        "## Evidence",
        "",
        "Citation markers are model-generated and require verification. "
        "Similarity scores are not confidence probabilities.",
        ""
    ]

    for row in source_rows(
        message["text"],
        message.get("hits", [])
    ):

        label = (
            "Referenced in answer"
            if row["cited"]
            else "Retrieved only"
        )

        lines += [
            f"### [{row['id']}] {row['source']} — page {row['page']}",
            f"{label} | Similarity: {row['score']:.3f}",
            "",
            row["text"],
            ""
        ]

    return "\n".join(lines)


def printable_report(message):
    """Create a printable HTML report with escaped content."""

    body = escape(research_report(message))

    return (
        '<!doctype html><html lang="en"><head>'
        '<meta charset="utf-8">'
        '<title>DocuMind AI Research Report</title>'
        '<style>'
        'body{max-width:850px;margin:48px auto;padding:0 24px;'
        'font:16px/1.65 system-ui,sans-serif;'
        'color:#182536;background:white}'
        'h1{color:#116b64;border-bottom:2px solid #159a89;'
        'padding-bottom:12px}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}'
        '@media print{body{margin:0;padding:0;max-width:none}}'
        '</style></head><body>'
        '<h1>DocuMind AI</h1>'
        f'<pre>{body}</pre>'
        '</body></html>'
    )


SUMMARY_COLUMNS = {
    "method",
    "k",
    "category",
    "questions",
    "page_recall_pct",
    "hit_rate_pct",
    "avg_top5_query_ms"
}


def saved_runs(results_dir):
    """Locate completed retrieval benchmark runs."""

    return sorted(
        (
            p for p in Path(results_dir).glob("retrieval_v2_*")
            if p.is_dir() and (p / "summary.csv").is_file()
        ),
        reverse=True
    )


def load_retrieval_summary(path):
    """Read and validate an existing retrieval summary."""

    df = pd.read_csv(path)

    if not SUMMARY_COLUMNS <= set(df.columns) or df.empty:
        raise ValueError(
            "Unexpected or empty retrieval summary CSV."
        )

    df = df.copy()

    for col in [
        "k",
        "questions",
        "page_recall_pct",
        "hit_rate_pct",
        "avg_top5_query_ms"
    ]:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    if df[list(SUMMARY_COLUMNS)].isna().any().any():
        raise ValueError("Summary contains missing values.")

    for col in ["page_recall_pct", "hit_rate_pct"]:

        if not df[col].between(0, 100).all():
            raise ValueError(
                "Percentages must be between 0 and 100."
            )

    if (
        (df["avg_top5_query_ms"] < 0).any()
        or (df["k"] <= 0).any()
        or (df["questions"] <= 0).any()
    ):
        raise ValueError("Invalid latency or count.")

    if df.duplicated(
        ["method", "k", "category"]
    ).any():
        raise ValueError("Duplicate benchmark summary rows.")

    return df.sort_values(["method", "k"])
