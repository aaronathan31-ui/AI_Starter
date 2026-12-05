from pathlib import Path

import pytest

from src.pipeline import Chunk

from src.presentation import (
    source_rows,
    research_report,
    printable_report,
    saved_runs,
    load_retrieval_summary
)


def example():

    return dict(
        model="gemma3:4b",
        mode="Ask PDFs",
        question="Question <script>",
        text="Answer [S2].",
        status="OK",
        retrieval_seconds=0.1,
        seconds=1.0,
        total_seconds=1.1,
        hits=[
            (
                Chunk("a.pdf", 1, "one"),
                0.7
            ),
            (
                Chunk(
                    "b.pdf",
                    2,
                    "<script>alert(1)</script>"
                ),
                0.5
            )
        ]
    )


def test_source_labels_preserve_ids():

    msg = example()

    rows = source_rows(
        msg["text"],
        msg["hits"]
    )

    assert [
        (r["id"], r["cited"])
        for r in rows
    ] == [
        ("S1", False),
        ("S2", True)
    ]


def test_research_report_contains_evidence():

    report = research_report(example())

    assert "Answer [S2]." in report

    assert "[S2] b.pdf" in report

    assert "Retrieved only" in report

    assert "Referenced in answer" in report


def test_printable_report_escapes_input():

    report = printable_report(example())

    assert "<script>" not in report

    assert "&lt;script&gt;" in report


def test_saved_benchmark_summary(tmp_path):

    run = tmp_path / "retrieval_v2_20261205"

    run.mkdir()

    path = run / "summary.csv"

    header = (
        "method,k,category,questions,"
        "page_recall_pct,hit_rate_pct,"
        "avg_top5_query_ms\n"
    )

    path.write_text(
        header
        + "Semantic,5,all_answerable,26,98.08,100,13.543\n"
    )

    assert saved_runs(tmp_path) == [run]

    assert (
        load_retrieval_summary(path)
        .iloc[0]["page_recall_pct"]
        == 98.08
    )

    path.write_text(
        header
        + "Semantic,5,all_answerable,26,120,100,13.543\n"
    )

    with pytest.raises(ValueError):

        load_retrieval_summary(path)
