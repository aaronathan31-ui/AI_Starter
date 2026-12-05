from src.pipeline import Chunk

from src.evaluation import (
    A,
    B,
    citation_markers,
    marker_check,
    page_recall,
    pass_rate,
    timed_answer,
    evaluate_case,
    summarize,
)


HITS = [
    (Chunk(A, 1, "naive facts"), 0.9),
    (Chunk(B, 1, "standard facts"), 0.8)
]


def test_grouped_citations():

    assert citation_markers(
        "Facts [S1, S2] and [S2]."
    ) == {1, 2}

    assert marker_check(
        "Facts [S1, S2].",
        HITS
    ) == "Valid"


def test_missing_and_invalid_citations():

    assert marker_check(
        "No citations",
        HITS
    ) == "Missing"

    assert marker_check(
        "Facts [S3]",
        HITS
    ) == "Invalid"

    assert marker_check(
        "Facts [S0]",
        HITS
    ) == "Invalid"


def test_page_recall():

    assert page_recall(
        HITS,
        [(A, 1), (B, 1)]
    ) == 1.0

    assert page_recall(
        HITS[:1],
        [(A, 1), (B, 1)]
    ) == 0.5

    assert page_recall(
        HITS,
        []
    ) is None


def test_unreviewed_excluded():

    assert pass_rate(
        ["Pass", "Fail", "Unreviewed"]
    ) == (0.5, 2)

    assert pass_rate(
        ["Unreviewed"]
    ) == (None, 0)


def test_timed_answer_error():

    def broken(question, hits, model):
        raise RuntimeError("test error")

    answer, seconds, status = timed_answer(
        broken,
        "question",
        HITS,
        "gemma3:1b"
    )

    assert status == "Error"
    assert seconds >= 0
    assert "RuntimeError" in answer


def test_evaluation_summary():

    def fake(question, hits, model):

        assert model == "gemma3:4b"

        return "A fact [S1]."

    case = (
        "Q1",
        "question",
        "reference",
        [(A, 1)],
        HITS
    )

    row = evaluate_case(
        case,
        "gemma3:4b",
        fake
    )

    assert row["status"] == "OK"
    assert row["seconds"] >= 0

    assert summarize(
        [row],
        "gemma3:4b"
    )["Answer accuracy %"] is None

    row["correctness"] = "Pass"
    row["citation_support"] = "Fail"

    summary = summarize(
        [row],
        "gemma3:4b"
    )

    assert summary["Answer accuracy %"] == 100
    assert summary["Citation support %"] == 0
    assert summary["Valid markers %"] == 100