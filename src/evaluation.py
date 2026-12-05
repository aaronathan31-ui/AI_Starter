"""Repeatable benchmark and transparent scoring helpers."""

import re
from time import perf_counter

A = "DocuMind_Test_A.pdf"
B = "DocuMind_Test_B.pdf"

BENCHMARK_DOCS = (A, B)


# ID, question, reference answer, expected source pages.
QUESTIONS = [
    (
        "Q1",
        "What is the worst-case runtime of naive buildHeap? Cite your source.",
        "O(n log n).",
        [(A, 1)]
    ),
    (
        "Q2",
        "What operation does standard buildHeap use? Cite your source.",
        "siftDown() on internal nodes, from the last internal node toward the root.",
        [(B, 1)]
    ),
    (
        "Q3",
        "Compare the starting structures, operations and worst-case runtimes of the two algorithms. Cite both documents.",
        "Naive: empty heap, siftUp(), O(n log n). Standard: array, siftDown(), O(n).",
        [(A, 1), (B, 1)]
    ),
    (
        "Q4",
        "Which algorithm is asymptotically faster in the worst case, and why? Cite both documents.",
        "Standard buildHeap: O(n) versus naive O(n log n). Most nodes are close to the leaves.",
        [(A, 1), (B, 1)]
    ),
    (
        "Q5",
        "Who invented these algorithms and in what year?",
        "Not stated in the supplied documents.",
        []
    ),
    (
        "Q6",
        "What programming language was used to implement these algorithms originally?",
        "Not stated in the supplied documents.",
        []
    ),
]


def timed_answer(generator, question, hits, model):

    start = perf_counter()

    try:
        answer = generator(question, hits, model=model)

        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Empty answer")

        status = "OK"

    except Exception as exc:
        answer = (
            f"Generation failed ({type(exc).__name__}). "
            "Check Ollama and the selected model."
        )
        status = "Error"

    return answer, perf_counter() - start, status


def citation_markers(answer):
    """Recognize [S1], [S1, S2] and [S1; S2] notation."""

    groups = re.findall(
        r"\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\]",
        answer
    )

    return {
        int(n)
        for group in groups
        for n in re.findall(r"S(\d+)", group)
    }


def marker_check(answer, hits):

    ids = citation_markers(answer)

    if not ids:
        return "Missing"

    return (
        "Valid"
        if all(1 <= i <= len(hits) for i in ids)
        else "Invalid"
    )


def page_recall(hits, expected):
    """Fraction of expected evidence pages retrieved."""

    expected = set(expected)

    if not expected:
        return None

    found = {
        (chunk.source, chunk.page)
        for chunk, _ in hits
    }

    return len(found & expected) / len(expected)


def make_cases(index):
    """Retrieve once so both models use identical passages."""

    return [
        (
            qid,
            question,
            reference,
            expected,
            index.compare(
                question,
                BENCHMARK_DOCS,
                per_document=2
            )
        )
        for qid, question, reference, expected in QUESTIONS
    ]


def evaluate_case(case, model, generator):

    qid, question, reference, expected, hits = case

    answer, seconds, status = timed_answer(
        generator,
        question,
        hits,
        model
    )

    return {
        "id": qid,
        "model": model,
        "question": question,
        "reference": reference,
        "answer": answer,
        "seconds": seconds,
        "status": status,
        "hits": hits,
        "answerable": bool(expected),
        "page_recall": page_recall(hits, expected),
        "marker_check": (
            marker_check(answer, hits)
            if status == "OK"
            else "N/A"
        ),
        "correctness": "Unreviewed",
        "citation_support": (
            "Unreviewed" if expected else "N/A"
        ),
    }


def average(values):

    return sum(values) / len(values) if values else None


def pass_rate(grades):

    graded = [
        g for g in grades
        if g in ("Pass", "Fail")
    ]

    return average([g == "Pass" for g in graded]), len(graded)


def summarize(rows, model):

    selected = [
        r for r in rows if r["model"] == model
    ]

    ok = [
        r for r in selected if r["status"] == "OK"
    ]

    answerable = [
        r for r in ok if r["answerable"]
    ]

    accuracy, reviewed = pass_rate(
        [r["correctness"] for r in ok]
    )

    support, citation_reviewed = pass_rate(
        [r["citation_support"] for r in answerable]
    )

    return {
        "Model": model,
        "Runs": len(selected),
        "Errors": len(selected) - len(ok),

        "Avg generation (s)": average(
            [r["seconds"] for r in ok]
        ),

        "Page recall %": _pct(average([
            r["page_recall"]
            for r in selected
            if r["page_recall"] is not None
        ])),

        "Valid markers %": _pct(average([
            r["marker_check"] == "Valid"
            for r in answerable
        ])),

        "Answer accuracy %": _pct(accuracy),
        "Answers reviewed": reviewed,

        "Citation support %": _pct(support),
        "Citations reviewed": citation_reviewed,
    }


def _pct(value):

    return None if value is None else round(100 * value, 1)