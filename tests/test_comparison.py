import numpy as np
from src.pipeline import Chunk, SearchIndex


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.array([
            [1., 0.] if "heap" in t else [0., 1.]
            for t in texts
        ])


def build_index():
    return SearchIndex(
        [
            Chunk("a.pdf", 1, "heap facts"),
            Chunk("a.pdf", 2, "heap example"),
            Chunk("b.pdf", 1, "sorting facts"),
            Chunk("c.pdf", 1, "heap notes")
        ],
        FakeModel()
    )


def test_balanced_retrieval():
    hits = build_index().compare(
        "heap",
        ["a.pdf", "b.pdf"],
        1
    )

    assert [
        chunk.source for chunk, _ in hits
    ] == ["a.pdf", "b.pdf"]


def test_only_selected_documents():
    hits = build_index().compare(
        "heap",
        ["b.pdf"],
        3
    )

    assert len(hits) == 1
    assert hits[0][0].source == "b.pdf"


def test_empty_question():
    assert build_index().compare(
        " ",
        ["a.pdf", "b.pdf"]
    ) == []