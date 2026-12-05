"""PDF extraction and document-aware semantic retrieval."""
import io
import re
from dataclasses import dataclass

import numpy as np
from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    text: str


def chunk_text(text, source, page, chunk_words=160, overlap_words=30):
    if chunk_words <= 0 or not 0 <= overlap_words < chunk_words:
        raise ValueError("Require chunk_words > overlap_words >= 0")

    words = re.sub(r"\s+", " ", text).strip().split()
    step = chunk_words - overlap_words

    return [
        Chunk(source, page, " ".join(words[i:i + chunk_words]))
        for i in range(0, len(words), step)
    ]


def extract_pdf(file_bytes, filename):
    if not file_bytes.startswith(b"%PDF"):
        raise ValueError("Not a recognizable PDF file")

    reader = PdfReader(io.BytesIO(file_bytes))

    if reader.is_encrypted:
        raise ValueError("Password-protected PDFs are not supported")

    chunks = []

    for page_num, page in enumerate(reader.pages, start=1):
        chunks.extend(
            chunk_text(page.extract_text() or "", filename, page_num)
        )

    return chunks


class SearchIndex:
    def __init__(self, chunks, model):
        if not chunks:
            raise ValueError("No extractable text found")

        self.chunks = chunks
        self.model = model

        self.documents = list(
            dict.fromkeys(c.source for c in chunks)
        )

        self.vectors = model.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            convert_to_numpy=True
        )

    def _rank(self, question):
        vector = self.model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True
        )[0]

        scores = self.vectors @ vector
        ranked = np.argsort(-scores, kind="stable")

        return [
            (self.chunks[i], float(scores[i]))
            for i in ranked
        ]

    def search(self, question, top_k=3):
        """Find the best passages across all uploaded documents."""

        if not question.strip():
            return []

        return self._rank(question)[:max(1, top_k)]

    def compare(self, question, documents, per_document=2):
        """Reserve relevant passages for each selected PDF."""

        if not question.strip() or per_document < 1:
            return []

        ranked = self._rank(question)
        hits = []

        for source in dict.fromkeys(documents):
            matches = [
                hit for hit in ranked
                if hit[0].source == source
            ]

            hits.extend(matches[:per_document])

        return hits