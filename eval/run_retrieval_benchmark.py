"""Compare global TF-IDF and semantic retrieval on a labeled PDF corpus.
Run from the repository root: python -m eval.run_retrieval_benchmark
"""
import csv
import json
from pathlib import Path
from time import perf_counter
from statistics import mean

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from src.pipeline import SearchIndex, extract_pdf

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'data' / 'benchmark_v2'
QUESTIONS = ROOT / 'eval' / 'benchmark_v2.json'
RESULTS = ROOT / 'eval' / 'results'
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
KS = (1, 3, 5)


class KeywordIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.vectors = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, question, top_k=5):
        q = self.vectorizer.transform([question])
        scores = (self.vectors @ q.T).toarray().ravel()
        ranked = np.argsort(-scores, kind='stable')[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in ranked]


def page_metrics(hits, expected):
    if not expected:
        return None, None
    pages = {(c.source, c.page) for c, _ in hits}
    matched = pages & expected
    return len(matched) / len(expected), int(bool(matched))


def evaluate(questions, indexes):
    rows = []
    for method, index in indexes.items():
        # One warm-up query per method, excluded from measurements.
        index.search('warm up search', top_k=max(KS))
        for item in questions:
            expected = {(e['source'], e['page']) for e in item['expected']}
            start = perf_counter()
            hits = index.search(item['question'], top_k=max(KS))
            latency = (perf_counter() - start) * 1000
            for k in KS:
                chosen = hits[:k]
                recall, hit = page_metrics(chosen, expected)
                rows.append({
                    'method': method, 'question_id': item['id'],
                    'category': item['category'], 'question': item['question'],
                    'reference': item['reference'], 'k': k,
                    'page_recall': recall, 'page_hit': hit,
                    'top5_query_ms': round(latency, 3),
                    'expected_pages': json.dumps(sorted(expected)),
                    'retrieved_pages': json.dumps([(c.source, c.page) for c, _ in chosen]),
                })
    return rows


def summarize(rows):
    summary = []
    for method in dict.fromkeys(r['method'] for r in rows):
        for k in KS:
            for category in ('all_answerable', 'single', 'cross'):
                subset = [r for r in rows if r['method'] == method and r['k'] == k
                          and r['page_recall'] is not None
                          and (category == 'all_answerable' or r['category'] == category)]
                if not subset:
                    continue
                summary.append({
                    'method': method, 'k': k, 'category': category,
                    'questions': len(subset),
                    'page_recall_pct': round(100 * mean(r['page_recall'] for r in subset), 2),
                    'hit_rate_pct': round(100 * mean(r['page_hit'] for r in subset), 2),
                    'avg_top5_query_ms': round(mean(r['top5_query_ms'] for r in subset), 3),
                })
    return summary


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    from sentence_transformers import SentenceTransformer
    questions = json.loads(QUESTIONS.read_text(encoding='utf-8'))
    chunks = [c for path in sorted(DOCS.glob('*.pdf'))
              for c in extract_pdf(path.read_bytes(), path.name)]
    available = {(c.source, c.page) for c in chunks}
    expected = {(e['source'], e['page']) for q in questions for e in q['expected']}
    if not chunks or not expected <= available:
        raise ValueError('Missing benchmark PDFs or expected searchable pages.')
    print(f'Indexed {len(chunks)} chunks; {len(available)} pages; {len(questions)} questions.')
    indexes = {
        'TF-IDF': KeywordIndex(chunks),
        'Semantic': SearchIndex(chunks, SentenceTransformer(MODEL)),
    }
    rows = evaluate(questions, indexes)
    summary = summarize(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    # Preserve earlier runs with a timestamped output directory.
    from datetime import datetime
    out = RESULTS / ('retrieval_v2_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    save_csv(out / 'details.csv', rows)
    save_csv(out / 'summary.csv', summary)
    print('\nMethod       k   Recall %   Hit rate %   Top-5 query ms')
    for r in summary:
        if r['category'] == 'all_answerable':
            print(f"{r['method']:12} {r['k']:1}   {r['page_recall_pct']:8.2f}   {r['hit_rate_pct']:10.2f}   {r['avg_top5_query_ms']:14.3f}")
    print(f'\nSaved results to: {out}')
    print('Unanswerable questions are excluded from retrieval metrics; no LLM is called.')


if __name__ == '__main__':
    main()
