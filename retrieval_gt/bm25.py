"""BM25 over article units (syllable unigrams + bigrams, hashed) -> TREC run.

Used as a pooling source for S4 and as the lexical baseline of the benchmark.
"""

import logging
import time
from multiprocessing import Pool

import numpy as np

from .io_utils import read_jsonl, write_json
from .law_corpus import UnitStore

log = logging.getLogger(__name__)
N_FEATURES = 2 ** 23
MAX_CHARS = 20000


def _vectorizer():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(n_features=N_FEATURES, ngram_range=(1, 2), token_pattern=r'(?u)\b\w+\b',
                             lowercase=True, alternate_sign=False, norm=None, dtype=np.float32)


def _transform(texts):
    return _vectorizer().transform(texts).tocsr()


def unit_text(unit):
    return f"{unit['title'] or ''}\n{unit['path'] or ''}\n{unit['text'][:MAX_CHARS]}"


class BM25Index:
    def __init__(self, ids, term_major):
        self.ids = ids
        self.term_major = term_major  # csr, shape (N_FEATURES, n_units)

    @classmethod
    def build(cls, store, workers=16, batch=20000, k1=1.2, b=0.75, progress=False):
        import scipy.sparse as sp
        ids, batches, chunk = [], [], []
        for unit in store.iter_units():
            ids.append(unit['id'])
            chunk.append(unit_text(unit))
            if len(chunk) >= batch:
                batches.append(chunk)
                chunk = []
        if chunk:
            batches.append(chunk)
        started = time.time()
        with Pool(max(1, workers)) as pool:
            matrices = pool.map(_transform, batches)
        matrix = sp.vstack(matrices, format='csr')
        del matrices, batches
        lengths = np.asarray(matrix.sum(axis=1)).ravel()
        average = lengths.mean() if len(lengths) else 1.0
        n_docs = matrix.shape[0]
        df = np.bincount(matrix.indices, minlength=N_FEATURES)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        rows = np.repeat(np.arange(n_docs, dtype=np.int64), np.diff(matrix.indptr))
        tf = matrix.data
        matrix.data = idf[matrix.indices] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[rows] / average))
        del rows
        index = cls(np.array(ids), matrix.T.tocsr())
        log.info('bm25 index: %d units in %.1fs', n_docs, time.time() - started)
        return index

    def search(self, texts, top_k=100, batch=32):
        queries = _transform(texts)
        queries.data[:] = 1.0
        results = []
        for start in range(0, queries.shape[0], batch):
            scores = (queries[start:start + batch] @ self.term_major).toarray()
            for row in scores:
                k = min(top_k, len(row))
                top = np.argpartition(-row, k - 1)[:k] if k < len(row) else np.arange(len(row))
                top = top[np.argsort(-row[top], kind='stable')]
                results.append([(self.ids[i], float(row[i])) for i in top if row[i] > 0])
        return results


def run_bm25(paths, queries_path=None, top_k=100, name='bm25', workers=16, progress=False):
    queries_path = queries_path or paths.work_dir / 'export' / 'queries.jsonl'
    if not queries_path.exists():
        raise FileNotFoundError(f'{queries_path} not found: run `python -m retrieval_gt export` first')
    queries = list(read_jsonl(queries_path))
    store = UnitStore(paths.units_db)
    started = time.time()
    index = BM25Index.build(store, workers=workers, progress=progress)
    built = time.time() - started
    results = index.search([q['text'] for q in queries], top_k=top_k)
    out = paths.stage('runs')
    run_path = out / f'{name}.trec'
    with run_path.open('w', encoding='utf-8') as handle:
        for query, ranked in zip(queries, results):
            for rank, (uid, score) in enumerate(ranked, 1):
                handle.write(f"{query['_id']} Q0 {uid} {rank} {score:.4f} {name}\n")
    stats = {'run': str(run_path), 'queries': len(queries), 'units': len(index.ids), 'top_k': top_k,
             'index_seconds': round(built, 1), 'total_seconds': round(time.time() - started, 1)}
    write_json(out / f'{name}.meta.json', stats)
    return stats
