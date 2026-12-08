"""S5: human audit sheet and LLM-human agreement, plus retrieval metrics for runs."""

import csv
import math
from collections import Counter, defaultdict

from .export import load_qrels
from .io_utils import read_jsonl
from .law_corpus import UnitStore
from .mine import allocate, stable_fraction
from .stages import read_run

AUDIT_COLUMNS = ['row_id', 'qid', 'style', 'category', 'query', 'pair_source', 'unit_id', 'unit_title',
                 'unit_heading', 'unit_text', 'llm_grade', 'judgment_context',
                 'human_query_ok', 'human_grade', 'human_notes']


def run_audit_export(paths, n=300, split='test', extra_per_query=1, max_unit_chars=2500, seed=13):
    """Sample ``n`` queries (stratified by category) and write ``audit/audit_sheet.csv``.

    Each query gets its gold row plus up to ``extra_per_query`` other judged pairs
    (pool or neighbour), so agreement is measured on relevant and non-relevant pairs.
    Annotators fill ``human_query_ok`` (1/0, gold rows), ``human_grade`` (0-3) and notes.
    """
    export = paths.work_dir / 'export'
    queries = [q for q in read_jsonl(export / 'queries.jsonl') if not split or q['metadata']['split'] == split]
    if not queries:
        raise FileNotFoundError('no exported queries: run `python -m retrieval_gt export` first')
    candidates = {c['cand_id']: c for c in read_jsonl(paths.work_dir / 'mine' / 'candidates.jsonl')}
    pairs = defaultdict(list)
    for row in read_jsonl(export / 'judgments_detail.jsonl'):
        pairs[row['qid']].append(row)
    by_category = defaultdict(list)
    for query in sorted(queries, key=lambda q: stable_fraction(seed, 'audit', q['_id'])):
        by_category[query['metadata']['category']].append(query)
    quotas = allocate({c: len(v) for c, v in by_category.items()}, min(n, len(queries)))
    chosen = [q for c, items in sorted(by_category.items()) for q in items[:quotas[c]]]
    store = UnitStore(paths.units_db)
    rows = []
    for query in chosen:
        judged = pairs[query['_id']]
        gold = [p for p in judged if p['source'] == 'gold']
        others = sorted((p for p in judged if p['source'] != 'gold'),
                        key=lambda p: stable_fraction(seed, 'audit-pair', query['_id'], p['unit_id']))
        context = candidates.get(query['metadata']['cand_id'], {}).get('context', '')
        for pair in gold + others[:extra_per_query]:
            unit = store.get(pair['unit_id']) or {}
            text = unit.get('text') or ''
            rows.append({
                'row_id': len(rows) + 1, 'qid': query['_id'], 'style': query['metadata']['style'],
                'category': query['metadata']['category'], 'query': query['text'],
                'pair_source': pair['source'], 'unit_id': pair['unit_id'], 'unit_title': unit.get('title'),
                'unit_heading': unit.get('heading'),
                'unit_text': text if len(text) <= max_unit_chars else text[:max_unit_chars] + ' …',
                'llm_grade': pair['grade'], 'judgment_context': context if pair['source'] == 'gold' else '',
                'human_query_ok': '', 'human_grade': '', 'human_notes': ''})
    out = paths.stage('audit')
    path = out / 'audit_sheet.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as handle:  # BOM: opens cleanly in Excel
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return {'sheet': str(path), 'queries': len(chosen), 'rows': len(rows),
            'by_category': dict(Counter(q['metadata']['category'] for q in chosen))}


def kappa(first, second, labels, weighting=None):
    """Cohen's kappa; ``weighting='quadratic'`` for ordinal grades."""
    if not first:
        return None
    index = {label: i for i, label in enumerate(labels)}
    k = len(labels)
    observed = [[0] * k for _ in range(k)]
    for a, b in zip(first, second):
        observed[index[a]][index[b]] += 1
    total = len(first)
    rows = [sum(r) for r in observed]
    cols = [sum(observed[i][j] for i in range(k)) for j in range(k)]

    def weight(i, j):
        if weighting == 'quadratic':
            return ((i - j) / (k - 1)) ** 2 if k > 1 else 0.0
        return 0.0 if i == j else 1.0
    disagreement = sum(weight(i, j) * observed[i][j] for i in range(k) for j in range(k)) / total
    expected = sum(weight(i, j) * rows[i] * cols[j] for i in range(k) for j in range(k)) / (total * total)
    if expected == 0:
        return 1.0 if disagreement == 0 else 0.0
    return round(1 - disagreement / expected, 4)


def run_audit_score(path, min_grade=2):
    """Agreement between LLM grades and a filled audit sheet."""
    with open(path, encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    graded = [r for r in rows if str(r.get('human_grade', '')).strip() in ('0', '1', '2', '3')]
    llm = [int(r['llm_grade']) for r in graded]
    human = [int(r['human_grade']) for r in graded]
    query_rows = [r for r in rows if r.get('pair_source') == 'gold' and str(r.get('human_query_ok', '')).strip()
                  in ('0', '1')]
    confusion = Counter((a, b) for a, b in zip(llm, human))
    result = {
        'rows': len(rows), 'graded_pairs': len(graded),
        'exact_agreement': round(sum(a == b for a, b in zip(llm, human)) / len(graded), 4) if graded else None,
        'binary_agreement': round(sum((a >= min_grade) == (b >= min_grade) for a, b in zip(llm, human))
                                  / len(graded), 4) if graded else None,
        'kappa_binary': kappa([a >= min_grade for a in llm], [b >= min_grade for b in human], [False, True]),
        'kappa_quadratic': kappa(llm, human, [0, 1, 2, 3], 'quadratic'),
        'confusion_llm_by_human': {f'{a}->{b}': n for (a, b), n in sorted(confusion.items())},
        'query_ok_rate': round(sum(r['human_query_ok'].strip() == '1' for r in query_rows) / len(query_rows), 4)
        if query_rows else None,
        'gold_precision_human': round(sum(int(r['human_grade']) >= min_grade for r in graded
                                          if r['pair_source'] == 'gold')
                                      / max(1, sum(r['pair_source'] == 'gold' for r in graded)), 4)
        if graded else None,
        'by_source': {},
    }
    for source in sorted({r['pair_source'] for r in graded}):
        subset = [r for r in graded if r['pair_source'] == source]
        result['by_source'][source] = {
            'pairs': len(subset),
            'binary_agreement': round(sum((int(r['llm_grade']) >= min_grade) == (int(r['human_grade']) >= min_grade)
                                          for r in subset) / len(subset), 4)}
    return result


def evaluate_run(run_path, qrels_path, ks=(1, 5, 10, 20, 50, 100), min_grade=2):
    """Recall@k, nDCG@10, MRR@10 and judged@10 of a TREC run against graded qrels."""
    qrels = load_qrels(qrels_path)
    run = read_run(run_path, max(ks))
    per_query = defaultdict(list)
    for qid, judgments in qrels.items():
        relevant = {uid: g for uid, g in judgments.items() if g >= min_grade}
        if not relevant:
            continue
        ranked = run.get(qid, [])
        for k in ks:
            per_query[f'recall@{k}'].append(len(set(ranked[:k]) & set(relevant)) / len(relevant))
        gains = [relevant.get(uid, 0) for uid in ranked[:10]]
        dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
        ideal = sorted(relevant.values(), reverse=True)[:10]
        idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
        per_query['ndcg@10'].append(dcg / idcg if idcg else 0.0)
        rr = next((1 / (i + 1) for i, uid in enumerate(ranked[:10]) if uid in relevant), 0.0)
        per_query['mrr@10'].append(rr)
        per_query['judged@10'].append(sum(uid in judgments for uid in ranked[:10]) / 10)
    metrics = {name: round(sum(values) / len(values), 4) for name, values in per_query.items()}
    metrics['queries'] = len(per_query.get('ndcg@10', []))
    return metrics
