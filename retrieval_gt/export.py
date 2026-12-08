"""S6: BEIR-format export.

Export layout (``<work>/export``)::

    corpus.jsonl                {"_id", "title", "text", "metadata"}   one line per article unit
    queries.jsonl               {"_id", "text", "metadata"}            both query styles
    queries_question.jsonl / queries_situation.jsonl                   one style each
    qrels/test.tsv, qrels/dev.tsv    query-id <TAB> corpus-id <TAB> score   (score 0 = judged non-relevant)
    judgments_detail.jsonl      every graded pair with its source (gold / neighbour / pool) and model
    stats.json
"""

from collections import Counter, defaultdict

from .io_utils import latest_by_key, read_jsonl, write_json, write_jsonl
from .law_corpus import UnitStore
from .mine import stable_fraction

STYLE_SUFFIX = {'question': 'q', 'situation': 's'}


def query_id(cand_id, style):
    return f'{cand_id}#{STYLE_SUFFIX[style]}'


def write_qrels(path, rows, min_grade):
    """``rows``: (qid, unit_id, grade). Grades below ``min_grade`` are written as 0."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        handle.write('query-id\tcorpus-id\tscore\n')
        for qid, uid, grade in sorted(rows):
            handle.write(f'{qid}\t{uid}\t{grade if grade >= min_grade else 0}\n')


def export_corpus(store, path, progress=False):
    count = 0
    bar = None
    if progress:
        try:
            from tqdm import tqdm
            bar = tqdm(total=store.count(), desc='corpus')
        except ImportError:
            pass

    def rows():
        nonlocal count
        for unit in store.iter_units():
            count += 1
            if bar:
                bar.update(1)
            yield {'_id': unit['id'], 'title': unit['title'] or '',
                   'text': (unit['path'] + '\n' if unit['path'] else '') + unit['text'],
                   'metadata': {'doc_id': unit['doc_id'], 'article': unit['article'], 'heading': unit['heading'],
                                'so_ky_hieu': unit['so_ky_hieu'], 'loai_van_ban': unit['loai_van_ban'],
                                'issued': unit['issued'], 'effective': unit['effective'],
                                'expired': unit['expired'], 'is_amendment': bool(unit['is_amendment'])}}
    write_jsonl(path, rows())
    if bar:
        bar.close()
    return count


def run_export(paths, dev_fraction=0.25, min_grade=2, seed=13, skip_corpus=False, progress=False):
    out = paths.stage('export')
    candidates = {c['cand_id']: c for c in read_jsonl(paths.work_dir / 'mine' / 'candidates.jsonl')}
    rewrites = latest_by_key(paths.work_dir / 'rewrite' / 'rewrites.jsonl', 'cand_id')
    verified = latest_by_key(paths.work_dir / 'verify' / 'verified.jsonl', 'cand_id')
    if not verified:
        raise FileNotFoundError('no verified records: run `python -m retrieval_gt verify` first')
    queries, detail = [], {}
    for cand_id, record in sorted(verified.items()):
        candidate, rewrite = candidates.get(cand_id), rewrites.get(cand_id)
        if record.get('status') not in ('accepted', 'rejected') or not candidate or not rewrite:
            continue
        split = 'dev' if stable_fraction(seed, 'split', candidate['judgment_id']) < dev_fraction else 'test'
        for style, result in record['styles'].items():
            if not result['accepted']:
                continue
            qid = query_id(cand_id, style)
            features = {k: rewrite['styles'][style].get(k)
                        for k in ('heading_token_recall', 'query_token_in_article', 'longest_common_run')}
            queries.append({'_id': qid, 'text': rewrite['styles'][style]['text'], 'metadata': {
                'style': style, 'split': split, 'cand_id': cand_id, 'judgment_id': candidate['judgment_id'],
                'category': candidate['category'], 'judgment_date': candidate['judgment_date'],
                'law_key': candidate['law_key'], 'law_title': candidate['law_title'],
                'gold_unit': candidate['unit_id'], 'article_heading': candidate['article_heading'],
                'version_method': candidate['version_method'], 'legal_issue': rewrite.get('legal_issue'),
                'gold_grade': result['gold_grade'], **features}})
            for uid, grade in result['grades'].items():
                detail[(qid, uid)] = {'qid': qid, 'unit_id': uid, 'grade': grade, 'split': split,
                                      'source': 'gold' if uid == candidate['unit_id'] else 'neighbour',
                                      'stage': 'verify', 'model': record.get('model')}
    split_of = {q['_id']: q['metadata']['split'] for q in queries}
    pool_pairs = 0
    for row in read_jsonl(paths.work_dir / 'judge' / 'judgments.jsonl'):
        if row.get('status') != 'ok' or row['qid'] not in split_of:
            continue
        for uid, grade in row['grades'].items():
            if (row['qid'], uid) not in detail:
                detail[(row['qid'], uid)] = {'qid': row['qid'], 'unit_id': uid, 'grade': grade,
                                             'split': split_of[row['qid']], 'source': 'pool', 'stage': 'judge',
                                             'model': row.get('model'), 'runs': row.get('sources', {}).get(uid)}
                pool_pairs += 1
    detail_rows = [detail[key] for key in sorted(detail)]
    write_jsonl(out / 'queries.jsonl', queries)
    for style in STYLE_SUFFIX:
        write_jsonl(out / f'queries_{style}.jsonl', [q for q in queries if q['metadata']['style'] == style])
    write_jsonl(out / 'judgments_detail.jsonl', detail_rows)
    for split in ('test', 'dev'):
        write_qrels(out / 'qrels' / f'{split}.tsv',
                    [(r['qid'], r['unit_id'], r['grade']) for r in detail_rows if r['split'] == split], min_grade)
    corpus_units = None
    if not skip_corpus:
        corpus_units = export_corpus(UnitStore(paths.units_db), out / 'corpus.jsonl', progress=progress)
    relevant = Counter(r['qid'] for r in detail_rows if r['grade'] >= min_grade)
    stats = {
        'queries': len(queries), 'by_split': dict(Counter(q['metadata']['split'] for q in queries)),
        'by_style': dict(Counter(q['metadata']['style'] for q in queries)),
        'by_category': dict(Counter(q['metadata']['category'] for q in queries).most_common()),
        'distinct_gold_units': len({q['metadata']['gold_unit'] for q in queries}),
        'judged_pairs': len(detail_rows), 'pool_judged_pairs': pool_pairs,
        'grade_distribution': {source: dict(Counter(r['grade'] for r in detail_rows if r['source'] == source))
                               for source in ('gold', 'neighbour', 'pool')},
        'relevant_per_query_mean': round(sum(relevant.values()) / len(relevant), 3) if relevant else 0,
        'verify_status': dict(Counter(r.get('status') for r in verified.values())),
        'corpus_units': corpus_units, 'min_grade': min_grade, 'dev_fraction': dev_fraction, 'seed': seed,
    }
    write_json(out / 'stats.json', stats)
    return stats


def load_qrels(path):
    qrels = defaultdict(dict)
    with open(path, encoding='utf-8') as handle:
        next(handle, None)
        for line in handle:
            qid, uid, score = line.rstrip('\n').split('\t')
            qrels[qid][uid] = int(score)
    return qrels
