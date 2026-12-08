"""LLM stages: S2 rewrite, S3 verify, S4 judge-pool."""

import hashlib
import logging
import random
from collections import defaultdict

from . import prompts
from .io_utils import latest_by_key, read_jsonl, run_llm_stage, write_json
from .law_corpus import UnitStore, load_law_index, unit_passage
from .llm import LLMClient, Usage
from .textnorm import LegalRefMasker, overlap_features

log = logging.getLogger(__name__)
STYLES = ('question', 'situation')
LABELS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def _meta(stage_dir, name, settings, prompt_version, summary, params):
    meta = {'stage': name, 'prompt_version': prompt_version, 'llm': settings.describe(),
            'params': params, 'last_run': summary}
    write_json(stage_dir / 'run_meta.json', meta)
    return meta


def _check_prompt_version(stage_dir, output, prompt_version):
    """Refuse to append records of a new prompt version to outputs of an older one."""
    meta_path = stage_dir / 'run_meta.json'
    if not output.exists() or output.stat().st_size == 0 or not meta_path.exists():
        return
    import json
    previous = json.loads(meta_path.read_text(encoding='utf-8')).get('prompt_version')
    if previous and previous != prompt_version:
        raise ValueError(f'{output} was produced with prompt {previous}, current prompt is {prompt_version}: '
                         'move that file away (or use another --work-dir) before running this stage again')


def _require(path, hint):
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: run `python -m retrieval_gt {hint}` first')


# ------------------------------------------------------------------ S2 rewrite

def run_rewrite(paths, settings, limit=None, max_cost=None, max_common_run=8, leak_retries=1,
                progress=False, client=None):
    """Turn masked citation contexts into a short question and a situation query."""
    source = paths.work_dir / 'mine' / 'candidates.jsonl'
    _require(source, 'mine')
    candidates = list(read_jsonl(source))
    masker = LegalRefMasker(load_law_index(paths).keys())
    store = UnitStore(paths.units_db)
    gold = {c['unit_id']: store.get(c['unit_id']) for c in candidates}
    client = client or LLMClient(settings)
    stage = paths.stage('rewrite')
    _check_prompt_version(stage, stage / 'rewrites.jsonl', prompts.REWRITE_VERSION)

    def check(candidate, reply):
        unit = gold.get(candidate['unit_id']) or {'heading': '', 'text': ''}
        styles, problems = {}, []
        for style in STYLES:
            text = ' '.join(str(reply.get(style) or '').split())
            leaks = masker.leaks(text, candidate.get('law_key'))
            features = overlap_features(text, unit['heading'], unit['text'])
            if features['longest_common_run'] >= max_common_run:
                leaks.append('copied_statute_text')
            styles[style] = {'text': text, 'leaks': leaks, **features}
            if leaks:
                problems.append(f'{style}: ' + ', '.join(leaks))
        return styles, problems

    def worker(candidate):
        usage = Usage()
        messages = prompts.rewrite_messages(candidate)
        reply, used = client.complete_json(messages, task='rewrite', validate=prompts.validate_rewrite)
        usage.merge(used)
        record = {'cand_id': candidate['cand_id'], 'model': settings.model,
                  'prompt_version': prompts.REWRITE_VERSION}
        if not reply['usable']:
            record.update(status='unusable', reason=str(reply.get('reason') or '')[:300])
            return record, usage
        styles, problems = check(candidate, reply)
        attempts = 0
        while problems and attempts < leak_retries:
            attempts += 1
            fix = prompts.rewrite_fix_messages(messages, _json(reply), problems)
            reply2, used = client.complete_json(fix, task='rewrite', validate=prompts.validate_rewrite)
            usage.merge(used)
            if not reply2['usable']:
                break
            styles2, problems2 = check(candidate, reply2)
            if len(problems2) <= len(problems):
                reply, styles, problems = reply2, styles2, problems2
        clean = [s for s in STYLES if not styles[s]['leaks']]
        record.update(status='ok' if clean else 'leak', legal_issue=str(reply.get('legal_issue') or '')[:500],
                      styles=styles, leak_retries_used=attempts)
        return record, usage

    summary = run_llm_stage(candidates, 'cand_id', worker, stage / 'rewrites.jsonl', settings,
                            limit=limit, max_cost=max_cost, progress=progress, desc='rewrite')
    _meta(stage, 'rewrite', settings, prompts.REWRITE_VERSION, summary,
          {'max_common_run': max_common_run, 'leak_retries': leak_retries, 'limit': limit})
    return summary


def _json(value):
    import json
    return json.dumps(value, ensure_ascii=False)


# ------------------------------------------------------------------- S3 verify

def run_verify(paths, settings, neighbours=2, min_grade=2, max_article_chars=3500, seed=13, limit=None,
               max_cost=None, progress=False, client=None):
    """Grade the cited article and its neighbours for every clean query style."""
    _require(paths.work_dir / 'rewrite' / 'rewrites.jsonl', 'rewrite')
    candidates = {c['cand_id']: c for c in read_jsonl(paths.work_dir / 'mine' / 'candidates.jsonl')}
    rewrites = latest_by_key(paths.work_dir / 'rewrite' / 'rewrites.jsonl', 'cand_id')
    store = UnitStore(paths.units_db)
    items, units = [], {}
    for cand_id, rewrite in sorted(rewrites.items()):
        if rewrite.get('status') != 'ok' or cand_id not in candidates:
            continue
        candidate = candidates[cand_id]
        unit_ids = [candidate['unit_id']] + store.neighbours(candidate['unit_id'], neighbours)
        for uid in unit_ids:
            if uid not in units:
                units[uid] = store.get(uid)
        queries = {s: rewrite['styles'][s]['text'] for s in STYLES if not rewrite['styles'][s]['leaks']}
        items.append({'cand_id': cand_id, 'unit_ids': unit_ids, 'queries': queries})
    client = client or LLMClient(settings)
    stage = paths.stage('verify')
    _check_prompt_version(stage, stage / 'verified.jsonl', prompts.VERIFY_VERSION)

    def worker(item):
        order = list(item['unit_ids'])
        random.Random(f"{seed}:{item['cand_id']}").shuffle(order)  # gold is not always [A]
        labels = list(LABELS[:len(order)])
        labelled = [(label, unit_passage(units[uid], max_article_chars)) for label, uid in zip(labels, order)]
        messages = prompts.verify_messages(item['queries'], labelled)
        reply, usage = client.complete_json(
            messages, task='verify',
            validate=lambda obj: prompts.validate_verify(obj, labels, list(item['queries'])))
        gold = item['unit_ids'][0]
        styles = {}
        for style in item['queries']:
            part = reply[prompts.QUERY_LABEL[style]]
            grades = prompts.parse_grades(part['grades'], labels)
            by_unit = {uid: grades[label] for label, uid in zip(labels, order)}
            styles[style] = {
                'gold_grade': by_unit[gold], 'self_contained': part['self_contained'], 'grades': by_unit,
                'accepted': by_unit[gold] >= min_grade and part['self_contained'],
            }
        accepted = any(s['accepted'] for s in styles.values())
        record = {'cand_id': item['cand_id'], 'status': 'accepted' if accepted else 'rejected',
                  'model': settings.model, 'prompt_version': prompts.VERIFY_VERSION, 'gold_unit': gold,
                  'label_order': dict(zip(labels, order)), 'styles': styles,
                  'note': str(reply.get('note') or '')[:300]}
        return record, usage

    summary = run_llm_stage(items, 'cand_id', worker, stage / 'verified.jsonl', settings,
                            limit=limit, max_cost=max_cost, progress=progress, desc='verify')
    _meta(stage, 'verify', settings, prompts.VERIFY_VERSION, summary,
          {'neighbours': neighbours, 'min_grade': min_grade, 'max_article_chars': max_article_chars,
           'seed': seed, 'limit': limit})
    return summary


# ------------------------------------------------------------------ S4 judge-pool

def read_run(path, depth):
    """TREC run -> {qid: [unit ids by rank]} truncated to ``depth``."""
    ranked = defaultdict(list)
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, uid, rank, score = parts[0], parts[1], parts[2], int(parts[3]), float(parts[4])
            ranked[qid].append((rank, -score, uid))
    return {qid: [uid for _, _, uid in sorted(rows)][:depth] for qid, rows in ranked.items()}


def judged_pairs(paths):
    """(qid, unit_id) pairs that already have a grade (verify via export, or judge-pool)."""
    pairs = set()
    for row in read_jsonl(paths.work_dir / 'export' / 'judgments_detail.jsonl'):
        pairs.add((row['qid'], row['unit_id']))
    for row in read_jsonl(paths.work_dir / 'judge' / 'judgments.jsonl'):
        if row.get('status') == 'ok':
            for uid in row['grades']:
                pairs.add((row['qid'], uid))
    return pairs


def run_judge(paths, settings, runs, depth=10, batch_size=10, max_article_chars=3500, split=None,
              max_queries=None, limit=None, max_cost=None, seed=13, progress=False, client=None):
    """LLM-judge the union of the top-``depth`` results of ``runs`` not judged yet."""
    queries_path = paths.work_dir / 'export' / 'queries.jsonl'
    _require(queries_path, 'export')
    queries = {q['_id']: q for q in read_jsonl(queries_path)}
    if split:
        queries = {k: q for k, q in queries.items() if q['metadata'].get('split') == split}
    if max_queries is not None:
        queries = dict(sorted(queries.items())[:max_queries])
    pool = defaultdict(dict)  # qid -> uid -> list of run names
    for run_path in runs:
        name = str(run_path).rsplit('/', 1)[-1]
        for qid, uids in read_run(run_path, depth).items():
            if qid in queries:
                for uid in uids:
                    pool[qid].setdefault(uid, []).append(name)
    done = judged_pairs(paths)
    items = []
    for qid in sorted(pool):
        pending = sorted(uid for uid in pool[qid] if (qid, uid) not in done)
        for start in range(0, len(pending), batch_size):
            chunk = pending[start:start + batch_size]
            digest = hashlib.sha1('|'.join(chunk).encode()).hexdigest()[:12]
            items.append({'item_id': f'{qid}|{digest}', 'qid': qid, 'unit_ids': chunk,
                          'sources': {uid: pool[qid][uid] for uid in chunk}})
    store = UnitStore(paths.units_db)
    client = client or LLMClient(settings)
    stage = paths.stage('judge')
    _check_prompt_version(stage, stage / 'judgments.jsonl', prompts.JUDGE_VERSION)

    def worker(item):
        order = list(item['unit_ids'])
        random.Random(f"{seed}:{item['item_id']}").shuffle(order)
        labels = [str(i + 1) for i in range(len(order))]
        units = {uid: store.get(uid) for uid in order}
        labelled = [(label, unit_passage(units[uid], max_article_chars)) for label, uid in zip(labels, order)
                    if units.get(uid)]
        if len(labelled) != len(order):
            missing = [uid for uid in order if not units.get(uid)]
            return {'item_id': item['item_id'], 'qid': item['qid'], 'status': 'missing_units',
                    'missing': missing}, Usage()
        messages = prompts.judge_messages(queries[item['qid']]['text'], labelled)
        reply, usage = client.complete_json(messages, task='judge',
                                            validate=lambda obj: prompts.validate_judge(obj, labels))
        grades = prompts.parse_grades(reply['grades'], labels)
        record = {'item_id': item['item_id'], 'qid': item['qid'], 'status': 'ok', 'model': settings.model,
                  'prompt_version': prompts.JUDGE_VERSION,
                  'grades': {uid: grades[label] for label, uid in zip(labels, order)},
                  'sources': item['sources']}
        return record, usage

    summary = run_llm_stage(items, 'item_id', worker, stage / 'judgments.jsonl', settings,
                            limit=limit, max_cost=max_cost, progress=progress, desc='judge')
    summary.update({'queries_in_pool': len(pool), 'pairs_pending_before_run': sum(len(i['unit_ids']) for i in items)})
    _meta(stage, 'judge', settings, prompts.JUDGE_VERSION, summary,
          {'runs': [str(r) for r in runs], 'depth': depth, 'batch_size': batch_size, 'split': split,
           'max_queries': max_queries, 'limit': limit, 'max_article_chars': max_article_chars})
    return summary
