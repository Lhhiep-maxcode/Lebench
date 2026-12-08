"""S1: mine citation contexts (judge reasoning that cites a substantive article).

For every sampled judgment, each provision citation of a code/law/ordinance
that lies in the reasoning section ("Nhận định / Xét thấy") is resolved to a
corpus article (law version chosen by explicit year or judgment date), filtered
(procedural laws/articles, listing paragraphs, crowded paragraphs) and kept with
its paragraph. Citations are then masked. Finally a stratified sample is drawn
with caps per article and per judgment.
"""

import glob
import hashlib
import json
import logging
import math
import re
from collections import Counter, defaultdict
from multiprocessing import Pool

from .judgments import (benchmark_exclusions, clean, context_window, count_provisions, is_listing,
                        normalize_case_number, sections)
from .law_corpus import BASE_LAW_TYPES, LawResolver, UnitStore, load_law_index, parse_date
from .textnorm import LegalRefMasker, fold, years_in

log = logging.getLogger(__name__)

# Procedure, court fees and enforcement are not the target of rule recall.
PROCEDURAL_LAWS = {
    'to tung dan su', 'to tung hinh su', 'to tung hanh chinh', 'thi hanh an dan su', 'thi hanh an hinh su',
    'phi va le phi', 'an phi le phi toa an', 'an phi le phi', 'to chuc toa an nhan dan',
    'to chuc vien kiem sat nhan dan', 'thi hanh tam giu tam giam', 'to chuc co quan dieu tra hinh su',
    'trong tai thuong mai',
}
PROCEDURAL_HEADING = re.compile(
    r'an phi|le phi|khang cao|khang nghi|thi hanh an|tham quyen (?:giai quyet )?cua toa an|\bthu ly\b|'
    r'dinh chi giai quyet|tam dinh chi|hoan phien toa|chi phi to tung|uy thac tu phap')
DEFAULT_CATEGORY_RATES = {'Labor': 1.0, 'Commercial': 0.5, 'Administrative': 0.5, 'Bankruptcy': 1.0, 'Economic': 1.0}
COLUMNS = ['doc_name', 'category', 'issued_date', 'official_document_id_normalized', 'markdown',
           'citations_law', 'citations_case']

_CTX = {}


def stable_fraction(*parts):
    digest = hashlib.sha1(':'.join(map(str, parts)).encode()).hexdigest()
    return int(digest[:12], 16) / float(1 << 48)


def parse_rates(text):
    """'Labor=1.0,Commercial=0.5' -> dict."""
    rates = {}
    for part in (text or '').split(','):
        if '=' in part:
            name, value = part.split('=', 1)
            rates[name.strip()] = float(value)
    return rates


def normalize_article(value):
    value = fold(str(value or '')).strip().replace(' ', '')
    match = re.fullmatch(r'0*(\d+)([a-z]?)', value)
    return (match.group(1) + match.group(2)) if match else None


def explicit_year(citation, markdown, span_end):
    if citation.get('year'):
        return int(citation['year'])
    years = years_in(citation.get('law_name') or '')
    if years:
        return years[-1]
    # "... Điều 86 [newline] Luật đất đai năm 2003 và ...": PDF text wraps lines anywhere.
    window = re.sub(r'\s+', ' ', markdown[span_end:span_end + 200])
    window = re.split(r'[.;]\s', window, maxsplit=1)[0]
    match = re.match(r'[^.;]{0,60}?(?:bo\s+luat|luat|phap\s+lenh)[^.;]{0,70}?(?:nam\s+)?((?:19|20)\d{2})(?!\s*/)',
                     fold(window))
    return int(match.group(1)) if match else None


def _init(ctx):
    _CTX.clear()
    _CTX.update(ctx)
    index = ctx['law_index']
    _CTX['resolver'] = LawResolver(index, ambiguity_days=ctx['ambiguity_days'])
    _CTX['masker'] = LegalRefMasker(index.keys())


def mine_judgment(row, ctx=None):
    """Candidates of one judgment row and a Counter of reasons for dropped citations."""
    ctx = ctx or _CTX
    reasons = Counter()
    name = str(row.get('doc_name'))
    if name in ctx['excluded_names']:
        reasons['benchmark_judgment'] += 1
        return [], reasons
    if ctx['chain_exclusion']:
        numbers = {normalize_case_number(row.get('official_document_id_normalized'))}
        numbers |= {normalize_case_number(c.get('id')) for c in (row.get('citations_case') or [])}
        if numbers & ctx['excluded_numbers']:
            reasons['benchmark_case_chain'] += 1
            return [], reasons
    markdown = row.get('markdown') or ''
    judgment_date = parse_date((row.get('issued_date') or '')[:10])  # None for malformed dates
    parts = sections(markdown)
    if 'application' not in parts:
        reasons['no_reasoning_section'] += 1
        return [], reasons
    application = parts['application']
    masker, resolver = ctx['masker'], ctx['resolver']
    facts = ''
    if 'facts' in parts:
        facts_raw = clean(markdown[parts['facts'][0]:parts['facts'][1]])[:ctx['facts_chars']]
        facts = clean(masker.mask(facts_raw))
    candidates, used_units = [], set()
    for citation in row.get('citations_law') or []:
        if citation.get('kind') != 'provision' or not citation.get('article'):
            continue
        if citation.get('law_type') not in BASE_LAW_TYPES:
            reasons['not_code_law_ordinance'] += 1
            continue
        if not citation.get('law_name'):
            reasons['no_law_name'] += 1
            continue
        spans = [tuple(s) for s in citation.get('span') or [] if application[0] <= s[0] < application[1]]
        if not spans:
            reasons['outside_reasoning'] += 1
            continue
        version, method = resolver.resolve(citation['law_name'], explicit_year(citation, markdown, spans[0][1]),
                                           judgment_date)
        if version is None:
            reasons[method] += 1
            continue
        key = resolver.key_for(citation['law_name'])
        if not ctx['keep_procedural'] and key in PROCEDURAL_LAWS:
            reasons['procedural_law'] += 1
            continue
        article = normalize_article(citation['article'])
        found = ctx['law_articles'].get(version['doc_id'], {}).get(article)
        if not found:
            reasons['article_not_in_corpus'] += 1
            continue
        uid, heading = found
        if uid in used_units:
            continue
        if not ctx['keep_procedural'] and PROCEDURAL_HEADING.search(fold(heading)):
            reasons['procedural_article'] += 1
            continue
        status = None
        for span in spans:
            window = context_window(markdown, span, application, max_chars=ctx['context_chars'])
            if window is None:
                status = 'no_paragraph'
                continue
            paragraph = markdown[window[0]:window[1]]
            if is_listing(paragraph):
                status = 'listing_paragraph'
                continue
            n_refs = count_provisions(paragraph)
            if n_refs > ctx['max_provisions']:
                status = 'too_many_provisions'
                continue
            try:
                masked = masker.mask(paragraph, (span[0] - window[0], span[1] - window[0]))
            except ValueError:
                status = 'mask_failed'
                continue
            used_units.add(uid)
            status = 'kept'
            candidates.append({
                'cand_id': f'{name}:{uid}',
                'judgment_id': name,
                'official_id': row.get('official_document_id_normalized'),
                'category': row.get('category') or 'Unknown',
                'judgment_date': judgment_date,
                'unit_id': uid,
                'doc_id': version['doc_id'],
                'article': article,
                'clause': citation.get('clause'),
                'point': citation.get('point'),
                'law_key': key,
                'law_title': version['title'],
                'article_heading': heading,
                'version_method': method,
                'citation_ref': citation.get('ref'),
                'n_provisions_in_context': n_refs,
                'context': clean(paragraph),
                'masked_context': clean(masked),
                'facts_excerpt': facts,
            })
            break
        reasons[status or 'no_span'] += 1
    return candidates, reasons


def _mine_file(path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    ctx = _CTX
    reasons, judgments = Counter(), Counter()
    found = []
    seen = 0
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=500, columns=COLUMNS):
        names = batch.column('doc_name').to_pylist()
        categories = batch.column('category').to_pylist()
        keep = []
        for doc_name, category in zip(names, categories):
            rate = ctx['category_rates'].get(category or 'Unknown', ctx['sample_rate'])
            keep.append(stable_fraction(ctx['seed'], 'judgment', doc_name) < rate)
        if ctx['max_judgments_per_file'] is not None:
            room = ctx['max_judgments_per_file'] - seen
            if room <= 0:
                break
            allowed = set([i for i, k in enumerate(keep) if k][:room])
            keep = [i in allowed for i in range(len(keep))]
        judgments['not_sampled'] += keep.count(False)
        if not any(keep):
            continue
        for row in batch.filter(pa.array(keep)).to_pylist():
            seen += 1
            judgments['sampled'] += 1
            try:
                candidates, why = mine_judgment(row, ctx)
            except Exception:  # one malformed judgment must not abort a full run
                log.exception('skipping judgment %s', row.get('doc_name'))
                judgments['errors'] += 1
                continue
            reasons.update(why)
            if candidates:
                judgments['with_candidates'] += 1
            found.extend(candidates)
    return found, reasons, judgments


def allocate(available, target):
    """Square-root allocation of ``target`` over categories, capped by availability."""
    quotas = {c: 0 for c in available}
    remaining = target
    open_cats = {c for c, n in available.items() if n > 0}
    while remaining > 0 and open_cats:
        weights = {c: math.sqrt(available[c]) for c in open_cats}
        total = sum(weights.values())
        given = 0
        for c in sorted(open_cats):
            share = max(1, int(remaining * weights[c] / total))
            share = min(share, available[c] - quotas[c], remaining - given)
            quotas[c] += share
            given += share
        remaining -= given
        open_cats = {c for c in open_cats if quotas[c] < available[c]}
        if given == 0:
            break
    return quotas


def select(candidates, target, per_unit_cap=5, per_judgment_cap=2, seed=13):
    """Deterministic stratified sample by category with caps per article and judgment."""
    order = sorted(candidates, key=lambda c: stable_fraction(seed, 'select', c['cand_id']))
    by_category = defaultdict(list)
    for candidate in order:
        by_category[candidate['category']].append(candidate)
    quotas = allocate({c: len(v) for c, v in by_category.items()}, target)
    per_unit, per_judgment, chosen, chosen_ids = Counter(), Counter(), [], set()

    def take(candidate):
        if (per_unit[candidate['unit_id']] >= per_unit_cap or per_judgment[candidate['judgment_id']] >= per_judgment_cap
                or candidate['cand_id'] in chosen_ids):
            return False
        per_unit[candidate['unit_id']] += 1
        per_judgment[candidate['judgment_id']] += 1
        chosen.append(candidate)
        chosen_ids.add(candidate['cand_id'])
        return True

    for category, items in sorted(by_category.items()):
        taken = 0
        for candidate in items:
            if taken >= quotas.get(category, 0):
                break
            taken += take(candidate)
    for candidate in order:  # fill what caps left unused
        if len(chosen) >= target:
            break
        take(candidate)
    return chosen


def run_mine(paths, target=10000, sample_rate=0.05, category_rates=None, per_unit_cap=5, per_judgment_cap=2,
             max_judgments_per_file=None, max_files=None, workers=16, seed=13, ambiguity_days=730,
             keep_procedural=False, max_provisions=6, context_chars=1500, facts_chars=800,
             chain_exclusion=True, save_pool=False, progress=False):
    from .io_utils import write_json, write_jsonl
    files = sorted(glob.glob(str(paths.judgment_corpus_dir / '**' / 'documents-*.parquet'), recursive=True))
    if not files:
        raise FileNotFoundError(f'no documents-*.parquet under {paths.judgment_corpus_dir} '
                                '(set RGT_JUDGMENT_CORPUS_DIR)')
    if max_files:
        files = files[:max_files]
    index = load_law_index(paths)
    store = UnitStore(paths.units_db)
    law_articles = store.doc_articles({v['doc_id'] for versions in index.values() for v in versions})
    names, numbers = benchmark_exclusions(paths.benchmark_files)
    if not names:
        log.warning('no benchmark judgment found in RGT_BENCHMARK_FILES (%s): nothing will be excluded',
                    ', '.join(map(str, paths.benchmark_files)) or 'no file matched')
    rates = dict(DEFAULT_CATEGORY_RATES if category_rates is None else category_rates)
    ctx = {
        'law_index': index, 'law_articles': law_articles, 'excluded_names': names, 'excluded_numbers': numbers,
        'chain_exclusion': chain_exclusion, 'sample_rate': sample_rate, 'category_rates': rates, 'seed': seed,
        'max_judgments_per_file': max_judgments_per_file, 'ambiguity_days': ambiguity_days,
        'keep_procedural': keep_procedural, 'max_provisions': max_provisions,
        'context_chars': context_chars, 'facts_chars': facts_chars,
    }
    pool_rows, reasons, judgments = [], Counter(), Counter()
    bar = None
    if progress:
        try:
            from tqdm import tqdm
            bar = tqdm(total=len(files), desc='mine')
        except ImportError:
            pass
    with Pool(max(1, min(workers, len(files))), initializer=_init, initargs=(ctx,)) as pool:
        for found, why, counted in pool.imap_unordered(_mine_file, files):
            pool_rows.extend(found)
            reasons.update(why)
            judgments.update(counted)
            if bar:
                bar.update(1)
    if bar:
        bar.close()
    pool_rows.sort(key=lambda c: c['cand_id'])
    chosen = select(pool_rows, target, per_unit_cap, per_judgment_cap, seed)
    chosen.sort(key=lambda c: c['cand_id'])
    out_dir = paths.stage('mine')
    write_jsonl(out_dir / 'candidates.jsonl', chosen)
    if save_pool:
        write_jsonl(out_dir / 'pool.jsonl', pool_rows)
    stats = {
        'files': len(files), 'benchmark_files': len(paths.benchmark_files),
        'excluded_benchmark_judgments': len(names), 'excluded_case_numbers': len(numbers),
        'judgments': dict(judgments), 'citation_outcomes': dict(reasons.most_common()),
        'pool_candidates': len(pool_rows), 'selected': len(chosen),
        'pool_by_category': dict(Counter(c['category'] for c in pool_rows).most_common()),
        'selected_by_category': dict(Counter(c['category'] for c in chosen).most_common()),
        'selected_by_law': dict(Counter(c['law_key'] for c in chosen).most_common(40)),
        'selected_by_version_method': dict(Counter(c['version_method'] for c in chosen)),
        'distinct_units_selected': len({c['unit_id'] for c in chosen}),
        'excluded_benchmark_judgments': len(names), 'excluded_case_numbers': len(numbers),
        'params': {'target': target, 'sample_rate': sample_rate, 'category_rates': rates,
                   'per_unit_cap': per_unit_cap, 'per_judgment_cap': per_judgment_cap, 'seed': seed,
                   'ambiguity_days': ambiguity_days, 'keep_procedural': keep_procedural,
                   'max_provisions': max_provisions, 'context_chars': context_chars,
                   'max_judgments_per_file': max_judgments_per_file, 'chain_exclusion': chain_exclusion},
    }
    write_json(out_dir / 'stats.json', stats)
    return stats
