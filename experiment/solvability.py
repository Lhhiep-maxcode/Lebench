"""Label-level Rule Recall harness solvability verification, without an LLM."""

import argparse
import difflib
import gzip
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from legal_reasoning_harness.citation_scoring import score_submission
from legal_reasoning_harness.files import private_text_output
from legal_reasoning_harness.harness import ToolSession
from legal_reasoning_harness.io_utils import rows


class InfrastructureError(RuntimeError):
    """A tool or backing service failed; the label's feasibility is unresolved."""


ARTICLE = re.compile(r'\bĐiều[ \t]+(?P<number>\d+[a-z]?)(?![0-9A-Za-z])', re.I)


def fold(value):
    text = unicodedata.normalize('NFKD', str(value).upper().replace('Đ', 'D').replace('Ð', 'D'))
    return ''.join(char for char in text if not unicodedata.combining(char))


def number_key(value):
    """Normalize spacing, case and Vietnamese diacritics in legal document numbers."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = fold(value).replace('–', '-').replace('—', '-')
    text = re.sub(r'^\s*SO\s*:?', '', text)
    return re.sub(r'\s+', '', text).strip('.,;:') or None


def title_key(value):
    return re.sub(r'[^A-Z0-9]+', ' ', fold(value)).strip()


class NumberIndex:
    """Map gold document numbers to corpus IDs; resolve search hits by corpus metadata."""

    def __init__(self, database, by_number):
        self.database = database
        self.by_number = by_number
        self._hit_numbers = {item['id']: key for key, items in by_number.items()
                             for item in items}

    @classmethod
    def from_corpus(cls, database, required_numbers, cache_path, fingerprint, *, resume=False,
                    progress=False):
        cache_path = Path(cache_path)
        if resume and cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding='utf-8'))
            if cached.get('fingerprint') != fingerprint:
                raise ValueError('Document-number index does not match this dataset or corpus')
            return cls(database, cached['by_number'])
        by_number = {key: [] for key in required_numbers}
        # id_map titles are already in memory. They usually contain the official
        # number; verify short-listed rows against the actual corpus metadata.
        if required_numbers:
            pattern = re.compile(r'(?<![A-Z0-9])(?:' + '|'.join(
                re.escape(key) for key in sorted(required_numbers, key=len, reverse=True)) +
                r')(?![A-Z0-9])')
            for identifier, title in tqdm(zip(database.ids, database.titles),
                                          total=len(database.ids), desc='Indexing document numbers',
                                          unit='doc', disable=not progress):
                if not title or not pattern.search(fold(title)):
                    continue
                try:
                    row = database._row(identifier)
                except Exception as exc:
                    raise InfrastructureError(f'Cannot inspect document {identifier}: {exc}') from exc
                key = number_key(row.get('so_ky_hieu'))
                if key in by_number:
                    by_number[key].append({'id': identifier, 'title': row.get('title'),
                                           'number': row.get('so_ky_hieu')})
        missing = {key for key, items in by_number.items() if not items}
        # Some corpus titles omit their number. Scan full metadata only if a
        # required number could not be found through the title index.
        if missing:
            position = 0
            try:
                with tqdm(total=len(database.ids), desc='Scanning unindexed numbers',
                          unit='doc', disable=not progress) as bar:
                    for shard in range((len(database.ids) + database.shard_rows - 1) // database.shard_rows):
                        path = database.directory / 'data' / f'train-{shard:05d}.jsonl.gz'
                        with gzip.open(path, 'rt', encoding='utf-8') as stream:
                            for line in stream:
                                try:
                                    row = json.loads(line)
                                    identifier = str(row['id'])
                                    if identifier != database.ids[position]:
                                        raise ValueError('Shard ID differs from id_map.jsonl')
                                except (ValueError, KeyError, IndexError) as exc:
                                    raise InfrastructureError(
                                        f'Invalid corpus shard {path}, row {position}: {exc}') from exc
                                key = number_key(row.get('so_ky_hieu'))
                                if key in missing:
                                    by_number[key].append({'id': identifier, 'title': row.get('title'),
                                                           'number': row.get('so_ky_hieu')})
                                position += 1
                                bar.update(1)
            except (OSError, UnicodeError) as exc:
                raise InfrastructureError(f'Cannot scan corpus shards: {exc}') from exc
            if position != len(database.ids):
                raise InfrastructureError('Corpus shards and ID map have different row counts')
        payload = {'fingerprint': fingerprint, 'by_number': by_number}
        temp = cache_path.with_suffix('.json.tmp')
        with private_text_output(temp) as stream:
            json.dump(payload, stream, ensure_ascii=False)
        temp.replace(cache_path)
        return cls(database, by_number)

    def returned_number(self, rule_id):
        rule_id = str(rule_id)
        if rule_id in self._hit_numbers:
            return self._hit_numbers[rule_id]
        try:
            row = self.database._row(rule_id)
        except Exception as exc:
            raise InfrastructureError(f'Cannot inspect search hit {rule_id}: {exc}') from exc
        key = number_key(row.get('so_ky_hieu'))
        self._hit_numbers[rule_id] = key
        return key

    def resolve(self, number, expected_title):
        key = number_key(number)
        if key is None:
            return None, 'missing_ground_truth_document_number', []
        matches = self.by_number.get(key, [])
        ids = [item['id'] for item in matches]
        if not matches:
            return None, 'document_number_not_found', ids
        if len(matches) == 1:
            return ids[0], None, ids
        expected = title_key(expected_title)
        scores = sorted(((difflib.SequenceMatcher(None, expected, title_key(item['title'])).ratio(),
                          item['id']) for item in matches), reverse=True)
        if scores[0][0] >= 0.55 and scores[0][0] - scores[1][0] >= 0.08:
            return scores[0][1], None, ids
        return None, 'ambiguous_document_number', ids


def article_heading_pattern(citation):
    """Match a standalone Vietnamese article heading, including letter suffixes."""
    found = ARTICLE.search(citation)
    if not found:
        return None, None
    number = found.group('number')
    pattern = (r'(?im)^[^\S\r\n]*(?:#{1,6}[^\S\r\n]*)?'
               r'(?P<article>Điều[^\S\r\n]+' + re.escape(number) + r')'
               r'(?![0-9A-Za-z])(?:[^\S\r\n]*[.:\-–]|[^\S\r\n]*(?=\r?$))')
    return 'Điều ' + number, pattern


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _tasks(path):
    tasks, seen = list(rows(path)), set()
    for row in tasks:
        sample_id = str(row.get('id', ''))
        if not sample_id or sample_id in seen:
            raise ValueError(f'Missing or duplicate sample id: {sample_id!r}')
        seen.add(sample_id)
        gold, documents = row.get('expected_answer'), row.get('document')
        if not isinstance(gold, list) or not isinstance(documents, list) or len(gold) != len(documents):
            raise ValueError(f'{sample_id}: expected_answer and document must align')
        for index, (citation, entry) in enumerate(zip(gold, documents)):
            if not isinstance(citation, str) or not isinstance(entry, dict) or entry.get('citation') != citation:
                raise ValueError(f'{sample_id}: citation at index {index} does not align')
    return tasks


def _checkpoint(path, tasks):
    """Load complete sample rows and discard only a torn final JSONL line."""
    completed = []
    if not path.exists():
        return completed
    with path.open('rb+') as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                stream.truncate(start)
                break
            try:
                item = json.loads(line)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f'Corrupt checkpoint at byte {start}: {exc}') from exc
            index = len(completed)
            if index >= len(tasks) or item.get('sample_id') != str(tasks[index]['id']) or \
                    item.get('expected_answer') != tasks[index]['expected_answer'] or \
                    len(item.get('citations', [])) != len(tasks[index]['document']):
                raise ValueError(f'Checkpoint does not match dataset at sample {index}')
            completed.append(item)
    return completed


def _failure(tool, reason):
    return {'tool': tool, 'reason': reason}


def verify_label(entry, citation, index, sample_id, session, search_cache, get_cache,
                 workspace_root, number_index, search_ks=(1, 5, 10)):
    docs = entry.get('location', {}).get('docs', {})
    title, number = docs.get('title'), docs.get('number')
    rule_id, resolution_error, candidate_ids = number_index.resolve(number, title)
    failures = []
    max_k = max(search_ks)
    search = {'input': {'query': title, 'top_k': max_k},
              'ground_truth': {'title': title, 'number': number},
              'output': {'title': None, 'document_id': None, 'number': None,
                         'hits': []},
              'match_basis': 'corpus_document_number', 'success': 0,
              'success_at': {str(k): 0 for k in search_ks},
              'first_match_rank': None}
    if not isinstance(title, str) or not title.strip():
        failures.append(_failure('search', 'missing_expected_title'))
    else:
        cache_key = (title, max_k)
        if cache_key not in search_cache:
            try:
                search_cache[cache_key] = session.dispatch('search_legal_rules',
                                                           {'query': title, 'top_k': max_k})['results']
            except Exception as exc:
                raise InfrastructureError(f'{sample_id}[{index}] search_legal_rules: {exc}') from exc
        hits = search_cache[cache_key]
        if not isinstance(hits, list) or any(not isinstance(hit, dict) for hit in hits):
            raise InfrastructureError(f'{sample_id}[{index}] search_legal_rules returned malformed results')
        if len(hits) > max_k:
            raise InfrastructureError(f'{sample_id}[{index}] search_legal_rules returned too many hits')
        expected_number = number_key(number)
        ranked_hits = []
        for rank, hit in enumerate(hits, 1):
            if hit.get('id') is None:
                raise InfrastructureError(f'{sample_id}[{index}] search_legal_rules returned a hit without an ID')
            returned_number = number_index.returned_number(hit['id'])
            matched = int(expected_number is not None and returned_number == expected_number)
            ranked_hits.append({'rank': rank, 'title': hit.get('title'),
                                'document_id': hit['id'], 'number': returned_number,
                                'matches_gold': matched})
            if matched and search['first_match_rank'] is None:
                search['first_match_rank'] = rank
        top = ranked_hits[0] if ranked_hits else {}
        search['output'] = {'title': top.get('title'), 'document_id': top.get('document_id'),
                            'number': top.get('number'), 'hits': ranked_hits}
        search['success_at'] = {str(k): int(search['first_match_rank'] is not None and
                                            search['first_match_rank'] <= k) for k in search_ks}
        search['success'] = search['success_at']['1']
        if not search['success']:
            reason = ('no_result' if not hits else
                      'missing_ground_truth_document_number' if expected_number is None else
                      'gold_below_rank_1' if search['first_match_rank'] is not None else
                      'returned_document_number_missing' if top.get('number') is None else
                      'document_number_mismatch')
            failures.append(_failure('search', reason))

    article, pattern = article_heading_pattern(citation)
    get = {'input': {'document_number': number, 'rule_id': rule_id},
           'source_law_id': docs.get('lawId'),
           'candidate_document_ids': candidate_ids, 'expected_article': article,
           'regex_pattern': pattern, 'matched_article_heading': None,
           'matched_content': None, 'output': {'document_id': None, 'content_preview': None},
           'success': 0}
    if rule_id is None:
        failures.append(_failure('get', resolution_error))
    else:
        if rule_id not in get_cache:
            try:
                get_cache[rule_id] = session.dispatch('get_legal_rule', {'rule_id': rule_id})
            except ValueError as exc:
                if str(exc) == 'Unknown rule_id':
                    raise InfrastructureError(
                        f'{sample_id}[{index}] mapped document ID {rule_id} vanished from corpus') from exc
                else:
                    raise InfrastructureError(f'{sample_id}[{index}] get_legal_rule: {exc}') from exc
            except Exception as exc:
                raise InfrastructureError(f'{sample_id}[{index}] get_legal_rule: {exc}') from exc
        response = get_cache[rule_id]
        if response is None:
            failures.append(_failure('get', 'document_id_not_found'))
        else:
            if not isinstance(response, dict):
                raise InfrastructureError(f'{sample_id}[{index}] get_legal_rule returned malformed response')
            content = response.get('full_content')
            get['output'] = {'document_id': response.get('rule_id'),
                             'content_preview': content[:250] if isinstance(content, str) else None}
            if response.get('rule_id') != rule_id:
                failures.append(_failure('get', 'document_id_mismatch'))
            elif not isinstance(content, str) or not content.strip():
                failures.append(_failure('get', 'empty_document_content'))
            elif entry.get('status') == 'whole_document':
                get['success'] = 1
            elif article is None:
                failures.append(_failure('get', 'article_not_in_citation'))
            else:
                match = re.search(pattern, content)
                if match:
                    get['matched_article_heading'] = match.group('article')
                    line_end = content.find('\n', match.start())
                    get['matched_content'] = content[match.start():line_end if line_end >= 0 else len(content)].strip()
                    get['success'] = 1
                else:
                    failures.append(_failure('get', 'article_heading_not_found'))

    # Each singleton submission gets its own ToolSession and scoring context.
    # submit_rules does not use files; a fresh session object isolates its state.
    submission_session = ToolSession(session.database, workspace_root, 'solvability-singleton-submit')
    try:
        submitted = submission_session.dispatch('submit_rules', {'rule_ids': [citation]})
        actual = submitted['submitted_rule_ids']
    except ValueError as exc:
        actual, score = [], {'precision': None, 'recall': None, 'f1': None, 'scored': False}
        failures.append(_failure('submit', f'invalid_submission: {exc}'))
    except Exception as exc:
        raise InfrastructureError(f'{sample_id}[{index}] submit_rules: {exc}') from exc
    else:
        try:
            score = score_submission(actual, [citation])
        except Exception as exc:
            raise InfrastructureError(f'{sample_id}[{index}] submission scoring: {exc}') from exc
    submit = {'input': {'rule_ids': [citation]}, 'actual_submitted_citations': actual,
              'expected_citation': citation, 'precision': score['precision'],
              'recall': score['recall'], 'f1': score['f1'],
              'success': int(score['scored'] and all(score[k] == 1.0 for k in ('precision', 'recall', 'f1')))}
    if not submit['success'] and not any(f['tool'] == 'submit' for f in failures):
        failures.append(_failure('submit', 'unscorable_citation' if not score['scored'] else 'score_below_one'))
    feasible_at = {str(k): search['success_at'][str(k)] * get['success'] * submit['success']
                   for k in search_ks}
    feasible = feasible_at['1']
    return {'index': index, 'citation': citation, 'ground_truth_status': entry.get('status'),
            'search': search, 'get': get,
            'submit': submit, 'feasible': feasible, 'feasible_at': feasible_at,
            'failure_reasons': failures}


def summarize(results, search_ks=(1, 5, 10)):
    counts = Counter()
    reasons = {'search': Counter(), 'get': Counter(), 'submit': Counter()}
    feasible, infeasible = [], []
    for result in results:
        counts['samples'] += 1
        for label in result['citations']:
            counts['labels'] += 1
            ref = {'sample_id': result['sample_id'], 'index': label['index'],
                   'citation': label['citation']}
            (feasible if label['feasible'] else infeasible).append(ref)
            counts['feasible'] += label['feasible']
            for k in search_ks:
                counts[f'search_success_at_{k}'] += label['search']['success_at'][str(k)]
                counts[f'feasible_at_{k}'] += label['feasible_at'][str(k)]
            for tool in ('search', 'get', 'submit'):
                success = label[tool]['success']
                counts[f'{tool}_success'] += success
                counts[f'{tool}_failure'] += 1 - success
            for failure in label['failure_reasons']:
                reasons[failure['tool']][failure['reason']] += 1
    total = counts['labels']
    rates = {f'LDR@{k}': counts[f'search_success_at_{k}'] / total if total else None
             for k in search_ks}
    rates.update({f'HSR@{k}': counts[f'feasible_at_{k}'] / total if total else None
                  for k in search_ks})
    return {**rates, 'search_ks': list(search_ks),
            'RAR': counts['get_success'] / total if total else None,
            'SCR': counts['submit_success'] / total if total else None,
            'total_samples': counts['samples'], 'total_gold_citation_occurrences': total,
            'tool_counts': {tool: {'success': counts[f'{tool}_success'],
                                   'failed': counts[f'{tool}_failure']}
                            for tool in ('search', 'get', 'submit')},
            'feasible_ground_truth_citations': feasible,
            'infeasible_ground_truth_citations': infeasible,
            'failure_statistics': {tool: dict(sorted(values.items())) for tool, values in reasons.items()},
            'search_counts_at': {str(k): {'success': counts[f'search_success_at_{k}'],
                                           'failed': total - counts[f'search_success_at_{k}']}
                                 for k in search_ks}}


def write_failed_labels(results, path):
    """Atomically write one record per failed citation occurrence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    count = 0
    with private_text_output(temp) as stream:
        for result in results:
            for label in result['citations']:
                if label['feasible']:
                    continue
                feasible_at = label.get('feasible_at', {'1': label['feasible']})
                record = {'sample_id': result['sample_id'], 'index': label['index'],
                          'citation': label['citation'],
                          'search': label['search'], 'get': label['get'],
                          'submit': label['submit'],
                          'feasible_at': feasible_at,
                          'failed_at': [int(k) for k, ok in feasible_at.items() if not ok],
                          'failure_reasons': label['failure_reasons']}
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                count += 1
    temp.replace(path)
    return count


def run(dataset, output_dir, database, *, resume=False, progress=False, config=None,
        number_index=None, search_ks=(1, 5, 10)):
    search_ks = tuple(search_ks)
    if (not search_ks or any(type(k) is not int or not 1 <= k <= 20 for k in search_ks)
            or 1 not in search_ks or sorted(set(search_ks)) != list(search_ks)):
        raise ValueError('search_ks must be unique increasing integers in 1..20 and include 1')
    dataset, output_dir = Path(dataset), Path(output_dir)
    tasks = _tasks(dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / 'solvability_results.jsonl'
    failed_path = output_dir / 'solvability_failed_labels.jsonl'
    summary_path = output_dir / 'solvability_summary.json'
    meta_path = output_dir / 'solvability_checkpoint_meta.json'
    metadata = {'dataset_sha256': _sha256(dataset),
                'verifier_sha256': _sha256(__file__),
                'tool_dispatch_sha256': _sha256(ToolSession.dispatch.__code__.co_filename),
                'scorer_sha256': _sha256(score_submission.__code__.co_filename),
                'search_ks': list(search_ks),
                'config': config or {}}
    if results_path.exists() and not resume:
        raise ValueError(f'{results_path} exists; use --resume or a new output directory')
    if resume and results_path.exists():
        if not meta_path.is_file() or json.loads(meta_path.read_text(encoding='utf-8')) != metadata:
            raise ValueError('Checkpoint metadata differs from dataset or corpus settings')
        completed = _checkpoint(results_path, tasks)
    else:
        completed = []
        with private_text_output(meta_path) as stream:
            json.dump(metadata, stream)
        with private_text_output(results_path):
            pass
    if number_index is None:
        required = {number_key(entry['location']['docs'].get('number'))
                    for task in tasks for entry in task['document']}
        required.discard(None)
        number_index = NumberIndex.from_corpus(
            database, required, output_dir / 'solvability_number_index.json',
            metadata, resume=resume, progress=progress)
    search_cache, get_cache = {}, {}
    session = ToolSession(database, output_dir / 'tool_workspaces', 'solvability-shared')
    with results_path.open('a', encoding='utf-8') as stream, \
            tqdm(total=len(tasks), initial=len(completed), desc='Solvability', unit='sample',
                 disable=not progress) as bar:
        for task in tasks[len(completed):]:
            sample_id = str(task['id'])
            labels = [verify_label(entry, citation, index, sample_id, session,
                                   search_cache, get_cache, output_dir / 'tool_workspaces',
                                   number_index, search_ks)
                      for index, (entry, citation) in enumerate(zip(task['document'], task['expected_answer']))]
            result = {'sample_id': sample_id, 'expected_answer': task['expected_answer'],
                      'citations': labels,
                      'feasible_ground_truth_citations': [label['citation'] for label in labels if label['feasible']],
                      'infeasible_ground_truth_citations': [label['citation'] for label in labels if not label['feasible']]}
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
            completed.append(result)
            bar.update(1)
    summary = summarize(completed, search_ks)
    write_failed_labels(completed, failed_path)
    temp = summary_path.with_suffix('.json.tmp')
    with private_text_output(temp) as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    temp.replace(summary_path)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('input/rule_recall.jsonl'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--from-results', type=Path,
                        help='Export failed labels from saved results without running tools')
    parser.add_argument('--corpus-dir', type=Path, default=Path('input/vietnamese-legal-corpus'))
    parser.add_argument('--embedding-base-url')
    parser.add_argument('--embedding-model', help='Default: corpus manifest embedding_model')
    parser.add_argument('--embedding-api-key-env', default='EMBEDDING_API_KEY')
    parser.add_argument('--request-timeout', type=int, default=120)
    parser.add_argument('--search-threads', type=int, default=1)
    parser.add_argument('--search-ks', type=int, nargs='+', default=[1, 5, 10],
                        help='Search cutoffs to report (default: 1 5 10; max 20; include 1)')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args(argv)
    if args.from_results is not None:
        count = write_failed_labels(rows(args.from_results),
                                    args.output_dir / 'solvability_failed_labels.jsonl')
        print(f'Exported {count} failed labels to {args.output_dir / "solvability_failed_labels.jsonl"}')
        return 0
    if not args.embedding_base_url:
        parser.error('--embedding-base-url is required unless --from-results is used')
    if (1 not in args.search_ks or sorted(set(args.search_ks)) != args.search_ks
            or any(not 1 <= k <= 20 for k in args.search_ks)):
        parser.error('--search-ks must be unique increasing integers in 1..20 and include 1')
    if args.request_timeout < 1 or not 1 <= args.search_threads <= 8:
        parser.error('request-timeout must be positive and search-threads must be 1..8')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(args.search_threads)
    from legal_reasoning_harness.embedding import APIEmbedder
    from legal_reasoning_harness.hf_database import HFDocumentDatabase, require_corpus
    import faiss

    corpus_dir = require_corpus(args.corpus_dir)
    if args.output_dir.resolve().is_relative_to(corpus_dir.resolve()) or \
            args.dataset.resolve().is_relative_to(args.output_dir.resolve()):
        parser.error('Output directory must not contain the corpus or dataset')
    manifest_path = corpus_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    model = args.embedding_model or manifest['embedding_model']
    config = {'corpus_dir': str(corpus_dir.resolve()),
              'corpus_manifest_sha256': _sha256(manifest_path),
              'embedding_base_url': args.embedding_base_url, 'embedding_model': model}
    faiss.omp_set_num_threads(args.search_threads)
    embedder = APIEmbedder(args.embedding_base_url, model,
                           os.getenv(args.embedding_api_key_env, 'dummy'), args.request_timeout)
    try:
        with HFDocumentDatabase(corpus_dir, embedder) as database:
            summary = run(args.dataset, args.output_dir, database,
                          resume=args.resume, progress=args.progress, config=config,
                          search_ks=args.search_ks)
    except InfrastructureError as exc:
        print(f'INFRASTRUCTURE ERROR: {exc}\nCompleted samples remain checkpointed. Retry with --resume.',
              file=sys.stderr)
        return 2
    fields = ['total_samples', 'total_gold_citation_occurrences', 'RAR', 'SCR']
    fields += [f'{metric}@{k}' for metric in ('LDR', 'HSR') for k in args.search_ks]
    print(json.dumps({key: summary[key] for key in fields}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
