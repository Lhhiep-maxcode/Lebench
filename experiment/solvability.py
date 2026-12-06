"""Label-level Rule Recall harness solvability verification, without an LLM."""

import argparse
import hashlib
import json
import os
import re
import sys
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


def verify_label(entry, citation, index, sample_id, session, search_cache, get_cache, workspace_root):
    docs = entry.get('location', {}).get('docs', {})
    title, rule_id = docs.get('title'), docs.get('lawId')
    rule_id = str(rule_id) if rule_id is not None else None
    failures = []
    search = {'input': {'query': title, 'top_k': 1}, 'ground_truth': {'title': title},
              'output': {'title': None, 'document_id': None}, 'success': 0}
    if not isinstance(title, str) or not title.strip():
        failures.append(_failure('search', 'missing_expected_title'))
    else:
        if title not in search_cache:
            try:
                search_cache[title] = session.dispatch('search_legal_rules',
                                                       {'query': title, 'top_k': 1})['results']
            except Exception as exc:
                raise InfrastructureError(f'{sample_id}[{index}] search_legal_rules: {exc}') from exc
        hits = search_cache[title]
        if not isinstance(hits, list) or any(not isinstance(hit, dict) for hit in hits):
            raise InfrastructureError(f'{sample_id}[{index}] search_legal_rules returned malformed results')
        hit = hits[0] if hits else {}
        search['output'] = {'title': hit.get('title'), 'document_id': hit.get('id')}
        search['success'] = int(hit.get('title') == title)
        if not search['success']:
            failures.append(_failure('search', 'no_result' if not hits else 'title_mismatch'))

    article, pattern = article_heading_pattern(citation)
    get = {'input': {'rule_id': rule_id}, 'expected_article': article,
           'regex_pattern': pattern, 'matched_article_heading': None,
           'matched_content': None, 'output': {'document_id': None, 'content_preview': None},
           'success': 0}
    if rule_id is None:
        failures.append(_failure('get', 'missing_ground_truth_document_id'))
    else:
        if rule_id not in get_cache:
            try:
                get_cache[rule_id] = session.dispatch('get_legal_rule', {'rule_id': rule_id})
            except ValueError as exc:
                if str(exc) == 'Unknown rule_id':
                    get_cache[rule_id] = None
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
    feasible = search['success'] * get['success'] * submit['success']
    return {'index': index, 'citation': citation, 'ground_truth_status': entry.get('status'),
            'search': search, 'get': get,
            'submit': submit, 'feasible': feasible, 'failure_reasons': failures}


def summarize(results):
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
            for tool in ('search', 'get', 'submit'):
                success = label[tool]['success']
                counts[f'{tool}_success'] += success
                counts[f'{tool}_failure'] += 1 - success
            for failure in label['failure_reasons']:
                reasons[failure['tool']][failure['reason']] += 1
    total = counts['labels']
    return {'LDR@1': counts['search_success'] / total if total else None,
            'RAR': counts['get_success'] / total if total else None,
            'SCR': counts['submit_success'] / total if total else None,
            'HSR@1': counts['feasible'] / total if total else None,
            'total_samples': counts['samples'], 'total_gold_citation_occurrences': total,
            'tool_counts': {tool: {'success': counts[f'{tool}_success'],
                                   'failed': counts[f'{tool}_failure']}
                            for tool in ('search', 'get', 'submit')},
            'feasible_ground_truth_citations': feasible,
            'infeasible_ground_truth_citations': infeasible,
            'failure_statistics': {tool: dict(sorted(values.items())) for tool, values in reasons.items()}}


def run(dataset, output_dir, database, *, resume=False, progress=False, config=None):
    dataset, output_dir = Path(dataset), Path(output_dir)
    tasks = _tasks(dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / 'solvability_results.jsonl'
    summary_path = output_dir / 'solvability_summary.json'
    meta_path = output_dir / 'solvability_checkpoint_meta.json'
    metadata = {'dataset_sha256': _sha256(dataset),
                'verifier_sha256': _sha256(__file__),
                'tool_dispatch_sha256': _sha256(ToolSession.dispatch.__code__.co_filename),
                'scorer_sha256': _sha256(score_submission.__code__.co_filename),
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
    search_cache, get_cache = {}, {}
    session = ToolSession(database, output_dir / 'tool_workspaces', 'solvability-shared')
    with results_path.open('a', encoding='utf-8') as stream, \
            tqdm(total=len(tasks), initial=len(completed), desc='Solvability', unit='sample',
                 disable=not progress) as bar:
        for task in tasks[len(completed):]:
            sample_id = str(task['id'])
            labels = [verify_label(entry, citation, index, sample_id, session,
                                   search_cache, get_cache, output_dir / 'tool_workspaces')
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
    summary = summarize(completed)
    temp = summary_path.with_suffix('.json.tmp')
    with private_text_output(temp) as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    temp.replace(summary_path)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('input/rule_recall.jsonl'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--corpus-dir', type=Path, default=Path('input/vietnamese-legal-corpus'))
    parser.add_argument('--embedding-base-url', required=True)
    parser.add_argument('--embedding-model', help='Default: corpus manifest embedding_model')
    parser.add_argument('--embedding-api-key-env', default='EMBEDDING_API_KEY')
    parser.add_argument('--request-timeout', type=int, default=120)
    parser.add_argument('--search-threads', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args(argv)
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
                          resume=args.resume, progress=args.progress, config=config)
    except InfrastructureError as exc:
        print(f'INFRASTRUCTURE ERROR: {exc}\nCompleted samples remain checkpointed. Retry with --resume.',
              file=sys.stderr)
        return 2
    print(json.dumps({key: summary[key] for key in ('total_samples', 'total_gold_citation_occurrences',
                                                   'LDR@1', 'RAR', 'SCR', 'HSR@1')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
