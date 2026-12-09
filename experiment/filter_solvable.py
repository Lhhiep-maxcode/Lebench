"""Keep samples whose every gold label is feasible at each search cutoff."""

import argparse
import json
from pathlib import Path

from legal_reasoning_harness.files import private_text_output
from legal_reasoning_harness.io_utils import rows


def load_results(path, *, allow_truncated_tail=False):
    """Validate saved labels; never silently ignore a malformed result row."""
    path = Path(path)
    results, ids, truncated_line = [], set(), None
    size = path.stat().st_size
    with path.open('rb') as stream:
        for line_number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw.decode('utf-8-sig'))
            except (UnicodeError, json.JSONDecodeError) as exc:
                if allow_truncated_tail and not raw.endswith(b'\n') and stream.tell() == size:
                    truncated_line = line_number
                    break
                raise ValueError(f'{path}:{line_number}: malformed JSONL row: {exc}') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_number}: expected an object')
            raw_id = row.get('sample_id')
            sample_id = str(raw_id) if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool) else ''
            if not sample_id or sample_id in ids:
                raise ValueError(f'{path}:{line_number}: missing or duplicate sample_id {sample_id!r}')
            ids.add(sample_id)
            expected, labels = row.get('expected_answer'), row.get('citations')
            if not isinstance(expected, list) or not isinstance(labels, list) or len(expected) != len(labels):
                raise ValueError(f'{path}:{line_number}: expected_answer and citations do not align')
            for index, (citation, label) in enumerate(zip(expected, labels)):
                if not isinstance(label, dict) or label.get('index') != index or label.get('citation') != citation:
                    raise ValueError(f'{path}:{line_number}: label {index} does not match expected_answer')
                flags = label.get('feasible_at', {'1': label.get('feasible')})
                if not isinstance(flags, dict) or not flags or any(
                        not isinstance(k, str) or not k.isdigit() or int(k) < 1 or
                        type(v) is not int or v not in (0, 1)
                        for k, v in flags.items()):
                    raise ValueError(f'{path}:{line_number}: invalid feasible_at for label {index}')
                if '1' in flags and label.get('feasible') != flags['1']:
                    raise ValueError(f'{path}:{line_number}: @1 feasibility differs from feasible_at')
            results.append(row)
    if not results:
        raise ValueError(f'{path}: no complete result rows')
    return results, truncated_line


def _cutoffs(results, requested):
    available = None
    for result in results:
        for label in result['citations']:
            flags = label.get('feasible_at', {'1': label.get('feasible')})
            keys = {int(k) for k in flags}
            if available is None:
                available = keys
            elif available != keys:
                raise ValueError('Result labels have inconsistent @k cutoffs')
    if not available:
        raise ValueError('No citation labels in the results')
    ks = sorted(available) if requested is None else list(requested)
    if not ks or len(ks) != len(set(ks)) or any(type(k) is not int or k not in available for k in ks):
        raise ValueError(f'Requested cutoffs must be distinct and present in all labels: {sorted(available)}')
    return ks


def _tasks_by_id(dataset):
    tasks = {}
    for row in rows(dataset):
        raw_id = row.get('id')
        sample_id = str(raw_id) if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool) else ''
        if not sample_id or sample_id in tasks:
            raise ValueError(f'{dataset}: missing or duplicate task id {sample_id!r}')
        tasks[sample_id] = row
    return tasks


def filter_samples(results_path, output_dir, *, dataset=None, ks=None,
                   allow_truncated_tail=False):
    """Write one original-task or result-row subset per cutoff after validation."""
    results, truncated_line = load_results(results_path,
                                           allow_truncated_tail=allow_truncated_tail)
    ks = _cutoffs(results, ks)
    tasks = _tasks_by_id(dataset) if dataset is not None else None
    if tasks is not None:
        for result in results:
            sample_id = str(result['sample_id'])
            if sample_id not in tasks or tasks[sample_id].get('expected_answer') != result['expected_answer']:
                raise ValueError(f'{sample_id}: results do not match the supplied task dataset')
        if len(tasks) != len(results) and truncated_line is None:
            raise ValueError('Task dataset and results have different sample counts')

    output_dir = Path(output_dir)
    paths = {k: output_dir / f'solvable_samples_at{k}.jsonl' for k in ks}
    summary_path = output_dir / 'solvability_filter_summary.json'
    inputs = {Path(results_path).resolve()}
    if dataset is not None:
        inputs.add(Path(dataset).resolve())
    if any(path.resolve() in inputs for path in (*paths.values(), summary_path)):
        raise ValueError('Output would overwrite an input file')
    output_dir.mkdir(parents=True, exist_ok=True)

    by_k = {}
    for k, path in paths.items():
        kept, removed = [], []
        for result in results:
            flags = [label.get('feasible_at', {'1': label.get('feasible')})[str(k)]
                     for label in result['citations']]
            (kept if all(flags) else removed).append(result)
        temp = path.with_suffix('.jsonl.tmp')
        with private_text_output(temp) as stream:
            for result in kept:
                row = tasks[str(result['sample_id'])] if tasks is not None else result
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        temp.replace(path)
        by_k[str(k)] = {'kept_samples': len(kept), 'removed_samples': len(removed),
                        'kept_labels': sum(len(row['citations']) for row in kept),
                        'removed_sample_ids': [row['sample_id'] for row in removed],
                        'output': str(path)}

    summary = {'row_source': 'original_dataset' if tasks is not None else 'solvability_results',
               'processed_samples': len(results), 'dataset_samples': len(tasks) if tasks is not None else None,
               'partial': truncated_line is not None,
               'truncated_tail_line': truncated_line,
               'cutoffs': ks, 'by_k': by_k}
    temp = summary_path.with_suffix('.json.tmp')
    with private_text_output(temp) as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    temp.replace(summary_path)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True,
                        help='Completed solvability_results.jsonl')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dataset', type=Path,
                        help='Matching original Rule Recall JSONL; if omitted, output filtered result rows')
    parser.add_argument('--ks', type=int, nargs='+',
                        help='Cutoffs to export (default: all cutoffs present in the results)')
    parser.add_argument('--allow-truncated-tail', action='store_true',
                        help='Export only complete rows if the final JSONL line was torn')
    args = parser.parse_args(argv)
    try:
        summary = filter_samples(args.results, args.output_dir, dataset=args.dataset,
                                 ks=args.ks, allow_truncated_tail=args.allow_truncated_tail)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({'processed_samples': summary['processed_samples'],
                      'partial': summary['partial'],
                      'kept_by_k': {k: v['kept_samples'] for k, v in summary['by_k'].items()}},
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
