"""JSONL helpers and the resumable, concurrent LLM stage runner."""

import json
import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from .llm import LLMError, Usage

log = logging.getLogger(__name__)
RETRY_STATUSES = {'api_error'}


def read_jsonl(path):
    """Yield objects; blank and unparsable lines (e.g. a torn last line) are skipped."""
    path = Path(path)
    if not path.exists():
        return
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                log.warning('skipping unparsable line in %s', path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    count = 0
    with tmp.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
            count += 1
    tmp.replace(path)
    return count


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def latest_by_key(path, key):
    """Last record per key: an appended retry supersedes an earlier failed record."""
    records = {}
    for row in read_jsonl(path):
        if key in row:
            records[row[key]] = row
    return records


def append_line(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    handle.flush()


def run_llm_stage(items, key, worker, out_path, settings, limit=None, max_cost=None,
                  progress=False, desc='llm'):
    """Run ``worker(item) -> record`` concurrently and append records to ``out_path``.

    Resume: items whose latest record has a status other than ``api_error`` are
    skipped. ``limit`` caps how many pending items are sent in this call.
    ``max_cost`` (USD, needs prices in the settings) stops new submissions once
    the estimated spend of this call reaches it. A fatal error (bad key, unknown
    model) stops the stage instead of failing every item.
    Returns a summary dict.
    """
    if max_cost is not None and settings.cost(0, 0) is None:
        log.warning('--max-cost ignored: RGT_LLM_PRICE_INPUT_PER_M / RGT_LLM_PRICE_OUTPUT_PER_M are not set')
    done = latest_by_key(out_path, key)
    pending = [item for item in items
               if item[key] not in done or done[item[key]].get('status') in RETRY_STATUSES]
    skipped = len(items) - len(pending)
    if limit is not None:
        pending = pending[:max(0, limit)]
    usage, statuses = Usage(), {}
    stop_reason, fatal_message = None, None
    bar = None
    if progress:
        try:
            from tqdm import tqdm
            bar = tqdm(total=len(pending), desc=desc)
        except ImportError:
            bar = None
    started = time.time()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    queue = iter(pending)
    with ThreadPoolExecutor(max_workers=settings.concurrency) as pool, \
            open(out_path, 'a', encoding='utf-8') as handle:
        running = set()

        def submit_more():
            while stop_reason is None and len(running) < settings.concurrency * 2:
                item = next(queue, None)
                if item is None:
                    return
                running.add(pool.submit(_safe_call, worker, item, key))

        submit_more()
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                running.discard(future)
                record, call_usage, fatal = future.result()
                usage.merge(call_usage)
                record['usage'] = call_usage.as_dict()
                append_line(handle, record)
                statuses[record['status']] = statuses.get(record['status'], 0) + 1
                if bar:
                    bar.update(1)
                if fatal and stop_reason is None:
                    stop_reason, fatal_message = 'fatal_error', record.get('error')
                cost = settings.cost(usage.prompt_tokens, usage.completion_tokens)
                if max_cost is not None and cost is not None and cost >= max_cost and stop_reason is None:
                    stop_reason = 'max_cost_reached'
            submit_more()
    if bar:
        bar.close()
    cost = settings.cost(usage.prompt_tokens, usage.completion_tokens)
    summary = {
        'items_total': len(items), 'skipped_already_done': skipped, 'sent': sum(statuses.values()),
        'statuses': statuses, 'usage': usage.as_dict(),
        'estimated_cost_usd': round(cost, 4) if cost is not None else None,
        'seconds': round(time.time() - started, 1), 'stopped': stop_reason,
    }
    if fatal_message:
        summary['fatal_error'] = fatal_message
    return summary


def _safe_call(worker, item, key):
    try:
        record, usage = worker(item)
        return record, usage, False
    except LLMError as exc:
        return {key: item[key], 'status': 'api_error', 'error': str(exc)[:500]}, exc.usage, exc.fatal
