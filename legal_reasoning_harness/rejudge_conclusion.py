"""Score saved judicial conclusions again without running the agent or loading the corpus."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from .conclusion_runner import (
    DEFAULT_JUDGE_PROMPT, ConclusionAccumulator, JudgeFailure, _judge,
    load_tasks, score_components,
)
from .files import private_text_output
from .rule_recall_runner import ChatClient


def _load_results(path):
    results, seen = [], set()
    with Path(path).open('r', encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_number}: invalid JSON: {exc}') from exc
            if not isinstance(result, dict) or not isinstance(result.get('id'), str):
                raise ValueError(f'{path}:{line_number}: missing result id')
            if result['id'] in seen:
                raise ValueError(f'{path}:{line_number}: duplicate result id {result["id"]!r}')
            seen.add(result['id'])
            results.append(result)
    if not results:
        raise ValueError(f'{path}: no saved results')
    return results


def _score_saved(result, task, judge, judge_prompt, judge_retries):
    updated = dict(result)
    for field in ('error', 'judge_response', 'judge_attempts'):
        updated.pop(field, None)
    updated['criterion_scores'] = None
    updated['score_components'] = None
    try:
        scores, raw, attempts = _judge(result['conclusion'], task, judge,
                                       judge_prompt, judge_retries)
        updated.update({
            'status': 'needs_review' if any(item['score'] is None for item in scores) else 'scored',
            'criterion_scores': scores,
            'score_components': score_components(scores),
            'judge_response': raw,
            'judge_attempts': attempts,
        })
    except Exception as exc:
        updated['status'] = 'judge_error'
        detail = f'{type(exc).__name__}: {exc}'
        if judge.api_key and judge.api_key != 'dummy':
            detail = detail.replace(judge.api_key, '<redacted>')
        updated['error'] = detail
        if isinstance(exc, JudgeFailure):
            updated['judge_response'] = exc.raw_response
            updated['judge_attempts'] = exc.attempts
    return updated


def rejudge_results(tasks_path, results_path, output_folder, *, judge_base_url,
                    judge_model, judge_api_key='dummy', judge_extra_body=None,
                    judge_max_tokens=4096, request_timeout=600, workers=1,
                    judge_retries=1, judge_prompt_path=DEFAULT_JUDGE_PROMPT,
                    rejudge_all=False, conversation_source=None,
                    show_progress=False):
    """Rejudge saved answers; keep original results and conversations untouched."""
    if not 1 <= workers <= 64 or min(judge_max_tokens, request_timeout) < 1 or judge_retries < 0:
        raise ValueError('workers must be 1..64; token/timeout positive; retries nonnegative')
    tasks_path, results_path, output_folder = map(Path, (tasks_path, results_path, output_folder))
    outputs = {name: output_folder / f'rule_conclusion_{name}.jsonl'
               for name in ('results', 'conversations', 'summary')}
    conversation_source = (Path(conversation_source) if conversation_source else
                           results_path.with_name('rule_conclusion_conversations.jsonl'))
    if output_folder.resolve() == results_path.parent.resolve():
        raise ValueError('Use a new output folder to preserve the original run')
    inputs = {tasks_path.resolve(), results_path.resolve()}
    if conversation_source.is_file():
        inputs.add(conversation_source.resolve())
    if any(path.resolve() in inputs for path in outputs.values()):
        raise ValueError('Output folder would overwrite the source tasks, results, or conversations')

    tasks = {row['doc_name']: row for row in load_tasks(tasks_path)}
    results = _load_results(results_path)
    for result in results:
        name = result['id']
        task = tasks.get(name)
        if task is None:
            raise ValueError(f'No task/rubric for saved result {name!r}')
        if (result.get('doc_name', name) != name or
                result.get('expected_answer') != task['expected_answer'] or
                result.get('category') != task['category']):
            raise ValueError(f'Saved result {name!r} does not match the task file')
        if not isinstance(result.get('conclusion'), str):
            raise ValueError(f'Saved result {name!r} has no conclusion text field')
    judge_prompt = Path(judge_prompt_path).read_text(encoding='utf-8').strip()
    if not judge_prompt:
        raise ValueError('Judge prompt must be nonempty')

    selected = [result for result in results if result['conclusion'].strip() and
                (rejudge_all or result.get('status') == 'judge_error')]
    judge = ChatClient(judge_base_url, judge_model, api_key=judge_api_key,
                       timeout=request_timeout, max_tokens=judge_max_tokens,
                       extra_body=judge_extra_body)
    rescored = {}
    with ThreadPoolExecutor(max_workers=workers) as pool, \
            tqdm(total=len(selected), desc='Rejudging', unit='case',
                 disable=not show_progress, dynamic_ncols=True) as progress:
        futures = {pool.submit(_score_saved, result, tasks[result['id']], judge,
                               judge_prompt, judge_retries): result['id']
                   for result in selected}
        for future in as_completed(futures):
            rescored[futures[future]] = future.result()
            progress.update(1)

    accumulator = ConclusionAccumulator()
    output_folder.mkdir(parents=True, exist_ok=True)
    with private_text_output(outputs['results']) as stream:
        for result in results:
            updated = rescored.get(result['id'], result)
            stream.write(json.dumps(updated, ensure_ascii=False) + '\n')
            accumulator.add(updated)
    if conversation_source.is_file():
        with conversation_source.open('r', encoding='utf-8') as source, \
                private_text_output(outputs['conversations']) as destination:
            shutil.copyfileobj(source, destination)
    summary = accumulator.summary()
    summary['rejudge'] = {
        'attempted': len(selected),
        'recovered': sum(rescored[row['id']]['status'] == 'scored' for row in selected),
        'still_unscored': sum(rescored[row['id']]['status'] != 'scored' for row in selected),
    }
    with private_text_output(outputs['summary']) as stream:
        stream.write(json.dumps(summary, ensure_ascii=False) + '\n')
    return summary
