"""Rescore an existing JSONL run locally, without loading the corpus or models."""

import json
import os
import tempfile
from pathlib import Path

from .files import private_text_output
from .harness import ScoreAccumulator
from .io_utils import rows
from .results import update_result_scores


def rescore_results(source, output_folder=None):
    source = Path(source).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    folder = Path(output_folder).resolve() if output_folder else source.parent
    result_path = folder / 'rule_recall_results.jsonl'
    summary_path = folder / 'rule_recall_summary.jsonl'
    conversation_path = folder / 'rule_recall_conversations.jsonl'
    if source in (summary_path, conversation_path):
        raise ValueError('The input must be a per-sample results JSONL file')
    folder.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix='.rule_recall_results-',
                                                   suffix='.jsonl', dir=folder)
    os.close(descriptor)
    temporary = Path(temporary_name)
    accumulator = ScoreAccumulator()
    try:
        with private_text_output(temporary) as stream:
            for number, result in enumerate(rows(source), 1):
                for key in ('submitted_rule_ids', 'expected_answer', 'metrics', 'status'):
                    if key not in result:
                        raise ValueError(f'{source}: result {number} is missing {key!r}')
                if not isinstance(result['metrics'], dict):
                    raise ValueError(f'{source}: result {number} has invalid metrics')
                update_result_scores(result)
                result.pop('trace', None)
                result.pop('conversation', None)
                accumulator.add(result)
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
        summary = accumulator.summary()
        # Replace an in-place source only after the full input has been read and validated.
        os.replace(temporary, result_path)
        with private_text_output(summary_path) as stream:
            stream.write(json.dumps(summary, ensure_ascii=False) + '\n')
        return summary
    finally:
        temporary.unlink(missing_ok=True)
