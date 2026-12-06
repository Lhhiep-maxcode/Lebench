"""Shared result scoring for live runs and offline rescoring."""

from .citation_scoring import score_submission


def update_result_scores(result):
    """Recompute article and document scores from saved gold and submissions."""
    score = score_submission(result['submitted_rule_ids'], result['expected_answer'])
    metrics = result['metrics']
    metrics.update({key: score[key] for key in
                    ('true_positives', 'predicted_count', 'gold_count',
                     'ignored_expected_count', 'scored')})
    for key in ('precision', 'recall', 'f1'):
        if score['scored']:
            metrics[key] = score[key]
        else:
            metrics.pop(key, None)
    if score['scored']:
        metrics['tool_call_efficiency'] = score['f1'] / max(1, metrics.get('work_calls', 0))
    else:
        metrics.pop('tool_call_efficiency', None)
    document = score['document_metrics'].copy()
    if document['scored']:
        document['tool_call_efficiency'] = document['f1'] / max(1, metrics.get('work_calls', 0))
    result.update({'correct_answers': score['correct_answers'],
                   'incorrect_answers': score['incorrect_answers'],
                   'document_metrics': document})
    return result
