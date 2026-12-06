"""Rejudging saved conclusions should never rerun the agent or require the corpus."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from legal_reasoning_harness.rejudge_conclusion import rejudge_results


def task(name):
    return {'doc_name': name, 'category': 'Civil',
            'input': {'facts_clean': 'A borrowed money from B.'},
            'expected_answer': 'A must repay B.',
            'rubrics': {'criteria': [{'criterion_id': 'C1',
                                     'description': 'Repayment duty',
                                     'evidence': 'A must repay B'}]}}


def score_text():
    return json.dumps({'criterion_scores': [{'criterion_id': 'C1', 'score': 2,
                                            'explanation': 'Correct',
                                            'reference_problem': None}]})


class FakeJudge:
    api_key = 'dummy'

    def __init__(self, response):
        self.response = response
        self.calls = []

    def complete(self, messages, *, tools=None):
        self.calls.append((messages, tools))
        return {'role': 'assistant', 'content': self.response}


class RepairingJudge(FakeJudge):
    def complete(self, messages, *, tools=None):
        self.calls.append((messages, tools))
        return {'role': 'assistant',
                'content': 'invalid' if len(self.calls) == 1 else score_text()}


class RejudgeTests(unittest.TestCase):
    def setup_files(self, root):
        tasks = root / 'tasks.jsonl'
        tasks.write_text(''.join(json.dumps(task(name)) + '\n'
                                 for name in ('scored', 'failed')), encoding='utf-8')
        source = root / 'original'
        source.mkdir()
        rows = [
            {'id': 'scored', 'doc_name': 'scored', 'category': 'Civil',
             'status': 'scored', 'conclusion': 'A must repay B.',
             'expected_answer': 'A must repay B.',
             'metrics': {'tool_calls': 1},
             'criterion_scores': json.loads(score_text())['criterion_scores'],
             'score_components': {'sample_score': 1.0}},
            {'id': 'failed', 'doc_name': 'failed', 'category': 'Civil',
             'status': 'judge_error', 'conclusion': 'A must repay B.',
             'expected_answer': 'A must repay B.',
             'metrics': {'tool_calls': 2},
             'criterion_scores': None, 'score_components': None,
             'error': 'Invalid judge JSON'},
        ]
        results = source / 'rule_conclusion_results.jsonl'
        results.write_text(''.join(json.dumps(row) + '\n' for row in rows),
                           encoding='utf-8')
        conversations = source / 'rule_conclusion_conversations.jsonl'
        conversations.write_text('{"id":"scored","messages":[],"tools":[]}\n',
                                 encoding='utf-8')
        prompt = root / 'judge.txt'
        prompt.write_text('Score the conclusion.', encoding='utf-8')
        return tasks, results, conversations, prompt

    def test_rejudges_only_failed_and_copies_conversations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks, results, conversations, prompt = self.setup_files(root)
            original = results.read_text(encoding='utf-8')
            judge = FakeJudge(score_text())
            with patch('legal_reasoning_harness.rejudge_conclusion.ChatClient',
                       return_value=judge):
                summary = rejudge_results(tasks, results, root / 'new',
                                          judge_base_url='http://localhost/v1',
                                          judge_model='judge', judge_prompt_path=prompt,
                                          workers=2, show_progress=True)
            self.assertEqual(len(judge.calls), 1)
            self.assertEqual(judge.calls[0][1], [])
            self.assertEqual(json.loads(judge.calls[0][0][1]['content'])['model_answer'],
                             'A must repay B.')
            self.assertEqual(summary['conclusion_score'], 1.0)
            self.assertEqual(summary['score_denominator'], 2)
            self.assertEqual(summary['rejudge'],
                             {'attempted': 1, 'recovered': 1, 'still_unscored': 0})
            self.assertTrue(summary['complete_score'])
            output = root / 'new'
            updated = [json.loads(line) for line in
                       (output / 'rule_conclusion_results.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(updated[0]['metrics']['tool_calls'], 1)
            self.assertEqual(updated[1]['metrics']['tool_calls'], 2)
            self.assertEqual(updated[1]['status'], 'scored')
            self.assertNotIn('error', updated[1])
            self.assertEqual(results.read_text(encoding='utf-8'), original)
            self.assertEqual((output / 'rule_conclusion_conversations.jsonl').read_text(encoding='utf-8'),
                             conversations.read_text(encoding='utf-8'))

    def test_invalid_judge_json_is_saved_for_debugging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks, results, _, prompt = self.setup_files(root)
            judge = FakeJudge('not JSON')
            with patch('legal_reasoning_harness.rejudge_conclusion.ChatClient',
                       return_value=judge):
                summary = rejudge_results(tasks, results, root / 'new',
                                          judge_base_url='http://localhost/v1',
                                          judge_model='judge', judge_prompt_path=prompt,
                                          judge_retries=1)
            self.assertEqual(len(judge.calls), 2)
            self.assertEqual(summary['rejudge']['still_unscored'], 1)
            updated = [json.loads(line) for line in
                       (root / 'new' / 'rule_conclusion_results.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(updated[1]['status'], 'judge_error')
            self.assertEqual(updated[1]['judge_response'], 'not JSON')
            self.assertEqual(updated[1]['judge_attempts'], 2)

    def test_judge_retry_receives_format_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks, results, _, prompt = self.setup_files(root)
            judge = RepairingJudge('')
            with patch('legal_reasoning_harness.rejudge_conclusion.ChatClient',
                       return_value=judge):
                summary = rejudge_results(tasks, results, root / 'new',
                                          judge_base_url='http://localhost/v1',
                                          judge_model='judge', judge_prompt_path=prompt,
                                          judge_retries=1)
            self.assertEqual(summary['rejudge']['recovered'], 1)
            self.assertIn('failed format validation', judge.calls[1][0][-1]['content'])

    def test_rejudge_all_sends_previous_scored_answers_to_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks, results, _, prompt = self.setup_files(root)
            judge = FakeJudge(score_text())
            with patch('legal_reasoning_harness.rejudge_conclusion.ChatClient',
                       return_value=judge):
                summary = rejudge_results(tasks, results, root / 'new',
                                          judge_base_url='http://localhost/v1',
                                          judge_model='judge', judge_prompt_path=prompt,
                                          rejudge_all=True)
            self.assertEqual(len(judge.calls), 2)
            self.assertEqual(summary['rejudge']['attempted'], 2)

    def test_output_cannot_replace_original_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks, results, _, prompt = self.setup_files(root)
            with self.assertRaisesRegex(ValueError, 'new output folder'):
                rejudge_results(tasks, results, results.parent,
                                judge_base_url='http://localhost/v1',
                                judge_model='judge', judge_prompt_path=prompt)

    def test_mismatched_task_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks, results, _, prompt = self.setup_files(root)
            wrong = [task('scored'), task('failed')]
            wrong[1]['expected_answer'] = 'Different answer'
            tasks.write_text(''.join(json.dumps(row) + '\n' for row in wrong),
                             encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                rejudge_results(tasks, results, root / 'new',
                                judge_base_url='http://localhost/v1',
                                judge_model='judge', judge_prompt_path=prompt)
            self.assertFalse((root / 'new').exists())


if __name__ == '__main__':
    unittest.main()
