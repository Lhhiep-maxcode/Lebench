"""Judicial conclusion agent, judge, scoring, and output tests."""

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from legal_reasoning_harness.conclusion_runner import (
    load_tasks, parse_judge_response, run_benchmark,
    run_task, score_components,
)
from test_hf_benchmark import FakeEmbedder, make_corpus


def sample(name='case'):
    return {'doc_name': name, 'category': 'Civil',
            'input': {'facts_clean': 'A borrowed money from B.',
                      'issues': ['Repayment'], 'rules': [{'context_text': 'Rule text'}],
                      'application': 'Application text'},
            'expected_answer': 'A must repay B.',
            'rubrics': {'criteria': [
                {'criterion_id': 'C1', 'description': 'Repayment duty',
                 'evidence': 'A must repay B'},
                {'criterion_id': 'C2', 'description': 'Legal basis',
                 'evidence': 'Applicable law'},
            ]}}


def judge_text():
    return json.dumps({'criterion_scores': [
        {'criterion_id': 'C1', 'score': 2, 'explanation': 'Correct duty',
         'reference_problem': None},
        {'criterion_id': 'C2', 'score': 1, 'explanation': 'Basis incomplete',
         'reference_problem': None},
    ]})


class ScriptedAgent:
    api_key = 'dummy'

    def __init__(self, use_tool=False):
        self.use_tool = use_tool
        self.requests = []

    def complete(self, messages, *, tools=None):
        self.requests.append((messages.copy(), tools))
        if self.use_tool and len(self.requests) == 1:
            return {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': 'call-1', 'type': 'function',
                 'function': {'name': 'add', 'arguments': '{"a": 1, "b": 2}'}}]}
        return {'role': 'assistant', 'content': 'A must repay B.',
                'reasoning_content': 'internal reasoning'}


class ScriptedJudge:
    api_key = 'dummy'

    def __init__(self):
        self.requests = []

    def complete(self, messages, *, tools=None):
        self.requests.append((messages.copy(), tools))
        return {'role': 'assistant', 'content': judge_text()}


class ConclusionRunnerTests(unittest.TestCase):
    def test_selected_rows_are_validated_and_full_run_catches_truncated_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tasks.jsonl'
            path.write_bytes((json.dumps(sample(), ensure_ascii=False) + '\n').encode() +
                             b'{"doc_name": "truncated"')
            self.assertEqual(len(load_tasks(path, limit=1)), 1)
            with self.assertRaisesRegex(ValueError, r':2: invalid UTF-8 or JSON'):
                load_tasks(path)

    def test_judge_scores_require_exact_rubric_and_null_means_unscored(self):
        criteria = sample()['rubrics']['criteria']
        parsed = parse_judge_response(judge_text(), criteria)
        self.assertEqual(score_components(parsed)['sample_score'], 0.75)
        parsed[1] = {'criterion_id': 'C2', 'score': None, 'explanation': 'Reference unclear',
                     'reference_problem': 'Missing source text'}
        self.assertIsNone(score_components(parsed)['sample_score'])
        with self.assertRaisesRegex(ValueError, 'score must be'):
            parse_judge_response(judge_text().replace('"score": 2', '"score": true'),
                                 criteria)
        with self.assertRaisesRegex(ValueError, 'rubric order'):
            parse_judge_response(judge_text().replace('"C1"', '"C2"', 1), criteria)

    def test_agent_can_use_tool_but_only_facts_are_in_its_prompt(self):
        agent, judge = ScriptedAgent(use_tool=True), ScriptedJudge()
        with tempfile.TemporaryDirectory() as tmp:
            result = run_task(sample(), None, agent, judge, skill='Skill instructions',
                              judge_prompt='Judge instructions', max_steps=3,
                              workspace_root=Path(tmp))
        self.assertEqual(result['status'], 'scored')
        self.assertEqual(result['score_components']['sample_score'], 0.75)
        self.assertEqual(result['metrics']['tool_calls'], 1)
        self.assertEqual(result['conversation']['messages'][1]['content'],
                         sample()['input']['facts_clean'])
        self.assertNotIn('A must repay B.', agent.requests[0][0][1]['content'])
        self.assertNotIn('submit_rules', {tool['function']['name'] for tool in agent.requests[0][1]})
        self.assertEqual(agent.requests[1][0][-1]['role'], 'tool')
        self.assertEqual(judge.requests[0][1], [])
        judge_payload = json.loads(judge.requests[0][0][1]['content'])
        self.assertEqual(judge_payload['expected_answer'], 'A must repay B.')
        self.assertEqual(judge_payload['rubrics'], sample()['rubrics'])
        self.assertEqual(result['conversation']['messages'][-1]['reasoning_content'],
                         'internal reasoning')

    def test_reference_problem_marks_sample_needs_review(self):
        class ReferenceJudge(ScriptedJudge):
            def complete(self, messages, *, tools=None):
                response = json.loads(judge_text())
                response['criterion_scores'][1] = {
                    'criterion_id': 'C2', 'score': None,
                    'explanation': 'Reference unclear',
                    'reference_problem': 'Gold source is incomplete'}
                return {'role': 'assistant', 'content': json.dumps(response)}

        with tempfile.TemporaryDirectory() as tmp:
            result = run_task(sample(), None, ScriptedAgent(), ReferenceJudge(),
                              skill='Skill instructions', judge_prompt='Judge instructions',
                              max_steps=1, workspace_root=Path(tmp))
        self.assertEqual(result['status'], 'needs_review')
        self.assertIsNone(result['score_components']['sample_score'])

    def test_full_run_saves_results_conversations_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / 'corpus'
            corpus.mkdir()
            make_corpus(corpus)
            tasks = root / 'tasks.jsonl'
            tasks.write_text(json.dumps(sample(), ensure_ascii=False) + '\n', encoding='utf-8')
            skill, prompt = root / 'skill.md', root / 'judge.txt'
            skill.write_text('Skill instructions', encoding='utf-8')
            prompt.write_text('Judge instructions', encoding='utf-8')
            with patch('legal_reasoning_harness.conclusion_runner.ChatClient',
                       side_effect=[ScriptedAgent(), ScriptedJudge()]), \
                    patch('legal_reasoning_harness.conclusion_runner.APIEmbedder',
                          return_value=FakeEmbedder()):
                summary = run_benchmark(tasks, root / 'run', corpus_dir=corpus,
                                        base_url='http://localhost/v1', model='agent',
                                        judge_base_url='http://localhost/v1',
                                        judge_model='judge',
                                        embedding_base_url='http://localhost/v1',
                                        skill_path=skill, judge_prompt_path=prompt,
                                        max_steps=1, limit=1)
            self.assertEqual(summary['conclusion_score'], 0.75)
            self.assertTrue(summary['complete_score'])
            result = json.loads((root / 'run' / 'rule_conclusion_results.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(result['criterion_scores'][0]['score'], 2)
            self.assertNotIn('conversation', result)
            conversation = json.loads((root / 'run' / 'rule_conclusion_conversations.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(conversation['id'], 'case')
            self.assertNotIn('submit_rules', {tool['function']['name'] for tool in conversation['tools']})
            self.assertEqual(json.loads((root / 'run' / 'rule_conclusion_summary.jsonl').read_text(encoding='utf-8')), summary)

    def test_two_workers_share_one_corpus_service(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append(request['model'])
                if request['model'] == 'agent':
                    message = {'role': 'assistant', 'content': 'A must repay B.'}
                else:
                    message = {'role': 'assistant', 'content': judge_text()}
                payload = json.dumps({'choices': [{'message': message}]}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                corpus = root / 'corpus'
                corpus.mkdir()
                make_corpus(corpus)
                tasks = root / 'tasks.jsonl'
                tasks.write_text(''.join(json.dumps(sample(str(i))) + '\n'
                                         for i in range(2)), encoding='utf-8')
                endpoint = f'http://127.0.0.1:{server.server_port}/v1'
                summary = run_benchmark(tasks, root / 'run', corpus_dir=corpus,
                                        base_url=endpoint, model='agent',
                                        judge_base_url=endpoint, judge_model='judge',
                                        embedding_base_url=endpoint,
                                        workers=2, max_steps=1,
                                        show_progress=True)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
        self.assertEqual(summary['statuses'], {'scored': 2})
        self.assertEqual(summary['score_denominator'], 2)
        self.assertEqual(calls.count('agent'), 2)
        self.assertEqual(calls.count('judge'), 2)


if __name__ == '__main__':
    unittest.main()
