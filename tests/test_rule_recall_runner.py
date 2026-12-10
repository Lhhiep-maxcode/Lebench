"""Native tool-call request and corpus-level runner tests."""

import argparse
import gzip
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from legal_reasoning_harness.__main__ import json_object, main
from legal_reasoning_harness.rule_recall_runner import (ChatClient, _assistant_message,
                                                run_benchmark, run_task)
from legal_reasoning_harness.context_management import request_tokens
from legal_reasoning_harness.rescore import rescore_results
from test_hf_benchmark import FakeChat, FakeEmbedder, make_corpus


class DirectRunnerTests(unittest.TestCase):
    def test_cli_rejects_output_budget_that_leaves_no_prompt_space(self):
        with self.assertRaises(SystemExit) as failure:
            main(['run-recall', '--base-url', 'http://localhost/v1',
                  '--model', 'mock', '--embedding-base-url', 'http://localhost/v1',
                  '--context-window', '131072', '--max-tokens', '128000'])
        self.assertEqual(failure.exception.code, 2)

    def test_reasoning_response_fields_are_preserved(self):
        self.assertEqual(_assistant_message({'content': '', 'reasoning_content': 'old'})[
            'reasoning_content'], 'old')

        class ReasoningChat(FakeChat):
            def complete(self, messages):
                response = super().complete(messages)
                response['reasoning'] = 'model reasoning'
                return response

        with tempfile.TemporaryDirectory() as tmp:
            result = run_task(
                {'id': 'reasoning', 'input': 'Find a law',
                 'expected_answer': ['Điều 114 Luật Tố tụng hành chính 2010']},
                None, ReasoningChat([('submit_rules', {'rule_ids': [
                    'Điều 114 Luật Tố tụng hành chính 2010']})]),
                workspace_root=Path(tmp))
        self.assertEqual(result['conversation']['messages'][2]['reasoning_content'],
                         'model reasoning')

    def test_extra_body_requires_json_booleans(self):
        self.assertEqual(json_object('{"chat_template_kwargs":{"enable_thinking":true}}'),
                         {'chat_template_kwargs': {'enable_thinking': True}})
        with self.assertRaisesRegex(argparse.ArgumentTypeError, 'lowercase true/false'):
            json_object('{"chat_template_kwargs":{"enable_thinking":True}}')

    def test_output_folder_cannot_overwrite_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / 'corpus'
            corpus.mkdir()
            make_corpus(corpus)
            output_folder = root / 'run'
            output_folder.mkdir()
            tasks = output_folder / 'rule_recall_results.jsonl'
            original = '{"id":"case"}\n'
            tasks.write_text(original, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Output folder must not overwrite'):
                run_benchmark(tasks, output_folder, corpus_dir=corpus,
                              workspace_root=root / 'work',
                              base_url='http://localhost/v1', model='mock',
                              embedding_base_url='http://localhost/v1')
            self.assertEqual(tasks.read_text(encoding='utf-8'), original)

    def test_chat_client_sends_native_tool_schemas(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                received.append(json.loads(body))
                response = ({'count': 17, 'max_model_len': 131072}
                            if self.path == '/tokenize' else
                            {'choices': [{'message': {
                                'role': 'assistant', 'content': '', 'tool_calls': []}}]})
                payload = json.dumps(response).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):
                pass

        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = ChatClient(f'http://127.0.0.1:{server.server_port}/v1', 'mock',
                                max_tokens=512)
            client.complete([{'role': 'user', 'content': 'Find a law', 'reasoning_content': ''}])
            client.complete([{'role': 'user', 'content': 'Score a chunk'}],
                            tools=[], max_tokens=128)
            for thinking in (True, False):
                configured = ChatClient(f'http://127.0.0.1:{server.server_port}/v1', 'mock',
                                        extra_body={'chat_template_kwargs': {
                                            'thinking': thinking}})
                configured.complete([{'role': 'user', 'content': 'Find a law'}])
            self.assertEqual(configured.count_tokens([{'role': 'user',
                                                       'content': 'Find a law'}]), 17)
            self.assertEqual(configured.max_model_len, 131072)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
        self.assertEqual(received[0]['max_tokens'], 512)
        names = {item['function']['name'] for item in received[0]['tools']}
        self.assertIn('check_relationship', names)
        self.assertIn('append_file', names)
        self.assertIn('submit_rules', names)
        self.assertEqual(len(names), 12)
        self.assertNotIn('reasoning_content', received[0]['messages'][0])
        self.assertNotIn('chat_template_kwargs', received[0])
        self.assertEqual(received[1]['max_tokens'], 128)
        self.assertNotIn('tools', received[1])
        self.assertIs(received[2]['chat_template_kwargs']['thinking'], True)
        self.assertIs(received[3]['chat_template_kwargs']['thinking'], False)
        self.assertEqual(received[2]['model'], 'mock')
        self.assertEqual(received[3]['tool_choice'], 'auto')
        self.assertIn('tools', received[4])
        self.assertEqual(received[4]['chat_template_kwargs'], {'thinking': False})
        self.assertTrue(received[4]['add_generation_prompt'])

    def test_chat_extra_body_cannot_override_tool_loop_fields(self):
        with self.assertRaisesRegex(ValueError, 'cannot override: messages'):
            ChatClient('http://localhost/v1', 'mock', extra_body={'messages': []})
        with self.assertRaisesRegex(ValueError, 'JSON object'):
            ChatClient('http://localhost/v1', 'mock', extra_body=['thinking'])

    def test_benchmark_loads_document_corpus_once_and_limits_faiss_threads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / 'corpus'
            corpus.mkdir()
            make_corpus(corpus)
            tasks = root / 'tasks.jsonl'
            tasks.write_text(json.dumps({'id': 'case', 'input': 'Find relevant law',
                                         'expected_answer': [
                                             'Điều 114 Luật Tố tụng hành chính 2010']},
                                        ensure_ascii=False) + '\n', encoding='utf-8')
            scripted = FakeChat([
                ('search_legal_rules', {'query': 'tố tụng hành chính', 'top_k': 1}),
                ('submit_rules', {'rule_ids': ['Điều 114 Luật Tố tụng hành chính 2010']}),
            ])
            with patch('legal_reasoning_harness.rule_recall_runner.ChatClient', return_value=scripted), \
                    patch('legal_reasoning_harness.rule_recall_runner.APIEmbedder',
                          return_value=FakeEmbedder()) as embedder_class, \
                    patch('legal_reasoning_harness.rule_recall_runner.faiss.omp_set_num_threads') as set_threads, \
                    patch('legal_reasoning_harness.rule_recall_runner.tqdm') as progress:
                output_folder = root / 'run'
                summary = run_benchmark(tasks, output_folder, corpus_dir=corpus,
                                        base_url='http://localhost/v1',
                                        model='mock', search_threads=1,
                                        show_progress=True)
            self.assertEqual(progress.call_args.kwargs['total'], 1)
            progress.return_value.__enter__.return_value.update.assert_called_once_with(1)
            set_threads.assert_called_once_with(1)
            self.assertEqual(embedder_class.call_args.args[:2],
                             (None, 'fake'))
            self.assertEqual(summary['statuses']['submitted'], 1)
            self.assertEqual(summary['micro_f1'], 1.0)
            self.assertEqual(summary['document_metrics']['micro_f1'], 1.0)
            result = json.loads((output_folder / 'rule_recall_results.jsonl').read_text(
                encoding='utf-8').strip())
            self.assertNotIn('trace', result)
            self.assertEqual(result['document_metrics']['f1'], 1.0)
            self.assertEqual(result['expected_answer'], [
                'Điều 114 Luật Tố tụng hành chính 2010'])
            self.assertEqual(result['correct_answers'], [
                'Điều 114 Luật Tố tụng hành chính 2010'])
            self.assertEqual(result['incorrect_answers'], [])
            self.assertTrue((output_folder / 'rule_workspaces').is_dir())
            conversation_rows = (output_folder / 'rule_recall_conversations.jsonl').read_text(
                encoding='utf-8').splitlines()
            self.assertEqual(len(conversation_rows), 1)
            with gzip.open(output_folder / 'rule_recall_trajectories.jsonl.gz',
                           'rt', encoding='utf-8') as stream:
                snapshots = [json.loads(line) for line in stream]
            self.assertEqual([item['kind'] for item in snapshots], ['agent', 'agent'])
            self.assertTrue(all(item['id'] == 'case' for item in snapshots))
            self.assertTrue(all(item['wire_messages'] == [
                {key: value for key, value in message.items()
                 if key != 'reasoning_content'} for message in item['messages']]
                for item in snapshots))
            summary_rows = (output_folder / 'rule_recall_summary.jsonl').read_text(
                encoding='utf-8').splitlines()
            self.assertEqual(len(summary_rows), 1)
            self.assertEqual(json.loads(summary_rows[0]), summary)

    def test_multiple_judgments_run_in_processes_with_one_corpus_service(self):
        active = [0, 0]
        lock = threading.Lock()
        first_chat_barrier = threading.Barrier(2)
        chat_requests = []
        embedding_requests = []
        citation = 'Điều 114 Luật Tố tụng hành chính 2010'

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path.endswith('/embeddings'):
                    with lock:
                        embedding_requests.append(request)
                    response = {'data': [
                        {'index': index, 'embedding': [1.0, 0.0, 0.0, 0.0]}
                        for index, _ in enumerate(request['input'])]}
                elif self.path == '/tokenize':
                    response = {'count': request_tokens(
                        request['messages'], request.get('tools', [])),
                        'max_model_len': 131072}
                else:
                    with lock:
                        active[0] += 1
                        active[1] = max(active)
                        chat_requests.append(request)
                    if request['messages'][-1]['role'] != 'tool':
                        try:
                            first_chat_barrier.wait(timeout=10)
                        except threading.BrokenBarrierError:
                            pass
                    time.sleep(0.05)
                    with lock:
                        active[0] -= 1
                    action = ('submit_rules' if request['messages'][-1]['role'] == 'tool'
                              else 'search_legal_rules')
                    arguments = ({'rule_ids': [citation]} if action == 'submit_rules'
                                 else {'query': 'Luật Tố tụng hành chính', 'top_k': 1})
                    response = {'choices': [{'message': {'role': 'assistant',
                        'content': '', 'tool_calls': [{'id': 'call_1', 'type': 'function',
                        'function': {'name': action,
                                     'arguments': json.dumps(arguments)}}]}}]}
                payload = json.dumps(response).encode()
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
                tasks.write_text(''.join(json.dumps({
                    'id': str(index), 'input': f'Find law for case {index}',
                    'expected_answer': [citation]}, ensure_ascii=False) + '\n'
                    for index in range(2)), encoding='utf-8')
                base_url = f'http://127.0.0.1:{server.server_port}/v1'
                output_folder = root / 'run'
                summary = run_benchmark(
                    tasks, output_folder, corpus_dir=corpus, workspace_root=root / 'work',
                    base_url=base_url, embedding_base_url=base_url, model='mock',
                    embedding_model='served-alias',
                    workers=2, show_progress=True,
                    chat_extra_body={'chat_template_kwargs': {'thinking': False}})
                summary_rows = (output_folder / 'rule_recall_summary.jsonl').read_text(
                    encoding='utf-8').splitlines()
                results = [json.loads(line) for line in (output_folder / 'rule_recall_results.jsonl').read_text(
                    encoding='utf-8').splitlines()]
                conversations = [json.loads(line) for line in (output_folder / 'rule_recall_conversations.jsonl').read_text(
                    encoding='utf-8').splitlines()]
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
        self.assertEqual(summary['statuses']['submitted'], 2)
        self.assertEqual(len(summary_rows), 1)
        self.assertEqual(json.loads(summary_rows[0]), summary)
        self.assertEqual({row['id'] for row in results}, {'0', '1'})
        self.assertEqual({row['id'] for row in conversations}, {'0', '1'})
        self.assertEqual([row['metrics']['f1'] for row in results], [1.0, 1.0])
        self.assertGreaterEqual(active[1], 2)
        self.assertTrue(all(request['chat_template_kwargs']['thinking'] is False
                            for request in chat_requests))
        self.assertTrue(embedding_requests)
        self.assertTrue(all(request['model'] == 'served-alias'
                            for request in embedding_requests))

    def test_rescore_old_results_in_place_without_trace_or_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / 'rule_recall_results.jsonl'
            old_rows = [
                {'id': '1', 'status': 'submitted',
                 'expected_answer': ['Nghị quyết 326/2016/UBTVQH14'],
                 'submitted_rule_ids': [
                     'Điều 23 Nghị quyết 326/2016/UBTVQH14 2016',
                     'Điều 24 Nghị quyết 326/2016/UBTVQH14 2016'],
                 'metrics': {'tool_calls': 3, 'work_calls': 2, 'retrieval_calls': 2,
                             'f1': 0.0}, 'trace': [{'observation': 'large'}]},
                {'id': '2', 'status': 'llm_error',
                 'expected_answer': ['Điều 1 Luật Mẫu 2010'],
                 'submitted_rule_ids': [],
                 'metrics': {'tool_calls': 0, 'work_calls': 0, 'retrieval_calls': 0},
                 'trace': [{'error': 'timeout'}]},
            ]
            source.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n'
                                      for row in old_rows), encoding='utf-8')
            summary = rescore_results(source)
            saved = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
            self.assertTrue(all('trace' not in row for row in saved))
            self.assertEqual(saved[0]['metrics']['precision'], 0.5)
            self.assertEqual(saved[0]['document_metrics']['precision'], 1.0)
            self.assertEqual(summary['micro_precision'], 0.5)
            self.assertEqual(summary['document_metrics']['micro_precision'], 1.0)
            self.assertEqual(summary['statuses'], {'llm_error': 1, 'submitted': 1})
            summary_path = folder / 'rule_recall_summary.jsonl'
            self.assertEqual(json.loads(summary_path.read_text(encoding='utf-8')), summary)
            self.assertEqual(main(['rescore-results', '--results', str(source)]), 0)

    def test_rescore_keeps_source_on_invalid_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'rule_recall_results.jsonl'
            original = json.dumps({'status': 'submitted', 'metrics': {}}) + '\n'
            source.write_text(original, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'submitted_rule_ids'):
                rescore_results(source)
            self.assertEqual(source.read_text(encoding='utf-8'), original)


if __name__ == '__main__':
    unittest.main()
