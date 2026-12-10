"""Context protection for oversized legal documents and long tool histories."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from legal_reasoning_harness.context_management import (
    ContextController, estimate_tokens, parse_chunk_score, request_tokens,
    split_overlapping)
from legal_reasoning_harness.rule_recall_runner import TOOLS, run_task


class ScriptedClient:
    def __init__(self):
        self.agent_calls = 0
        self.agent_prompts = []
        self.score_calls = []
        self.compaction_calls = 0

    def complete(self, messages, *, tools=None, max_tokens=None):
        if tools == []:
            if messages[0]['content'].startswith('Compress'):
                self.compaction_calls += 1
                return {'content': 'Checked document 10; still need the relevant article.'}
            self.score_calls.append(messages)
            text = messages[-1]['content']
            return {'content': json.dumps({
                'score': 9 if 'UNIQUE_RELEVANT_RULE' in text else 2,
                'reason': ('Contains the requested rule. ' * 9 if
                           'UNIQUE_RELEVANT_RULE' in text else
                           'Background provision. ' * 9)}, ensure_ascii=False)}
        self.agent_calls += 1
        self.agent_prompts.append(messages.copy())
        if self.agent_calls == 1:
            name, args = 'get_legal_rule', {'rule_id': '10'}
        else:
            name, args = 'submit_rules', {'rule_ids': ['Điều 7 Luật Mẫu 2020']}
        return {'content': '', 'tool_calls': [{
            'id': f'call_{self.agent_calls}', 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(args)}}]}

    def count_tokens(self, messages, *, tools=None):
        return request_tokens(messages, TOOLS if tools is None else tools)


class LargeDatabase:
    def get(self, rule_id):
        content = ('Điều 1. Bối cảnh chung.\n' + 'Văn bản không liên quan. ' * 1700 +
                   '\nĐiều 7. UNIQUE_RELEVANT_RULE.\n' + 'Quy định cần tìm. ' * 350 +
                   '\nĐiều 8. Nội dung khác.\n' + 'Không liên quan. ' * 1000)
        return {'rule_id': str(rule_id), 'full_content': content}


class ContextManagementTests(unittest.TestCase):
    def test_server_token_count_sets_effective_window_and_snapshot_size(self):
        class ServerCount(ScriptedClient):
            max_model_len = 7000

            def count_tokens(self, messages, *, tools=None):
                return 123 if len(messages) == 2 else 456

        client = ServerCount()
        initial = [{'role': 'system', 'content': 'System rule'},
                   {'role': 'user', 'content': 'Find a law'}]
        controller = ContextController(client, initial, TOOLS,
                                       context_window=10000, max_tokens=512,
                                       score_max_tokens=256, compact_max_tokens=256)
        self.assertEqual(controller.context_window, 7000)
        controller.snapshot('agent', 1, initial, TOOLS, 512)
        self.assertEqual(controller.trajectories[0]['prompt_tokens'], 123)
        self.assertEqual(controller.trajectories[0]['token_count_source'],
                         'vllm_tokenize')

    def test_chunks_overlap_and_preserve_document(self):
        document = 'Một đoạn văn bản dài.\n' * 100
        chunks = split_overlapping(document, 180)
        self.assertGreater(len(chunks), 2)
        self.assertEqual(chunks[0][0], 0)
        self.assertEqual(chunks[-1][1], len(document))
        self.assertTrue(all(estimate_tokens(chunk) <= 180
                            for _, _, chunk in chunks))
        self.assertTrue(all(chunks[i + 1][0] < chunks[i][1]
                            for i in range(len(chunks) - 1)))
        self.assertEqual(parse_chunk_score('{"score": 8, "reason": "Relevant"}')['score'], 8)
        with self.assertRaisesRegex(ValueError, 'numeric'):
            parse_chunk_score('{"score": 11, "reason": "Relevant"}')

    def test_large_document_scored_outside_agent_history(self):
        client = ScriptedClient()
        with tempfile.TemporaryDirectory() as tmp, patch(
                'legal_reasoning_harness.rule_recall_runner.load_system_prompt',
                return_value='You are a legal retrieval agent.'):
            result = run_task({'id': 'case', 'input': 'Find the relevant article.',
                               'expected_answer': ['Điều 7 Luật Mẫu 2020']},
                              LargeDatabase(), client, workspace_root=Path(tmp),
                              context_window=10000, max_tokens=512,
                              score_max_tokens=256, compact_max_tokens=256)
        self.assertEqual(result['status'], 'submitted')
        self.assertEqual(result['metrics']['f1'], 1.0)
        scoring = result['conversation']['document_scoring'][0]
        self.assertGreater(len(scoring['scores']), 1)
        self.assertEqual(result['metrics']['chunk_scoring_calls'], len(scoring['scores']))
        self.assertEqual(len(client.score_calls), len(scoring['scores']))
        tool_messages = [message for message in result['conversation']['messages']
                         if message['role'] == 'tool']
        selected = json.loads(tool_messages[0]['content'])
        self.assertTrue(selected['partial_document'])
        self.assertIn('UNIQUE_RELEVANT_RULE', selected['full_content'])
        self.assertLess(len(selected['full_content']),
                        len(LargeDatabase().get('10')['full_content']))
        self.assertEqual(len([item for item in result['trajectories']
                              if item['kind'] == 'agent']), 2)
        # The next scorer sees the prior score, but neither scoring prompt
        # appears in the agent's saved conversation messages.
        self.assertIn('Background provision', client.score_calls[1][-1]['content'])
        self.assertEqual(len(result['conversation']['messages']), 6)
        next_prompt_tools = [message for message in client.agent_prompts[1]
                             if message['role'] == 'tool']
        self.assertIn('UNIQUE_RELEVANT_RULE', next_prompt_tools[0]['content'])
        self.assertTrue(all(request_tokens(snapshot['messages'], snapshot['tools']) < 10000
                            for snapshot in result['trajectories']))

    def test_compaction_preserves_full_audit_and_uses_summary(self):
        client = ScriptedClient()
        initial = [{'role': 'system', 'content': 'System rule'},
                   {'role': 'user', 'content': 'Find a law'}]
        controller = ContextController(client, initial, TOOLS, context_window=10000,
                                       max_tokens=512, compact_max_tokens=256)
        controller.append({'role': 'assistant', 'content': 'I will inspect the result.',
                           'tool_calls': [{'id': 'call_1', 'type': 'function',
                                           'function': {'name': 'get_legal_rule',
                                                        'arguments': '{"rule_id":"10"}'}}]})
        original_tool = {'role': 'tool', 'tool_call_id': 'call_1',
                         'content': 'x' * 26000}
        controller.append(original_tool)
        controller.ensure_agent_budget(2)
        self.assertGreaterEqual(client.compaction_calls, 1)
        self.assertEqual(controller.audit[-1]['content'], original_tool['content'])
        self.assertIn('Working memory', controller.active[2]['content'])
        self.assertEqual(controller.trajectories[0]['kind'], 'compaction')
        self.assertLess(request_tokens(controller.active, TOOLS), controller.trigger)

    def test_score_ledger_falls_back_to_best_previous_chunk(self):
        client = ScriptedClient()
        controller = ContextController(client,
                                       [{'role': 'system', 'content': 'Legal task'},
                                        {'role': 'user', 'content': 'Find a rule'}],
                                       TOOLS, context_window=6000, max_tokens=512,
                                       score_max_tokens=256, compact_max_tokens=256)
        controller.append({'role': 'assistant', 'content': '',
                           'tool_calls': [{'id': 'call_1', 'type': 'function',
                                           'function': {'name': 'get_legal_rule',
                                                        'arguments': '{"rule_id":"10"}'}}]})
        observation = {'rule_id': '10',
                       'full_content': ('Điều 1. Quy định khác.\n' * 10000) +
                                       'Điều 7. UNIQUE_RELEVANT_RULE.\n'}
        selected = controller.score_large_document(observation, step=1,
                                                   call_id='call_1')
        self.assertTrue(selected['partial_document'])
        self.assertIn('UNIQUE_RELEVANT_RULE', selected['full_content'])
        self.assertGreater(len(client.score_calls), 10)
        ledgers = []
        for call in client.score_calls:
            text = call[-1]['content']
            ledger = text.split('Earlier chunk scores and reasons:\n', 1)[1]
            ledger = ledger.split('\n\nCurrent chunk', 1)[0]
            ledgers.append(json.loads(ledger))
        self.assertEqual(ledgers[0], [])
        self.assertTrue(any(len(ledger) == 1 for ledger in ledgers[10:]),
                        (len(ledgers), max(map(len, ledgers))))
        self.assertEqual(len(controller.document_scoring[0]['scores']),
                         len(client.score_calls))

    def test_agent_retries_after_server_context_rejection(self):
        class RejectOnce(ScriptedClient):
            def __init__(self):
                super().__init__()
                self.rejected = False

            def complete(self, messages, *, tools=None, max_tokens=None):
                if tools is None and not self.rejected:
                    self.rejected = True
                    raise RuntimeError('maximum context length exceeded')
                return super().complete(messages, tools=tools, max_tokens=max_tokens)

        client = RejectOnce()
        controller = ContextController(client,
                                       [{'role': 'system', 'content': 'Legal task'},
                                        {'role': 'user', 'content': 'Find a law'}],
                                       TOOLS, context_window=10000, max_tokens=512,
                                       compact_max_tokens=256)
        controller.append({'role': 'assistant', 'content': 'I searched.',
                           'tool_calls': [{'id': 'call_1', 'type': 'function',
                                           'function': {'name': 'search_legal_rules',
                                                        'arguments': '{}'}}]})
        controller.append({'role': 'tool', 'tool_call_id': 'call_1',
                           'content': '{"results": []}'})
        response = controller.agent_call(2)
        self.assertIn('tool_calls', response)
        self.assertEqual(client.compaction_calls, 1)
        self.assertEqual([item['kind'] for item in controller.trajectories],
                         ['agent', 'compaction', 'agent_retry'])

    def test_server_context_rejection_splits_chunk_smaller(self):
        class RejectLargeChunk(ScriptedClient):
            def complete(self, messages, *, tools=None, max_tokens=None):
                if (tools == [] and messages[0]['content'].startswith('Score ONE')
                        and len(messages[-1]['content'].split('Current chunk', 1)[-1]) > 4000):
                    raise RuntimeError('maximum context length exceeded')
                return super().complete(messages, tools=tools, max_tokens=max_tokens)

        client = RejectLargeChunk()
        events = []
        controller = ContextController(client,
                                       [{'role': 'system', 'content': 'Legal task'},
                                        {'role': 'user', 'content': 'Find a rule'}],
                                       TOOLS, context_window=12000, max_tokens=512,
                                       score_max_tokens=256, compact_max_tokens=256,
                                       on_event=lambda event, **fields: events.append(event))
        controller.append({'role': 'assistant', 'content': '',
                           'tool_calls': [{'id': 'call_1', 'type': 'function',
                                           'function': {'name': 'get_legal_rule',
                                                        'arguments': '{"rule_id":"10"}'}}]})
        selected = controller.score_large_document({
            'rule_id': '10', 'full_content': 'Không liên quan. ' * 5000 +
            ' UNIQUE_RELEVANT_RULE'}, step=1, call_id='call_1')
        self.assertIn('chunk_context_retry', events)
        self.assertTrue(selected['partial_document'])
        self.assertIn('UNIQUE_RELEVANT_RULE', selected['full_content'])

    def test_malformed_chunk_score_is_retried_once(self):
        class InvalidOnce(ScriptedClient):
            def __init__(self):
                super().__init__()
                self.invalid_sent = False

            def complete(self, messages, *, tools=None, max_tokens=None):
                if (tools == [] and messages[0]['content'].startswith('Score ONE')
                        and not self.invalid_sent):
                    self.invalid_sent = True
                    return {'content': 'Sorry, I think this is relevant.'}
                return super().complete(messages, tools=tools, max_tokens=max_tokens)

        client = InvalidOnce()
        controller = ContextController(client,
                                       [{'role': 'system', 'content': 'Legal task'},
                                        {'role': 'user', 'content': 'Find a rule'}],
                                       TOOLS, context_window=8000, max_tokens=512,
                                       score_max_tokens=256, compact_max_tokens=256)
        controller.append({'role': 'assistant', 'content': '',
                           'tool_calls': [{'id': 'call_1', 'type': 'function',
                                           'function': {'name': 'get_legal_rule',
                                                        'arguments': '{"rule_id":"10"}'}}]})
        result = controller.score_large_document({
            'rule_id': '10', 'full_content': 'Unrelated law text. ' * 2500},
            step=1, call_id='call_1')
        self.assertTrue(result['partial_document'])
        self.assertIn('chunk_scoring_retry',
                      [item['kind'] for item in controller.trajectories])
        self.assertEqual(controller.chunk_scoring_calls,
                         len(controller.document_scoring[0]['scores']) + 1)


if __name__ == '__main__':
    unittest.main()
