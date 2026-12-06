"""Deterministic citation-level verifier and checkpoint tests."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiment.solvability import InfrastructureError, article_heading_pattern, main, run, summarize, verify_label
from legal_reasoning_harness.harness import ToolSession
from test_hf_benchmark import FakeEmbedder, make_corpus


def sample(name, citations):
    return {'id': name, 'expected_answer': citations,
            'document': [{'citation': citation, 'status': 'whole_document' if citation == 'Luật Mẫu 2020' else 'ok',
                          'location': {'docs': {'lawId': 10, 'title': 'Luật Mẫu 2020'}}}
                         for citation in citations]}


class FakeDatabase:
    def __init__(self, *, search_title='Luật Mẫu 2020', content='Điều 7. Nội dung\nĐiều 7a. Nội dung khác'):
        self.search_title, self.content = search_title, content
        self.search_calls = self.get_calls = 0
        self.fail_search = False

    def search(self, query, top_k):
        self.search_calls += 1
        if self.fail_search:
            raise ConnectionError('embedding endpoint unavailable')
        return [{'id': '10', 'title': self.search_title}]

    def get(self, rule_id):
        self.get_calls += 1
        return {'rule_id': str(rule_id), 'full_content': self.content}


class SolvabilityTests(unittest.TestCase):
    def test_cli_uses_existing_faiss_corpus_and_no_chat_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / 'corpus'
            corpus.mkdir()
            make_corpus(corpus)
            dataset = root / 'tasks.jsonl'
            citation = 'Điều 114 Luật Tố tụng hành chính 2010'
            row = {'id': 'A', 'expected_answer': [citation],
                   'document': [{'citation': citation, 'status': 'ok',
                                 'location': {'docs': {
                                     'lawId': 10,
                                     'title': 'Luật Tố tụng hành chính 2010'}}}]}
            dataset.write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
            with patch('legal_reasoning_harness.embedding.APIEmbedder',
                       return_value=FakeEmbedder()):
                status = main(['--dataset', str(dataset), '--output-dir', str(root / 'out'),
                               '--corpus-dir', str(corpus),
                               '--embedding-base-url', 'http://127.0.0.1:9/v1'])
            self.assertEqual(status, 0)
            summary = json.loads((root / 'out' / 'solvability_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['HSR@1'], 1.0)

    def test_article_heading_requires_full_identifier_at_line_start(self):
        content = ('Lời dẫn nói tới Điều 7.\n'
                   '  Điều 70. Không phải 7\n'
                   'Điều 7a. Không phải 7\n'
                   'Điều 7 được viện dẫn trong đoạn văn\n')
        article, pattern = article_heading_pattern('Điều 7 Luật Mẫu 2020')
        self.assertEqual(article, 'Điều 7')
        self.assertIsNone(re.search(pattern, content))
        self.assertIsNotNone(re.search(pattern, content + '## Điều 7. Đúng\n'))
        article, pattern = article_heading_pattern('Điều 7a Luật Mẫu 2020')
        self.assertEqual(article, 'Điều 7a')
        self.assertIsNotNone(re.search(pattern, content))
        article, pattern = article_heading_pattern('Điều 173 Luật Mẫu 2020')
        self.assertEqual(article, 'Điều 173')
        self.assertIsNotNone(re.search(pattern, 'Điều 173: Tội danh\n'))
        self.assertIsNone(re.search(pattern, 'Điều 173a. Không phải 173\n'))

    def test_whole_document_get_and_singleton_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = FakeDatabase(content='Văn bản không có điều')
            session = ToolSession(db, root / 'work', 'shared')
            entry = sample('A', ['Luật Mẫu 2020'])['document'][0]
            from legal_reasoning_harness.citation_scoring import score_submission
            with patch('experiment.solvability.score_submission', wraps=score_submission) as scorer:
                result = verify_label(entry, 'Luật Mẫu 2020', 0, 'A', session, {}, {}, root / 'work')
            self.assertEqual(result['get']['success'], 1)
            self.assertIsNone(result['get']['expected_article'])
            self.assertEqual(result['submit']['success'], 1)
            self.assertEqual(result['feasible'], 1)
            scorer.assert_called_once_with(['Luật Mẫu 2020'], ['Luật Mẫu 2020'])
            self.assertEqual(session.submitted, None)

    def test_label_metrics_count_duplicates_and_cache_tool_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'tasks.jsonl'
            source.write_text(''.join(json.dumps(sample(name, ['Điều 7 Luật Mẫu 2020'])) + '\n'
                                      for name in ('A', 'B')), encoding='utf-8')
            db = FakeDatabase()
            summary = run(source, root / 'out', db, progress=True)
            self.assertEqual(summary['total_samples'], 2)
            self.assertEqual(summary['total_gold_citation_occurrences'], 2)
            self.assertEqual((summary['LDR@1'], summary['RAR'], summary['SCR'], summary['HSR@1']),
                             (1, 1, 1, 1))
            self.assertEqual(len(summary['feasible_ground_truth_citations']), 2)
            self.assertEqual((db.search_calls, db.get_calls), (1, 1))
            self.assertEqual(len((root / 'out' / 'solvability_results.jsonl').read_text(encoding='utf-8').splitlines()), 2)

    def test_failures_affect_only_their_tool_and_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = FakeDatabase(search_title='Wrong title', content='Điều 70. Other')
            session = ToolSession(db, root / 'work', 'shared')
            entry = sample('A', ['Điều 7 Luật Mẫu 2020'])['document'][0]
            result = verify_label(entry, 'Điều 7 Luật Mẫu 2020', 0, 'A', session, {}, {}, root / 'work')
            summary = summarize([{'sample_id': 'A', 'citations': [result]}])
            self.assertEqual((summary['LDR@1'], summary['RAR'], summary['SCR'], summary['HSR@1']),
                             (0, 0, 1, 0))
            self.assertEqual(summary['failure_statistics']['search']['title_mismatch'], 1)
            self.assertEqual(summary['failure_statistics']['get']['article_heading_not_found'], 1)

    def test_infrastructure_failure_keeps_checkpoint_and_resume_skips_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'tasks.jsonl'
            source.write_text(''.join(json.dumps(sample(name, ['Điều 7 Luật Mẫu 2020'])) + '\n'
                                      for name in ('A', 'B')), encoding='utf-8')

            class FailingDatabase(FakeDatabase):
                def search(self, query, top_k):
                    if self.search_calls:
                        raise ConnectionError('embedding endpoint unavailable')
                    return super().search(query, top_k)

            # Different title forces the second sample to invoke search despite the cache.
            data = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
            data[1]['document'][0]['location']['docs']['title'] = 'Luật Khác 2020'
            source.write_text(''.join(json.dumps(item) + '\n' for item in data), encoding='utf-8')
            with self.assertRaisesRegex(InfrastructureError, 'embedding endpoint unavailable'):
                run(source, root / 'out', FailingDatabase())
            self.assertFalse((root / 'out' / 'solvability_summary.json').exists())
            self.assertEqual(len((root / 'out' / 'solvability_results.jsonl').read_text(encoding='utf-8').splitlines()), 1)
            db = FakeDatabase()
            summary = run(source, root / 'out', db, resume=True)
            self.assertEqual(summary['total_samples'], 2)
            self.assertEqual(len((root / 'out' / 'solvability_results.jsonl').read_text(encoding='utf-8').splitlines()), 2)
            self.assertEqual(db.search_calls, 1)

    def test_resume_discards_only_a_torn_final_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'tasks.jsonl'
            source.write_text(json.dumps(sample('A', ['Điều 7 Luật Mẫu 2020'])) + '\n',
                              encoding='utf-8')
            run(source, root / 'out', FakeDatabase())
            results = root / 'out' / 'solvability_results.jsonl'
            with results.open('ab') as stream:
                stream.write(b'{"sample_id": "torn"')
            db = FakeDatabase()
            summary = run(source, root / 'out', db, resume=True)
            self.assertEqual(summary['total_samples'], 1)
            self.assertEqual(len(results.read_text(encoding='utf-8').splitlines()), 1)
            self.assertEqual((db.search_calls, db.get_calls), (0, 0))


if __name__ == '__main__':
    unittest.main()
