"""Deterministic citation-level verifier and checkpoint tests."""

import gzip
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiment.solvability import (
    InfrastructureError, NumberIndex, article_heading_pattern, main,
    number_key, run, summarize, verify_label,
)
from legal_reasoning_harness.harness import ToolSession
from test_hf_benchmark import FakeEmbedder, make_corpus


def sample(name, citations):
    return {'id': name, 'expected_answer': citations,
            'document': [{'citation': citation, 'status': 'whole_document' if citation == 'Luật Mẫu 2020' else 'ok',
                          'location': {'docs': {'lawId': 999, 'number': '10/2020/QH14',
                                                 'title': 'Luật Mẫu 2020'}}}
                         for citation in citations]}


class FakeDatabase:
    def __init__(self, *, search_title='Luật Mẫu 2020', search_id='10',
                 content='Điều 7. Nội dung\nĐiều 7a. Nội dung khác'):
        self.search_title, self.search_id, self.content = search_title, search_id, content
        self.search_calls = self.get_calls = 0
        self.fail_search = False
        self.number_index = NumberIndex(self, {'10/2020/QH14': [
            {'id': '10', 'title': 'Luật Mẫu 2020', 'number': '10/2020/QH14'}]})

    def search(self, query, top_k):
        self.search_calls += 1
        if self.fail_search:
            raise ConnectionError('embedding endpoint unavailable')
        return [{'id': self.search_id, 'title': self.search_title}]

    def get(self, rule_id):
        self.get_calls += 1
        return {'rule_id': str(rule_id), 'full_content': self.content}

    def _row(self, rule_id):
        return {'id': str(rule_id),
                'so_ky_hieu': '99/2020/QH14' if str(rule_id) == '11' else '10/2020/QH14'}


class SolvabilityTests(unittest.TestCase):
    def test_ranked_search_metrics_use_first_gold_rank_and_one_request(self):
        class RankedDatabase(FakeDatabase):
            def __init__(self, gold_rank):
                super().__init__()
                self.gold_rank = gold_rank
                self.requested_top_k = []

            def search(self, query, top_k):
                self.search_calls += 1
                self.requested_top_k.append(top_k)
                hits = [{'id': str(100 + i), 'title': f'Other {i}'}
                        for i in range(self.gold_rank - 1)]
                hits.append({'id': '10', 'title': 'Luật Mẫu số 10/2020/QH14'})
                return hits[:top_k]

            def _row(self, rule_id):
                return {'id': str(rule_id),
                        'so_ky_hieu': '10/2020/QH14' if str(rule_id) == '10'
                        else '99/2020/QH14'}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'tasks.jsonl'
            source.write_text(json.dumps(sample('A', ['Điều 7 Luật Mẫu 2020']),
                                         ensure_ascii=False) + '\n', encoding='utf-8')
            db = RankedDatabase(5)
            summary = run(source, root / 'rank5', db, number_index=db.number_index)
            self.assertEqual(db.requested_top_k, [10])
            self.assertEqual((summary['LDR@1'], summary['LDR@5'], summary['LDR@10']),
                             (0, 1, 1))
            self.assertEqual((summary['HSR@1'], summary['HSR@5'], summary['HSR@10']),
                             (0, 1, 1))
            row = json.loads((root / 'rank5' / 'solvability_results.jsonl').read_text(encoding='utf-8'))
            label = row['citations'][0]
            self.assertEqual(label['search']['first_match_rank'], 5)
            self.assertEqual(label['feasible_at'], {'1': 0, '5': 1, '10': 1})
            failed = json.loads((root / 'rank5' / 'solvability_failed_labels.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(failed['failed_at'], [1])

            db = RankedDatabase(10)
            summary = run(source, root / 'rank10', db, number_index=db.number_index)
            self.assertEqual((summary['LDR@1'], summary['LDR@5'], summary['LDR@10']),
                             (0, 0, 1))
            self.assertEqual((summary['HSR@1'], summary['HSR@5'], summary['HSR@10']),
                             (0, 0, 1))

            db = RankedDatabase(5)
            summary = run(source, root / 'custom', db, number_index=db.number_index,
                          search_ks=(1, 5))
            self.assertEqual(db.requested_top_k, [5])
            self.assertEqual(summary['LDR@5'], 1)
            self.assertNotIn('LDR@10', summary)

    def test_number_index_uses_verified_corpus_metadata_and_flags_ambiguity(self):
        class MetadataDatabase:
            ids = ['10']
            titles = ['Luật Mẫu số 10/2020/QH14']

            def _row(self, rule_id):
                return {'id': rule_id, 'title': self.titles[0],
                        'so_ky_hieu': '10/2020/QH14'}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'numbers.json'
            index = NumberIndex.from_corpus(MetadataDatabase(), {'10/2020/QH14'},
                                            path, {'fixture': True})
            self.assertEqual(index.resolve('10/2020/QH14', 'Luật Mẫu 2020')[0], '10')
            self.assertTrue(path.is_file())
            index = NumberIndex.from_corpus(MetadataDatabase(), {'10/2020/QH14'},
                                            path, {'fixture': True}, resume=True)
            self.assertEqual(index.returned_number('10'), '10/2020/QH14')

        ambiguous = NumberIndex(None, {'10/2020/QH14': [
            {'id': '10', 'title': 'Luật Mẫu', 'number': '10/2020/QH14'},
            {'id': '12', 'title': 'Luật Mẫu', 'number': '10/2020/QH14'}]})
        self.assertEqual(ambiguous.resolve('10/2020/QH14', 'Luật Mẫu')[1],
                         'ambiguous_document_number')

    def test_cli_uses_existing_faiss_corpus_and_no_chat_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / 'corpus'
            corpus.mkdir()
            make_corpus(corpus)
            shard = corpus / 'data' / 'train-00000.jsonl.gz'
            with gzip.open(shard, 'rt', encoding='utf-8') as stream:
                corpus_rows = [json.loads(line) for line in stream]
            corpus_rows[0]['so_ky_hieu'] = '64/2010/QH12'
            corpus_rows[1]['so_ky_hieu'] = '326/2016/UBTVQH14'
            with gzip.open(shard, 'wt', encoding='utf-8') as stream:
                for record in corpus_rows:
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            dataset = root / 'tasks.jsonl'
            citation = 'Điều 114 Luật Tố tụng hành chính 2010'
            row = {'id': 'A', 'expected_answer': [citation],
                   'document': [{'citation': citation, 'status': 'ok',
                                 'location': {'docs': {
                                     'lawId': 999,
                                     'number': '64/2010/QH12',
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
            result = json.loads((root / 'out' / 'solvability_results.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(result['citations'][0]['get']['input']['rule_id'], '10')
            self.assertTrue((root / 'out' / 'solvability_number_index.json').is_file())

    def test_number_normalization_accepts_title_variants_but_not_other_editions(self):
        self.assertEqual(number_key(' Số: 102/2017/NĐ–CP '), '102/2017/ND-CP')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = FakeDatabase(search_title='Luật Mẫu số 10/2020/QH14')
            session = ToolSession(db, root / 'work', 'shared')
            entry = sample('A', ['Điều 7 Luật Mẫu 2020'])['document'][0]
            result = verify_label(entry, 'Điều 7 Luật Mẫu 2020', 0, 'A', session,
                                  {}, {}, root / 'work', db.number_index)
            self.assertEqual(result['search']['success'], 1)
            self.assertEqual(result['get']['input']['rule_id'], '10')
            self.assertEqual(result['feasible'], 1)
            self.assertNotEqual(entry['location']['docs']['lawId'], 10)

            wrong = FakeDatabase(
                search_title='Nghị quyết sửa đổi Luật Mẫu số 10/2020/QH14', search_id='11')
            wrong_session = ToolSession(wrong, root / 'work', 'wrong')
            result = verify_label(entry, 'Điều 7 Luật Mẫu 2020', 0, 'A', wrong_session,
                                  {}, {}, root / 'work', wrong.number_index)
            self.assertEqual(result['search']['success'], 0)
            self.assertEqual(result['search']['output']['number'], '99/2020/QH14')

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
                result = verify_label(entry, 'Luật Mẫu 2020', 0, 'A', session, {}, {},
                                      root / 'work', db.number_index)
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
            summary = run(source, root / 'out', db, progress=True,
                          number_index=db.number_index)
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
            db = FakeDatabase(search_title='Wrong title', search_id='11',
                              content='Điều 70. Other')
            session = ToolSession(db, root / 'work', 'shared')
            entry = sample('A', ['Điều 7 Luật Mẫu 2020'])['document'][0]
            result = verify_label(entry, 'Điều 7 Luật Mẫu 2020', 0, 'A', session, {}, {},
                                  root / 'work', db.number_index)
            summary = summarize([{'sample_id': 'A', 'citations': [result]}])
            self.assertEqual((summary['LDR@1'], summary['RAR'], summary['SCR'], summary['HSR@1']),
                             (0, 0, 1, 0))
            self.assertEqual(summary['failure_statistics']['search']['document_number_mismatch'], 1)
            self.assertEqual(summary['failure_statistics']['get']['article_heading_not_found'], 1)

    def test_failed_labels_file_and_offline_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / 'tasks.jsonl'
            dataset.write_text(json.dumps(sample('A', ['Điều 7 Luật Mẫu 2020']),
                                          ensure_ascii=False) + '\n', encoding='utf-8')
            db = FakeDatabase(search_id='11', content='Điều 70. Other')
            run(dataset, root / 'run', db, number_index=db.number_index)
            failed = root / 'run' / 'solvability_failed_labels.jsonl'
            labels = [json.loads(line) for line in failed.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(labels), 1)
            self.assertEqual((labels[0]['sample_id'], labels[0]['index']), ('A', 0))
            self.assertEqual((labels[0]['search']['success'], labels[0]['get']['success'],
                              labels[0]['submit']['success']), (0, 0, 1))
            self.assertEqual({item['tool'] for item in labels[0]['failure_reasons']},
                             {'search', 'get'})

            run(dataset, root / 'run', db, number_index=db.number_index, resume=True)
            self.assertEqual(len(failed.read_text(encoding='utf-8').splitlines()), 1)
            status = main(['--from-results', str(root / 'run' / 'solvability_results.jsonl'),
                           '--output-dir', str(root / 'export')])
            self.assertEqual(status, 0)
            exported = root / 'export' / 'solvability_failed_labels.jsonl'
            self.assertEqual(exported.read_text(encoding='utf-8'), failed.read_text(encoding='utf-8'))

            legacy = json.loads((root / 'run' / 'solvability_results.jsonl').read_text(encoding='utf-8'))
            legacy['citations'][0].pop('feasible_at')
            legacy['citations'][0]['search'].pop('success_at')
            old_results = root / 'old_results.jsonl'
            old_results.write_text(json.dumps(legacy, ensure_ascii=False) + '\n',
                                   encoding='utf-8')
            self.assertEqual(main(['--from-results', str(old_results),
                                   '--output-dir', str(root / 'old_export')]), 0)
            old_failed = json.loads((root / 'old_export' / 'solvability_failed_labels.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(old_failed['failed_at'], [1])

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
                db = FailingDatabase()
                run(source, root / 'out', db, number_index=db.number_index)
            self.assertFalse((root / 'out' / 'solvability_summary.json').exists())
            self.assertEqual(len((root / 'out' / 'solvability_results.jsonl').read_text(encoding='utf-8').splitlines()), 1)
            db = FakeDatabase()
            summary = run(source, root / 'out', db, resume=True,
                          number_index=db.number_index)
            self.assertEqual(summary['total_samples'], 2)
            self.assertEqual(len((root / 'out' / 'solvability_results.jsonl').read_text(encoding='utf-8').splitlines()), 2)
            self.assertEqual(db.search_calls, 1)

    def test_resume_discards_only_a_torn_final_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'tasks.jsonl'
            source.write_text(json.dumps(sample('A', ['Điều 7 Luật Mẫu 2020'])) + '\n',
                              encoding='utf-8')
            db = FakeDatabase()
            run(source, root / 'out', db, number_index=db.number_index)
            results = root / 'out' / 'solvability_results.jsonl'
            with results.open('ab') as stream:
                stream.write(b'{"sample_id": "torn"')
            db = FakeDatabase()
            summary = run(source, root / 'out', db, resume=True,
                          number_index=db.number_index)
            self.assertEqual(summary['total_samples'], 1)
            self.assertEqual(len(results.read_text(encoding='utf-8').splitlines()), 1)
            self.assertEqual((db.search_calls, db.get_calls), (0, 0))


if __name__ == '__main__':
    unittest.main()
