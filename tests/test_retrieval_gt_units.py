"""Unit tests of the retrieval ground-truth pipeline (no network, no real corpus)."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from retrieval_gt import config
from retrieval_gt.audit import evaluate_run, kappa, run_audit_score
from retrieval_gt.io_utils import latest_by_key, read_jsonl, run_llm_stage
from retrieval_gt.judgments import benchmark_exclusions, context_window, is_listing, sections
from retrieval_gt.law_corpus import LawResolver, is_amendment, parse_date, split_articles
from retrieval_gt.llm import LLMClient, LLMError, LLMResult, extract_json
from retrieval_gt.mine import PROCEDURAL_LAWS, allocate, explicit_year, mine_judgment, normalize_article, select
from retrieval_gt.textnorm import (OTHER_MASK, TARGET_MASK, LegalRefMasker, fold, law_name_key,
                                   longest_common_run)

LAW_KEYS = ['dan su', 'hon nhan va gia dinh', 'to tung dan su', 'hinh su', 'lao dong', 'dat dai']


def settings(**overrides):
    values = dict(role='rewrite', provider='mock', model='mock', concurrency=2, max_retries=0,
                  price_input_per_m=1.0, price_output_per_m=5.0)
    values.update(overrides)
    return config.LLMSettings(**values)


class ConfigTests(unittest.TestCase):
    def test_env_file_parsing_and_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '.env'
            path.write_text('# comment\nexport A_KEY="quoted value"\nB_KEY=plain # trailing\n'
                            "C_KEY='x#y'\nbad line\nEXISTING=from_file\n", encoding='utf-8')
            self.assertEqual(config.parse_env_file(path),
                             {'A_KEY': 'quoted value', 'B_KEY': 'plain', 'C_KEY': 'x#y', 'EXISTING': 'from_file'})
            with mock.patch.dict(os.environ, {'EXISTING': 'from_env'}, clear=False):
                with self.assertLogs('retrieval_gt.config', level='WARNING') as logs:
                    loaded = config.load_env(path)
                self.assertEqual(os.environ['EXISTING'], 'from_file')  # the project file wins by default
                self.assertEqual(os.environ['A_KEY'], 'quoted value')
                self.assertIn('EXISTING', loaded)
                self.assertNotIn('from_env', ' '.join(logs.output))  # values are never logged
            with mock.patch.dict(os.environ, {'EXISTING': 'from_env', 'RGT_ENV_NO_OVERRIDE': '1'}, clear=False):
                loaded = config.load_env(path)
                self.assertEqual(os.environ['EXISTING'], 'from_env')
                self.assertNotIn('EXISTING', loaded)

    def test_llm_role_overrides_and_openai_fallbacks(self):
        environment = {'OPENAI_API_KEY': 'sk-fallback-0000', 'OPENAI_BASE_URL': 'https://example.test/v1',
                       'RGT_LLM_MODEL': 'base-model', 'RGT_LLM_JUDGE_MODEL': 'judge-model',
                       'RGT_LLM_JUDGE_BASE_URL': 'http://judge.local/v1', 'RGT_LLM_TEMPERATURE': '0',
                       'RGT_LLM_EXTRA_BODY': '{"chat_template_kwargs": {"thinking": false}}',
                       'RGT_LLM_MAX_TOKENS_PARAM': 'max_completion_tokens'}
        with mock.patch.dict(os.environ, environment, clear=True):
            rewrite = config.llm_settings('rewrite')
            judge = config.llm_settings('judge')
        self.assertEqual((rewrite.model, rewrite.base_url, rewrite.api_key),
                         ('base-model', 'https://example.test/v1', 'sk-fallback-0000'))
        self.assertEqual((judge.model, judge.base_url), ('judge-model', 'http://judge.local/v1'))
        self.assertEqual(rewrite.temperature, 0.0)
        self.assertEqual(rewrite.extra_body, {'chat_template_kwargs': {'thinking': False}})
        self.assertEqual(rewrite.max_tokens_param, 'max_completion_tokens')
        self.assertEqual(rewrite.describe()['api_key'], '<set>')
        self.assertNotIn('sk-fallback', json.dumps(rewrite.describe()))

    def test_invalid_llm_settings_are_rejected(self):
        cases = [({'RGT_LLM_MODEL': 'm', 'RGT_LLM_EXTRA_BODY': '[1]'}, 'JSON object'),
                 ({'RGT_LLM_MODEL': 'm', 'RGT_LLM_PROVIDER': 'other'}, 'provider'.upper()),
                 ({'RGT_LLM_PROVIDER': 'openai'}, 'No model'),
                 ({'RGT_LLM_MODEL': 'm', 'RGT_LLM_MAX_TOKENS_PARAM': 'tokens'}, 'MAX_TOKENS_PARAM')]
        for environment, message in cases:
            with mock.patch.dict(os.environ, environment, clear=True):
                with self.assertRaises(ValueError) as caught:
                    config.llm_settings('verify')
                self.assertIn(message.lower(), str(caught.exception).lower())

    def test_relative_paths_resolve_against_repository(self):
        with mock.patch.dict(os.environ, {'RGT_WORK_DIR': 'output/x', 'RGT_LEGAL_CORPUS_DIR': '/abs/legal',
                                          'RGT_BENCHMARK_FILES': 'input/does-not-exist-*.jsonl'}, clear=True):
            paths = config.Paths.from_env()
        self.assertEqual(paths.work_dir, config.REPO_ROOT / 'output' / 'x')
        self.assertEqual(paths.legal_corpus_dir, Path('/abs/legal'))
        self.assertEqual(paths.benchmark_files, [])


class TextTests(unittest.TestCase):
    def setUp(self):
        self.masker = LegalRefMasker(LAW_KEYS)

    def test_law_name_keys(self):
        self.assertEqual(law_name_key('Bộ Luật lao động số 45/2019/QH14'), 'lao dong')
        self.assertEqual(law_name_key('Bộ luật Dân sự số Không số'), 'dan su')
        self.assertEqual(law_name_key('Luật Hôn nhân và gia đình năm 2014'), 'hon nhan va gia dinh')
        self.assertEqual(law_name_key('Pháp lệnh số 10/2009/UBTVQH12 Án phí, lệ phí tòa án'), 'an phi le phi toa an')
        self.assertEqual(law_name_key('Thương mại'), 'thuong mai')
        self.assertEqual(fold('Đất Đai'), 'dat dai')

    def test_masking_covers_provision_chains_laws_and_numbers(self):
        cases = {
            'Căn cứ vào các Điều 48, 217 và khoản 2 Điều 273 của Bộ luật Tố tụng dân sự: Xét': f'Căn cứ vào {OTHER_MASK}: Xét',
            'Áp dụng điểm s khoản 1, khoản 2 Điều 51; Điều 38 BLHS 2015 xử phạt.': f'Áp dụng {OTHER_MASK} xử phạt.',
            'Theo Nghị quyết số 326/2016/UBTVQH14 về án phí.': f'Theo {OTHER_MASK} về án phí.',
            'Căn cứ Điều 9 c ủa Luật hôn nhân và gia đình năm 2000 thì': f'Căn cứ {OTHER_MASK} thì',
        }
        for text, expected in cases.items():
            self.assertEqual(self.masker.mask(text), expected)
        untouched = 'Luật sư trình bày điều kiện và khoản tiền theo quy định của pháp luật.'
        self.assertEqual(self.masker.mask(untouched), untouched)

    def test_target_mask_and_missing_target(self):
        text = 'Lãi suất được tính theo khoản 2 Điều 468 Bộ luật dân sự, còn phạt vi phạm theo Điều 418.'
        start = text.index('Điều 468')
        masked = self.masker.mask(text, (start, start + 8))
        self.assertEqual(masked, f'Lãi suất được tính theo {TARGET_MASK}, còn phạt vi phạm theo {OTHER_MASK}.')
        with self.assertRaises(ValueError):
            self.masker.mask('Không có trích dẫn nào ở đây.', (0, 5))

    def test_leak_detection(self):
        self.assertEqual(self.masker.leaks('Lãi suất chậm trả tiền xác định thế nào khi không có thỏa thuận?'), [])
        self.assertEqual(self.masker.leaks('Theo pháp luật, luật sư được làm gì?'), [])
        self.assertIn('provision_number', self.masker.leaks('Điều 468 quy định gì?'))
        self.assertIn('law_name', self.masker.leaks('Theo luật hôn nhân và gia đình thì ai nuôi con?'))
        self.assertIn('law_name', self.masker.leaks('Bộ luật quy định thế nào?'))
        self.assertIn('law_abbreviation', self.masker.leaks('BLDS quy định về lãi suất ra sao?'))
        self.assertIn('document_number', self.masker.leaks('Nghị định 21/2021/NĐ-CP nói gì?'))
        self.assertIn('mask_token', self.masker.leaks('Theo [QUY ĐỊNH CẦN TÌM] thì sao?'))

    def test_longest_common_run(self):
        article = 'Trường hợp bên có nghĩa vụ chậm trả tiền thì bên đó phải trả lãi đối với số tiền chậm trả'
        self.assertEqual(longest_common_run('bên đó phải trả lãi đối với số tiền', article), 9)
        self.assertEqual(longest_common_run('', article), 0)


LAW_TEXT = """QUỐC HỘI
BỘ LUẬT
DÂN SỰ
Phần thứ nhất
QUY ĐỊNH CHUNG
Chương I
NHỮNG QUY ĐỊNH CHUNG
Điều 1. Phạm vi điều chỉnh
Bộ luật này quy định địa vị pháp lý.
Điều 2.
Công nhận quyền dân sự
1. Quyền dân sự được công nhận.
Chương II
XÁC LẬP QUYỀN
Mục 1. HỢP ĐỒNG VAY
Điều 3. Lãi suất
Lãi suất vay do các bên thỏa thuận, theo khoản 1 Điều 2 của Bộ luật này.
Điều 3. Lãi suất (bản trùng)
Nội dung lặp.
Điều 4
Sửa đổi, bổ sung một số điều.
"""


class CorpusTests(unittest.TestCase):
    def test_split_articles_with_structure_path_and_headings(self):
        units = split_articles(LAW_TEXT)
        self.assertEqual([u['article'] for u in units], ['1', '2', '3', '3', '4'])
        self.assertEqual(units[0]['heading'], 'Phạm vi điều chỉnh')
        self.assertEqual(units[1]['heading'], 'Công nhận quyền dân sự')
        self.assertEqual(units[0]['path'], 'Phần thứ nhất. QUY ĐỊNH CHUNG > Chương I. NHỮNG QUY ĐỊNH CHUNG')
        self.assertEqual(units[2]['path'], 'Phần thứ nhất. QUY ĐỊNH CHUNG > Chương II. XÁC LẬP QUYỀN > '
                                           'Mục 1. HỢP ĐỒNG VAY')
        self.assertNotIn('Chương II', units[1]['text'])
        self.assertIn('khoản 1 Điều 2', units[2]['text'])
        self.assertEqual(units[4]['heading'], 'Sửa đổi, bổ sung một số điều.')

    def test_dates_and_amendments(self):
        self.assertEqual(parse_date('01/07/2016'), '2016-07-01')
        self.assertEqual(parse_date('2016-07-01T00:00'), '2016-07-01')
        self.assertIsNone(parse_date('31/02/2016'))
        self.assertIsNone(parse_date('2023-07-77'))
        self.assertTrue(is_amendment('Luật Sửa đổi, bổ sung một số điều của Luật thi hành án dân sự'))
        self.assertFalse(is_amendment('Bộ luật Dân sự số 91/2015/QH13'))

    def test_law_resolver(self):
        index = {'dan su': [
            {'doc_id': '18128', 'effective': '2006-01-01', 'expired': '2017-01-01', 'years': [2005, 2006], 'title': 'BLDS 2005'},
            {'doc_id': '95942', 'effective': '2017-01-01', 'expired': None, 'years': [2015, 2017], 'title': 'BLDS 2015'}],
            'hinh su': [{'doc_id': '96122', 'effective': '2018-01-01', 'expired': None, 'years': [2015, 2018], 'title': 'BLHS'}]}
        resolver = LawResolver(index, ambiguity_days=730)
        self.assertEqual(resolver.resolve('dân sự', 2005, '2020-05-01')[0]['doc_id'], '18128')
        self.assertEqual(resolver.resolve('Dân sự', None, '2016-05-01'), (index['dan su'][0], 'judgment_date'))
        self.assertEqual(resolver.resolve('dân sự', None, '2018-05-01'), (None, 'version_ambiguous'))
        self.assertEqual(resolver.resolve('dân sự', None, '2019-06-01')[0]['doc_id'], '95942')
        self.assertEqual(resolver.resolve('hình sự xử phạt', None, '2019-06-01')[0]['doc_id'], '96122')
        self.assertEqual(resolver.resolve('hình sự', None, '2017-06-01'), (None, 'no_version_in_force'))
        self.assertEqual(resolver.resolve('thương mại', None, '2019-06-01'), (None, 'unknown_law'))
        self.assertEqual(resolver.resolve('dân sự', 1999, '2019-06-01'), (None, 'year_not_in_corpus'))


def judgment_markdown(reasoning, facts='Ông A vay của bà B 100.000.000 đồng.', decision='1. Chấp nhận.'):
    return ('TÒA ÁN NHÂN DÂN HUYỆN X\nBẢN ÁN 12/2019/DS-ST\nQUYẾT ĐỊNH\n'  # title before facts is ignored
            f'NỘI DUNG VỤ ÁN:\n{facts}\nNHẬN ĐỊNH CỦA TÒA ÁN:\n{reasoning}\nQUYẾT ĐỊNH:\n{decision}\n')


class JudgmentTests(unittest.TestCase):
    def test_sections_and_context(self):
        reasoning = ('[1] Về lãi suất: các bên không thỏa thuận lãi suất nên áp dụng khoản 2 Điều 468 Bộ luật '
                     'dân sự để tính lãi.\n\n[2] Căn cứ Điều 147 Bộ luật tố tụng dân sự về án phí.')
        markdown = judgment_markdown(reasoning)
        parts = sections(markdown)
        self.assertEqual(markdown[slice(*parts['application'])].strip(), reasoning)
        self.assertIn('vay của bà B', markdown[slice(*parts['facts'])])
        start = markdown.index('Điều 468')
        window = context_window(markdown, (start, start + 8), parts['application'])
        self.assertTrue(markdown[window[0]:window[1]].startswith('[1] Về lãi suất'))
        self.assertTrue(is_listing('Căn cứ Điều 147 Bộ luật tố tụng dân sự về án phí.'))
        self.assertFalse(is_listing('[1] Về lãi suất: các bên không thỏa thuận'))

    def test_long_paragraph_is_trimmed_around_the_span(self):
        reasoning = 'Câu mở đầu. ' * 200 + 'Áp dụng Điều 468 Bộ luật dân sự. ' + 'Câu kết thúc. ' * 200
        markdown = judgment_markdown(reasoning)
        parts = sections(markdown)
        start = markdown.index('Điều 468')
        window = context_window(markdown, (start, start + 8), parts['application'], max_chars=600)
        self.assertLessEqual(window[1] - window[0], 600)
        self.assertLess(window[0], start)
        self.assertGreater(window[1], start + 8)

    def test_benchmark_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bench.jsonl'
            rows = [{'id': '2118169', 'source_judgment': {'number': '3/2026/LĐ-ST',
                                                          'pdf_url': 'https://congbobanan.toaan.gov.vn/3ta2118169t1cvn/'}},
                    {'id': 'x', 'url': 'https://congbobanan.toaan.gov.vn/2ta96t1cvn/chi-tiet-ban-an'}]
            path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n{"torn', encoding='utf-8')
            names, numbers = benchmark_exclusions([path, Path(tmp) / 'missing.jsonl'])
        self.assertEqual(names, {'2118169', '96'})
        self.assertEqual(numbers, {'3/2026/ldst'})


def mining_context(**overrides):
    index = {
        'dan su': [{'doc_id': '95942', 'title': 'Bộ luật Dân sự số 91/2015/QH13', 'effective': '2017-01-01',
                    'expired': None, 'years': [2015, 2017]}],
        'to tung dan su': [{'doc_id': '96115', 'title': 'BLTTDS 2015', 'effective': '2016-07-01',
                            'expired': None, 'years': [2015, 2016]}],
    }
    ctx = {'excluded_names': set(), 'excluded_numbers': set(), 'chain_exclusion': True,
           'masker': LegalRefMasker(index), 'resolver': LawResolver(index), 'facts_chars': 800,
           'keep_procedural': False, 'max_provisions': 6, 'context_chars': 1500,
           'law_articles': {'95942': {'468': ('95942-D468', 'Lãi suất'), '357': ('95942-D357', 'Trách nhiệm do chậm thực hiện nghĩa vụ trả tiền')},
                            '96115': {'147': ('96115-D147', 'Nghĩa vụ chịu án phí sơ thẩm')}}}
    ctx.update(overrides)
    return ctx


def citation(markdown, needle, article, law_name, law_type='Bộ luật', year=None):
    start = markdown.index(needle)
    return {'kind': 'provision', 'article': article, 'law_name': law_name, 'law_type': law_type, 'year': year,
            'clause': None, 'point': None, 'ref': f'Điều {article} {law_type} {law_name}',
            'span': [[start, start + len(needle)]]}


class MiningTests(unittest.TestCase):
    def setUp(self):
        self.reasoning = ('[1] Về lãi suất: các bên không thỏa thuận lãi suất nên áp dụng khoản 2 Điều 468 Bộ luật '
                          'dân sự để tính lãi chậm trả cho khoản vay.\n\n'
                          '[2] Căn cứ Điều 147 Bộ luật tố tụng dân sự về án phí.\n\n'
                          '[3] Bị đơn chậm trả tiền nên phải chịu lãi theo Điều 357 Bộ luật dân sự trên số tiền chậm trả.')
        self.markdown = judgment_markdown(self.reasoning, decision='Áp dụng Điều 468 Bộ luật dân sự. Buộc trả.')
        self.row = {'doc_name': '777', 'category': 'Civil', 'issued_date': '2020-03-02',
                    'official_document_id_normalized': '12/2019/DS-ST', 'markdown': self.markdown,
                    'citations_case': [], 'citations_law': [
                        citation(self.markdown, 'Điều 468', '468', 'dân sự'),
                        citation(self.markdown, 'Điều 147', '147', 'tố tụng dân sự'),
                        citation(self.markdown, 'Điều 357', '357', 'dân sự'),
                        {'kind': 'provision', 'article': '5', 'law_name': None, 'law_type': 'Nghị quyết',
                         'span': [[0, 3]]}]}

    def test_mine_keeps_substantive_reasoning_citations(self):
        candidates, reasons = mine_judgment(self.row, mining_context())
        self.assertEqual([c['unit_id'] for c in candidates], ['95942-D468', '95942-D357'])
        first = candidates[0]
        self.assertEqual(first['cand_id'], '777:95942-D468')
        self.assertIn(TARGET_MASK, first['masked_context'])
        self.assertNotIn('468', first['masked_context'])
        self.assertTrue(first['context'].startswith('[1] Về lãi suất'))
        self.assertEqual(first['version_method'], 'judgment_date')
        self.assertEqual(reasons['procedural_law'], 1)
        self.assertEqual(reasons['not_code_law_ordinance'], 1)
        self.assertEqual(reasons['kept'], 2)

    def test_malformed_judgment_date_needs_an_explicit_year(self):
        row = dict(self.row, issued_date='2020-13-13')  # 54 such dates exist in the real corpus
        candidates, reasons = mine_judgment(row, mining_context())
        self.assertEqual(candidates, [])
        self.assertEqual(reasons['no_judgment_date'], 3)  # resolved before the procedural filter

    def test_mine_excludes_benchmark_and_case_chain(self):
        _, reasons = mine_judgment(self.row, mining_context(excluded_names={'777'}))
        self.assertEqual(reasons, {'benchmark_judgment': 1})
        _, reasons = mine_judgment(self.row, mining_context(excluded_numbers={'12/2019/dsst'}))
        self.assertEqual(reasons, {'benchmark_case_chain': 1})

    def test_mine_drops_listing_and_crowded_paragraphs(self):
        row = dict(self.row)
        markdown = judgment_markdown('Áp dụng khoản 2 Điều 468 Bộ luật dân sự; buộc bị đơn trả lãi.')
        row.update(markdown=markdown, citations_law=[citation(markdown, 'Điều 468', '468', 'dân sự')])
        candidates, reasons = mine_judgment(row, mining_context())
        self.assertEqual((candidates, reasons['listing_paragraph']), ([], 1))
        candidates, reasons = mine_judgment(self.row, mining_context(max_provisions=0))
        self.assertEqual(candidates, [])
        self.assertEqual(reasons['too_many_provisions'], 2)

    def test_helpers(self):
        self.assertEqual(normalize_article('02'), '2')
        self.assertEqual(normalize_article('7a'), '7a')
        self.assertIsNone(normalize_article('abc'))
        markdown = 'đúng theo Điều 86\nLuật đất đai năm 2003 và Điều 36 Nghị định.'
        end = markdown.index('Điều 86') + 7
        self.assertEqual(explicit_year({'year': None, 'law_name': 'đất đai'}, markdown, end), 2003)
        self.assertEqual(explicit_year({'year': 2014, 'law_name': 'x'}, markdown, end), 2014)
        self.assertIn('to tung dan su', PROCEDURAL_LAWS)

    def test_allocation_and_selection_caps(self):
        quotas = allocate({'A': 100, 'B': 4, 'C': 0}, 20)
        self.assertEqual(sum(quotas.values()), 20)
        self.assertEqual((quotas['B'], quotas['C']), (3, 0))  # sqrt share of B is 20 * 2 / 12
        candidates = [{'cand_id': f'{j}:{u}', 'unit_id': u, 'judgment_id': str(j), 'category': 'A'}
                      for j in range(30) for u in ('u1', 'u2', 'u3')]
        chosen = select(candidates, target=50, per_unit_cap=5, per_judgment_cap=1, seed=1)
        self.assertEqual(len(chosen), 15)
        self.assertEqual(max(sum(c['unit_id'] == u for c in chosen) for u in ('u1', 'u2', 'u3')), 5)
        self.assertEqual(len({c['judgment_id'] for c in chosen}), 15)
        self.assertEqual(chosen, select(candidates, target=50, per_unit_cap=5, per_judgment_cap=1, seed=1))


class FakeBackend:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, task=None):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(text=reply, prompt_tokens=10, completion_tokens=2, finish_reason='stop')


class LLMTests(unittest.TestCase):
    def test_extract_json_variants(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {'a': 1})
        self.assertEqual(extract_json('<think>x {"b": 0}</think>{"a": "}{"}'), {'a': '}{'})
        self.assertEqual(extract_json('Kết quả: {"a": {"b": [1, 2]}} xong.'), {'a': {'b': [1, 2]}})
        self.assertIsNone(extract_json('[1, 2]'))
        self.assertIsNone(extract_json(None))

    def test_complete_json_asks_again_and_counts_usage(self):
        backend = FakeBackend(['không phải json', '{"usable": "yes"}', '{"usable": true}'])
        client = LLMClient(settings(), backend=backend)
        validate = lambda obj: None if isinstance(obj.get('usable'), bool) else 'usable phải là bool'  # noqa: E731
        value, usage = client.complete_json([{'role': 'user', 'content': 'x'}], validate=validate, attempts=3)
        self.assertEqual(value, {'usable': True})
        self.assertEqual(usage.calls, 3)
        self.assertIn('usable phải là bool', backend.calls[2][-1]['content'])
        with self.assertRaises(LLMError) as caught:
            LLMClient(settings(), backend=FakeBackend(['x', 'y'])).complete_json([], attempts=2)
        self.assertEqual(caught.exception.usage.calls, 2)

    def test_sdk_errors_become_llm_errors_with_redaction(self):
        error = RuntimeError('bad key sk-abcdefghijklmnop')
        error.status_code = 401
        client = LLMClient(settings(api_key='sk-abcdefghijklmnop'), backend=FakeBackend([error]))
        with self.assertRaises(LLMError) as caught:
            client.complete([])
        self.assertTrue(caught.exception.fatal)
        self.assertNotIn('abcdefghijklmnop', str(caught.exception))


class StageRunnerTests(unittest.TestCase):
    def test_resume_limit_retry_and_cost_stop(self):
        from retrieval_gt.llm import Usage
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out.jsonl'
            items = [{'id': f'i{n}'} for n in range(6)]
            failures = {'i1'}

            def worker(item):
                if item['id'] in failures:
                    raise LLMError('temporary', usage=Usage(1, 100, 10))
                return {'id': item['id'], 'status': 'ok'}, Usage(1, 100, 10)

            summary = run_llm_stage(items, 'id', worker, out, settings(), limit=3)
            self.assertEqual((summary['sent'], summary['statuses']), (3, {'ok': 2, 'api_error': 1}))
            failures.clear()
            summary = run_llm_stage(items, 'id', worker, out, settings())
            self.assertEqual((summary['skipped_already_done'], summary['sent']), (2, 4))
            latest = latest_by_key(out, 'id')
            self.assertEqual({r['status'] for r in latest.values()}, {'ok'})
            self.assertEqual(len(latest), 6)
            summary = run_llm_stage([{'id': f'c{n}'} for n in range(50)], 'id', worker, Path(tmp) / 'c.jsonl',
                                    settings(concurrency=1), max_cost=0.0005)
            self.assertEqual(summary['stopped'], 'max_cost_reached')
            self.assertLess(summary['sent'], 50)

    def test_fatal_error_stops_the_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            def worker(item):
                raise LLMError('401 expired key', fatal=True)
            summary = run_llm_stage([{'id': str(n)} for n in range(40)], 'id', worker, Path(tmp) / 'o.jsonl',
                                    settings(concurrency=1))
            self.assertEqual(summary['stopped'], 'fatal_error')
            self.assertLessEqual(summary['sent'], 3)
            self.assertIn('expired', summary['fatal_error'])


class MetricsTests(unittest.TestCase):
    def test_kappa(self):
        self.assertEqual(kappa([0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3], 'quadratic'), 1.0)
        # Observed agreement 0.70, chance agreement (35*30 + 15*20) / 50**2 = 0.54 -> 0.16 / 0.46
        first = [True] * 25 + [True] * 10 + [False] * 5 + [False] * 10
        second = [True] * 25 + [False] * 10 + [True] * 5 + [False] * 10
        self.assertAlmostEqual(kappa(first, second, [False, True]), 0.3478)
        self.assertIsNone(kappa([], [], [0, 1]))

    def test_evaluate_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run.trec'
            run.write_text('q1 Q0 a 1 9 x\nq1 Q0 b 2 8 x\nq1 Q0 c 3 7 x\nq2 Q0 z 1 5 x\n')
            qrels = Path(tmp) / 'qrels.tsv'
            qrels.write_text('query-id\tcorpus-id\tscore\nq1\tb\t3\nq1\tc\t2\nq1\ta\t0\nq2\ty\t3\n')
            metrics = evaluate_run(run, qrels, ks=(1, 2, 10))
        self.assertEqual(metrics['queries'], 2)
        self.assertEqual(metrics['recall@1'], 0.0)
        self.assertEqual(metrics['recall@2'], 0.25)
        self.assertEqual(metrics['recall@10'], 0.5)
        self.assertEqual(metrics['mrr@10'], 0.25)
        self.assertEqual(metrics['judged@10'], 0.15)

    def test_audit_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            sheet = Path(tmp) / 'sheet.csv'
            sheet.write_text('\ufeffrow_id,pair_source,llm_grade,human_grade,human_query_ok\n'
                             '1,gold,3,3,1\n2,pool,0,0,\n3,gold,2,1,0\n4,pool,3,,\n', encoding='utf-8')
            result = run_audit_score(sheet)
        self.assertEqual(result['graded_pairs'], 3)
        self.assertEqual(result['binary_agreement'], round(2 / 3, 4))
        self.assertEqual(result['query_ok_rate'], 0.5)
        self.assertEqual(result['gold_precision_human'], 0.5)


class JsonlTests(unittest.TestCase):
    def test_torn_lines_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'x.jsonl'
            path.write_text('{"a": 1}\n\n{"a": 2\n{"a": 3}\n', encoding='utf-8')
            self.assertEqual([r['a'] for r in read_jsonl(path)], [1, 3])


if __name__ == '__main__':
    unittest.main()
