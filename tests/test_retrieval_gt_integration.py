"""Integration tests: OpenAI-compatible HTTP path (openai SDK, LiteLLM) against a local
fake server, and the whole CLI pipeline on small synthetic corpora."""

import contextlib
import csv
import gzip
import importlib.util
import io
import json
import os
import re
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from retrieval_gt import prompts  # noqa: F401  (registers the mock responders)
from retrieval_gt.__main__ import main
from retrieval_gt.config import LLMSettings
from retrieval_gt.io_utils import latest_by_key, read_jsonl
from retrieval_gt.llm import MOCK_RESPONDERS, LLMClient, LLMError

HAS_OPENAI = importlib.util.find_spec('openai') is not None
HAS_LITELLM = importlib.util.find_spec('litellm') is not None


def detect_task(messages):
    text = ' '.join(m.get('content') or '' for m in messages)
    if 'Đoạn nhận định:' in text:
        return 'rewrite'
    if 'Các điều luật ứng viên:' in text:
        return 'verify'
    if 'Các điều luật:' in text:
        return 'judge'
    return None


class FakeOpenAIServer:
    """Minimal ``/v1/chat/completions``: answers with the mock responders, records requests,
    and can reject ``max_tokens`` or every request (401) like real servers do."""

    def __init__(self, reject_max_tokens=False, status=None):
        self.requests = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                server.requests.append({'path': self.path, 'body': body,
                                        'auth': self.headers.get('Authorization')})
                if status:
                    return self.reply(status, {'error': {'message': 'Your API key has expired.',
                                                         'type': 'invalid_request_error', 'code': 'expired'}})
                if reject_max_tokens and 'max_tokens' in body:
                    return self.reply(400, {'error': {
                        'message': "Unsupported parameter: 'max_tokens' is not supported with this model. "
                                   "Use 'max_completion_tokens' instead.",
                        'type': 'invalid_request_error', 'param': 'max_tokens', 'code': 'unsupported_parameter'}})
                task = detect_task(body['messages'])
                content = json.dumps(MOCK_RESPONDERS[task](body['messages']) if task else {'ok': True},
                                     ensure_ascii=False)
                self.reply(200, {'id': 'chatcmpl-1', 'object': 'chat.completion', 'created': 0,
                                 'model': body['model'],
                                 'choices': [{'index': 0, 'finish_reason': 'stop',
                                              'message': {'role': 'assistant', 'content': content}}],
                                 'usage': {'prompt_tokens': 11, 'completion_tokens': 7, 'total_tokens': 18}})

            def reply(self, code, payload):
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}/v1'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()


def llm(provider, url, model='fake-model', **extra):
    values = dict(role='rewrite', provider=provider, model=model, base_url=url, api_key='test-key',
                  max_retries=0, timeout=20, concurrency=2)
    values.update(extra)
    return LLMSettings(**values)


@unittest.skipUnless(HAS_OPENAI, 'openai package not installed')
class OpenAIBackendTests(unittest.TestCase):
    def test_request_shape_and_reply(self):
        with FakeOpenAIServer() as server:
            client = LLMClient(llm('openai', server.url, temperature=0.0,
                                   extra_body={'chat_template_kwargs': {'thinking': False}}))
            value, usage = client.complete_json([{'role': 'user', 'content': 'ping'}])
        self.assertEqual(value, {'ok': True})
        self.assertEqual(usage.as_dict(), {'calls': 1, 'prompt_tokens': 11, 'completion_tokens': 7})
        request = server.requests[0]
        self.assertEqual(request['path'], '/v1/chat/completions')
        self.assertEqual(request['auth'], 'Bearer test-key')
        body = request['body']
        self.assertEqual((body['model'], body['temperature'], body['max_tokens']), ('fake-model', 0.0, 4096))
        self.assertEqual(body['response_format'], {'type': 'json_object'})
        self.assertEqual(body['chat_template_kwargs'], {'thinking': False})

    def test_switches_to_max_completion_tokens_when_rejected(self):
        with FakeOpenAIServer(reject_max_tokens=True) as server:
            client = LLMClient(llm('openai', server.url))
            client.complete_json([{'role': 'user', 'content': 'ping'}])
            client.complete_json([{'role': 'user', 'content': 'ping again'}])
        bodies = [r['body'] for r in server.requests]
        self.assertEqual(len(bodies), 3)  # one rejected request, then the adapted parameter is kept
        self.assertIn('max_tokens', bodies[0])
        self.assertEqual(bodies[1]['max_completion_tokens'], 4096)
        self.assertNotIn('max_tokens', bodies[2])

    def test_expired_key_is_fatal_and_redacted(self):
        with FakeOpenAIServer(status=401) as server:
            client = LLMClient(llm('openai', server.url, api_key='sk-secret-value-123456'))
            with self.assertRaises(LLMError) as caught:
                client.complete([{'role': 'user', 'content': 'ping'}])
        self.assertTrue(caught.exception.fatal)
        self.assertIn('expired', str(caught.exception))
        self.assertNotIn('secret-value', str(caught.exception))


@unittest.skipUnless(HAS_LITELLM, 'litellm package not installed')
class LiteLLMBackendTests(unittest.TestCase):
    def test_openai_compatible_route(self):
        with FakeOpenAIServer() as server:
            client = LLMClient(llm('litellm', server.url, model='openai/fake-model', temperature=0.0))
            value, usage = client.complete_json([{'role': 'user', 'content': 'ping'}])
        self.assertEqual(value, {'ok': True})
        self.assertEqual(usage.calls, 1)
        body = server.requests[0]['body']
        self.assertEqual(body['model'], 'fake-model')
        self.assertEqual(server.requests[0]['auth'], 'Bearer test-key')


# ---------------------------------------------------------------- synthetic data

def law_record(doc_id, title, kind, number, issued, effective, expired, content):
    return {'id': doc_id, 'title': title, 'so_ky_hieu': number, 'loai_van_ban': kind, 'ngay_ban_hanh': issued,
            'ngay_co_hieu_luc': effective, 'ngay_het_hieu_luc': expired, 'full_content': content,
            'relationships': []}


BLDS_2015 = """BỘ LUẬT DÂN SỰ
Phần thứ ba
NGHĨA VỤ VÀ HỢP ĐỒNG
Chương XV
NGHĨA VỤ
Điều 357. Trách nhiệm do chậm thực hiện nghĩa vụ trả tiền
1. Trường hợp bên có nghĩa vụ chậm trả tiền thì bên đó phải trả lãi đối với số tiền chậm trả tương ứng với thời gian chậm trả.
Chương XVI
MỘT SỐ HỢP ĐỒNG THÔNG DỤNG
Mục 4. HỢP ĐỒNG VAY TÀI SẢN
Điều 466. Nghĩa vụ trả nợ của bên vay
1. Bên vay tài sản là tiền thì phải trả đủ tiền khi đến hạn.
Điều 467. Thời hạn vay
Thời hạn vay do các bên thỏa thuận.
Điều 468. Lãi suất
1. Lãi suất vay do các bên thỏa thuận và không vượt quá 20%/năm của khoản tiền vay.
2. Trường hợp các bên có thỏa thuận về việc trả lãi nhưng không xác định rõ lãi suất thì lãi suất bằng 50% mức lãi suất giới hạn.
Điều 469. Thực hiện hợp đồng vay không kỳ hạn
Bên cho vay có quyền đòi lại tài sản bất cứ lúc nào.
"""
BLDS_2005 = """BỘ LUẬT DÂN SỰ
Chương XVIII
HỢP ĐỒNG VAY
Điều 471. Hợp đồng vay tài sản
Hợp đồng vay tài sản là sự thoả thuận giữa các bên, theo đó bên cho vay giao tài sản cho bên vay.
Điều 474. Nghĩa vụ trả nợ của bên vay
Bên vay tài sản là tiền thì phải trả đủ tiền khi đến hạn.
Điều 476. Lãi suất
Lãi suất vay do các bên thoả thuận nhưng không được vượt quá 150% của lãi suất cơ bản.
"""
HNGD_2014 = """LUẬT HÔN NHÂN VÀ GIA ĐÌNH
Chương IV
CHẤM DỨT HÔN NHÂN
Mục 1. LY HÔN
Điều 51. Quyền yêu cầu giải quyết ly hôn
1. Vợ, chồng hoặc cả hai người có quyền yêu cầu Tòa án giải quyết ly hôn.
Điều 55. Thuận tình ly hôn
Trong trường hợp vợ chồng cùng yêu cầu ly hôn, nếu xét thấy hai bên thật sự tự nguyện ly hôn thì Tòa án công nhận thuận tình ly hôn.
Điều 56. Ly hôn theo yêu cầu của một bên
1. Khi vợ hoặc chồng yêu cầu ly hôn mà hòa giải tại Tòa án không thành thì Tòa án giải quyết cho ly hôn nếu có căn cứ về việc vợ, chồng có hành vi bạo lực gia đình làm cho hôn nhân lâm vào tình trạng trầm trọng.
Mục 2. HẬU QUẢ PHÁP LÝ CỦA VIỆC LY HÔN
Điều 81. Việc trông nom, chăm sóc, nuôi dưỡng, giáo dục con sau khi ly hôn
1. Sau khi ly hôn, cha mẹ vẫn có quyền, nghĩa vụ trông nom, chăm sóc, nuôi dưỡng, giáo dục con chưa thành niên.
2. Con từ đủ 07 tuổi trở lên thì phải xem xét nguyện vọng của con.
Điều 82. Nghĩa vụ, quyền của cha, mẹ không trực tiếp nuôi con sau khi ly hôn
1. Cha, mẹ không trực tiếp nuôi con có nghĩa vụ cấp dưỡng cho con.
"""
BLTTDS_2015 = """BỘ LUẬT TỐ TỤNG DÂN SỰ
Điều 147. Nghĩa vụ chịu án phí sơ thẩm
1. Đương sự phải chịu án phí sơ thẩm nếu yêu cầu của họ không được Tòa án chấp nhận.
"""

LAWS = [
    law_record('95942', 'Bộ luật Dân sự số 91/2015/QH13', 'Bộ luật', '91/2015/QH13', '24/11/2015', '01/01/2017', None, BLDS_2015),
    law_record('18128', 'Bộ luật Dân sự số 33/2005/QH11', 'Bộ luật', '33/2005/QH11', '14/06/2005', '01/01/2006', '01/01/2017', BLDS_2005),
    law_record('36870', 'Luật Hôn nhân và gia đình số 52/2014/QH13', 'Luật', '52/2014/QH13', '19/06/2014', '01/01/2015', None, HNGD_2014),
    law_record('96115', 'Bộ luật Tố tụng dân sự số 92/2015/QH13', 'Bộ luật', '92/2015/QH13', '25/11/2015', '01/07/2016', None, BLTTDS_2015),
    law_record('46740', 'Luật Sửa đổi, bổ sung một số điều của Luật Hôn nhân và gia đình số 1/2016/QH14', 'Luật',
               '1/2016/QH14', '01/01/2016', '01/07/2016', None, 'Điều 1\nSửa đổi Điều 51 như sau:\n"Điều 51. Quyền yêu cầu ly hôn\nNội dung mới."'),
    law_record('500', 'Quyết định số 12/2020/QĐ-UBND về việc phê duyệt', 'Quyết định', '12/2020/QĐ-UBND', '01/01/2020',
               '01/01/2020', None, 'Ủy ban nhân dân quyết định phê duyệt kế hoạch.'),
    law_record('600', 'Civil Code (translation)', 'Bản dịch văn bản', None, None, None, None, 'Article 1. Scope'),
    law_record('700', 'Văn bản rỗng', 'Luật', None, None, None, None, ''),
]


def judgment(doc_name, category, date, reasoning, cites, facts='Nguyên đơn trình bày có cho bị đơn vay tiền.',
             official='1/2020/DS-ST'):
    markdown = (f'TÒA ÁN NHÂN DÂN\nBẢN ÁN {official}\nNgày {date}\nNỘI DUNG VỤ ÁN:\n{facts}\n'
                f'NHẬN ĐỊNH CỦA TÒA ÁN:\n{reasoning}\nQUYẾT ĐỊNH:\nCăn cứ Điều 468 Bộ luật dân sự. Chấp nhận yêu cầu.\n')
    citations = []
    for needle, article, law_name, law_type, year in cites:
        start = markdown.index(needle)
        citations.append({'article': article, 'clause': None, 'point': None, 'kind': 'provision',
                          'law_name': law_name, 'law_type': law_type, 'ref': f'Điều {article} {law_type} {law_name}',
                          'year': year, 'id': None, 'sentence_id': [], 'span': [[start, start + len(needle)]]})
    return {'doc_name': doc_name, 'category': category, 'issued_date': date,
            'official_document_id_normalized': official, 'markdown': markdown, 'citations_law': citations,
            'citations_case': [{'id': '9/2019/DS-ST', 'code': 'DS-ST'}]}


JUDGMENTS = [
    judgment('1001', 'Civil', '2020-03-02',
             '[1] Về lãi suất: các bên có thỏa thuận trả lãi nhưng không xác định rõ lãi suất nên theo khoản 2 '
             'Điều 468 Bộ luật dân sự lãi suất được tính bằng 50% mức lãi suất giới hạn.\n\n'
             '[2] Bị đơn chậm trả tiền nên phải trả lãi đối với số tiền chậm trả theo Điều 357 Bộ luật dân sự.\n\n'
             '[3] Về án phí: bị đơn phải chịu án phí theo Điều 147 Bộ luật tố tụng dân sự.',
             [('Điều 468', '468', 'dân sự', 'Bộ luật', None), ('Điều 357', '357', 'dân sự', 'Bộ luật', None),
              ('Điều 147', '147', 'tố tụng dân sự', 'Bộ luật', None)]),
    judgment('1002', 'Civil', '2018-05-01',
             '[1] Hợp đồng vay được xác lập năm 2015 nên áp dụng Điều 471 Bộ luật dân sự năm 2005 để xác định '
             'quan hệ vay tài sản giữa các bên.\n\n[2] Lãi suất được xem xét theo Điều 468 Bộ luật dân sự về lãi suất vay.',
             [('Điều 471', '471', 'dân sự', 'Bộ luật', None), ('Điều 468 Bộ luật dân sự về', '468', 'dân sự', 'Bộ luật', None)],
             official='3/2018/DS-ST'),
    judgment('1003', 'Marriage & Family', '2021-06-01',
             '[1] Về hôn nhân: vợ chồng mâu thuẫn trầm trọng, hòa giải không thành, chồng có hành vi bạo lực gia đình '
             'nên căn cứ Điều 56 Luật hôn nhân và gia đình chấp nhận yêu cầu ly hôn của chị H.\n\n'
             '[2] Về con chung: cháu đã đủ 07 tuổi và có nguyện vọng ở với mẹ, theo Điều 81 Luật hôn nhân và gia đình '
             'giao con cho chị H trực tiếp nuôi dưỡng.',
             [('Điều 56', '56', 'hôn nhân và gia đình', 'Luật', None), ('Điều 81', '81', 'hôn nhân và gia đình', 'Luật', None)],
             facts='Chị H và anh T kết hôn năm 2012, có một con chung.', official='5/2021/HNGĐ-ST'),
    judgment('2118169', 'Civil', '2021-02-01',
             '[1] Theo Điều 466 Bộ luật dân sự bên vay phải trả đủ tiền khi đến hạn nên chấp nhận yêu cầu.',
             [('Điều 466', '466', 'dân sự', 'Bộ luật', None)], official='7/2021/DS-ST'),
    {'doc_name': '1005', 'category': 'Criminal', 'issued_date': '2021-01-01', 'official_document_id_normalized': '1/2021/HS-ST',
     'markdown': 'Bản án không có phần nhận định. Điều 51 Bộ luật hình sự.', 'citations_case': [],
     'citations_law': [{'article': '51', 'clause': None, 'point': None, 'kind': 'provision', 'law_name': 'hình sự',
                        'law_type': 'Bộ luật', 'ref': 'Điều 51', 'year': None, 'id': None, 'sentence_id': [],
                        'span': [[30, 37]]}]},
]

# A row of a benchmark file (only its judgment id and case number are read, for exclusion).
BENCHMARK_CASE = {
    'id': '2118169', 'category': 'Civil', 'input': 'Bản án dân sự\n\nNguyên đơn cho bị đơn vay tiền.',
    'source_judgment': {'number': '7/2021/DS-ST', 'pdf_url': 'https://congbobanan.toaan.gov.vn/3ta2118169t1cvn/'},
}


def write_fixtures(root):
    legal = root / 'legal'
    (legal / 'data').mkdir(parents=True)
    with gzip.open(legal / 'data' / 'train-00000.jsonl.gz', 'wt', encoding='utf-8') as handle:
        for record in LAWS:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    import pyarrow as pa
    import pyarrow.parquet as pq
    courts = root / 'courts'
    courts.mkdir()
    pq.write_table(pa.Table.from_pylist(JUDGMENTS[:3]), courts / 'documents-00000-of-00002.parquet')
    pq.write_table(pa.Table.from_pylist(JUDGMENTS[3:]), courts / 'documents-00001-of-00002.parquet')
    benchmark = root / 'benchmark.jsonl'
    benchmark.write_text(json.dumps(BENCHMARK_CASE, ensure_ascii=False) + '\n', encoding='utf-8')
    env_file = root / 'empty.env'
    env_file.write_text('', encoding='utf-8')
    return {'RGT_LEGAL_CORPUS_DIR': str(legal), 'RGT_JUDGMENT_CORPUS_DIR': str(courts),
            'RGT_WORK_DIR': str(root / 'work'), 'RGT_BENCHMARK_FILES': str(benchmark),
            'RGT_WORKERS': '2', 'RGT_LLM_CONCURRENCY': '3',
            'RGT_LLM_MAX_RETRIES': '0', 'RGT_LLM_PRICE_INPUT_PER_M': '1', 'RGT_LLM_PRICE_OUTPUT_PER_M': '5'}, env_file


class PipelineTests(unittest.TestCase):
    def run_cli(self, env_file, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(['--env-file', str(env_file), *argv])
        text = out.getvalue()
        self.assertEqual(code, 0, f'{argv} failed: {text}')
        return json.loads(text) if text.strip().startswith('{') else text

    def run_pipeline(self, llm_env):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            environment, env_file = write_fixtures(root)
            environment.update(llm_env)
            cleared = {k: v for k, v in os.environ.items() if not k.startswith(('RGT_', 'OPENAI_'))}
            with mock.patch.dict(os.environ, {**cleared, **environment}, clear=True):
                self.check_pipeline(root / 'work', env_file)

    def check_pipeline(self, work, env_file):
        corpus = self.run_cli(env_file, 'build-corpus')
        self.assertEqual(corpus['documents'], 6)  # translation and empty document excluded
        index = json.loads((work / 'corpus' / 'law_index.json').read_text())
        self.assertEqual([v['doc_id'] for v in index['dan su']], ['18128', '95942'])
        self.assertNotIn('46740', json.dumps(index))  # amendment law is not a base version

        mined = self.run_cli(env_file, 'mine', '--sample-rate', '1', '--target', '50',
                             '--category-rates', 'Civil=1,Marriage & Family=1,Criminal=1')
        candidates = {c['cand_id']: c for c in read_jsonl(work / 'mine' / 'candidates.jsonl')}
        self.assertEqual(sorted(candidates), ['1001:95942-D357', '1001:95942-D468', '1002:18128-D471',
                                              '1003:36870-D56', '1003:36870-D81'])
        self.assertEqual(candidates['1002:18128-D471']['version_method'], 'explicit_year')
        outcomes = mined['citation_outcomes']
        for reason in ('procedural_law', 'version_ambiguous', 'benchmark_judgment', 'no_reasoning_section'):
            self.assertGreaterEqual(outcomes.get(reason, 0), 1, reason)
        for candidate in candidates.values():
            self.assertNotRegex(candidate['masked_context'], r'Điều \d')

        first = self.run_cli(env_file, 'rewrite', '--limit', '2')
        self.assertEqual(first['sent'], 2)
        rewrite = self.run_cli(env_file, 'rewrite')
        self.assertEqual((rewrite['skipped_already_done'], rewrite['sent']), (2, 3))
        self.assertIsNotNone(rewrite['estimated_cost_usd'])
        rewrites = latest_by_key(work / 'rewrite' / 'rewrites.jsonl', 'cand_id')
        self.assertEqual(len(rewrites), 5)

        verify = self.run_cli(env_file, 'verify')
        self.assertGreater(verify['sent'], 0)
        verified = latest_by_key(work / 'verify' / 'verified.jsonl', 'cand_id')
        for record in verified.values():
            self.assertIn(record['gold_unit'], record['label_order'].values())
            for result in record['styles'].values():
                self.assertEqual(set(result['grades']), set(record['label_order'].values()))

        exported = self.run_cli(env_file, 'export', '--dev-fraction', '0.3')
        self.assertGreater(exported['queries'], 0)
        corpus_lines = list(read_jsonl(work / 'export' / 'corpus.jsonl'))
        self.assertEqual(len(corpus_lines), corpus['units'])
        self.assertEqual({'_id', 'title', 'text', 'metadata'}, set(corpus_lines[0]))
        qrels = (work / 'export' / 'qrels' / 'test.tsv').read_text().splitlines()
        self.assertEqual(qrels[0], 'query-id\tcorpus-id\tscore')
        queries = list(read_jsonl(work / 'export' / 'queries.jsonl'))
        self.assertTrue(all(q['_id'].endswith(('#q', '#s')) for q in queries))

        bm25 = self.run_cli(env_file, 'bm25-run', '--top-k', '5')
        self.assertEqual(bm25['queries'], len(queries))
        judged = self.run_cli(env_file, 'judge-pool', '--depth', '5', '--batch-size', '3')
        self.assertGreater(judged['sent'], 0)
        again = self.run_cli(env_file, 'judge-pool', '--depth', '5', '--batch-size', '3')
        self.assertEqual(again['sent'], 0)  # every pooled pair already judged
        exported = self.run_cli(env_file, 'export', '--dev-fraction', '0.3', '--skip-corpus')
        self.assertGreater(exported['pool_judged_pairs'], 0)
        split = 'test' if exported['by_split'].get('test') else 'dev'
        metrics = self.run_cli(env_file, 'evaluate', '--run', str(work / 'runs' / 'bm25.trec'), '--split', split)
        self.assertGreater(metrics['queries'], 0)
        self.assertEqual(metrics['judged@10'] > 0, True)

        audit = self.run_cli(env_file, 'audit-export', '--n', '10', '--split', split)
        sheet = Path(audit['sheet'])
        with sheet.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row['human_grade'] = row['llm_grade']
            row['human_query_ok'] = '1' if row['pair_source'] == 'gold' else ''
        with sheet.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        score = self.run_cli(env_file, 'audit-score', '--file', str(sheet))
        self.assertEqual((score['exact_agreement'], score['query_ok_rate']), (1.0, 1.0))

    def test_pipeline_with_mock_provider(self):
        self.run_pipeline({'RGT_LLM_PROVIDER': 'mock'})

    @unittest.skipUnless(HAS_OPENAI, 'openai package not installed')
    def test_pipeline_through_openai_compatible_server(self):
        with FakeOpenAIServer(reject_max_tokens=True) as server:
            self.run_pipeline({'RGT_LLM_PROVIDER': 'openai', 'RGT_LLM_BASE_URL': server.url,
                               'RGT_LLM_API_KEY': 'k', 'RGT_LLM_MODEL': 'writer',
                               'RGT_LLM_JUDGE_MODEL': 'judge'})
        models = {r['body']['model'] for r in server.requests}
        self.assertEqual(models, {'writer', 'judge'})

    @unittest.skipUnless(HAS_LITELLM, 'litellm package not installed')
    def test_pipeline_through_litellm(self):
        with FakeOpenAIServer() as server:
            self.run_pipeline({'RGT_LLM_PROVIDER': 'litellm', 'RGT_LLM_BASE_URL': server.url,
                               'RGT_LLM_API_KEY': 'k', 'RGT_LLM_MODEL': 'openai/writer'})
        self.assertTrue(server.requests)

    def test_fatal_llm_error_stops_with_exit_code(self):
        if not HAS_OPENAI:
            self.skipTest('openai package not installed')
        with tempfile.TemporaryDirectory() as tmp, FakeOpenAIServer(status=401) as server:
            root = Path(tmp)
            environment, env_file = write_fixtures(root)
            environment.update({'RGT_LLM_PROVIDER': 'openai', 'RGT_LLM_BASE_URL': server.url,
                                'RGT_LLM_API_KEY': 'k', 'RGT_LLM_MODEL': 'm', 'RGT_LLM_CONCURRENCY': '1'})
            cleared = {k: v for k, v in os.environ.items() if not k.startswith(('RGT_', 'OPENAI_'))}
            with mock.patch.dict(os.environ, {**cleared, **environment}, clear=True):
                self.run_cli(env_file, 'build-corpus')
                self.run_cli(env_file, 'mine', '--sample-rate', '1', '--category-rates', 'Civil=1,Marriage & Family=1')
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = main(['--env-file', str(env_file), 'rewrite'])
        summary = json.loads(out.getvalue())
        self.assertEqual((code, summary['stopped']), (2, 'fatal_error'))
        self.assertLessEqual(summary['sent'], 2)



class ScriptedBackend:
    """Replies chosen by a function of the messages; records every call."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []
        self.lock = threading.Lock()

    def complete(self, messages, task=None):
        from retrieval_gt.llm import LLMResult
        with self.lock:
            self.calls.append(messages)
        return LLMResult(text=json.dumps(self.reply(messages), ensure_ascii=False), prompt_tokens=5,
                         completion_tokens=5)


class StageLogicTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        environment, self.env_file = write_fixtures(root)
        environment['RGT_LLM_PROVIDER'] = 'mock'
        cleared = {k: v for k, v in os.environ.items() if not k.startswith(('RGT_', 'OPENAI_'))}
        self.env = mock.patch.dict(os.environ, {**cleared, **environment}, clear=True)
        self.env.start()
        for argv in (['build-corpus'], ['mine', '--sample-rate', '1', '--category-rates', 'Civil=1,Marriage & Family=1']):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--env-file', str(self.env_file), *argv]), 0)
        from retrieval_gt.config import Paths, llm_settings
        self.paths = Paths.from_env()
        self.settings = llm_settings('rewrite')

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_rewrite_retries_a_leaky_reply_once(self):
        from retrieval_gt.llm import LLMClient
        from retrieval_gt.stages import run_rewrite
        clean = {'usable': True, 'legal_issue': 'lãi suất', 'reason': '',
                 'question': 'Lãi suất được xác định thế nào khi các bên không ghi rõ mức lãi?',
                 'situation': 'Hai bên thỏa thuận có trả lãi nhưng không ghi mức lãi. Lãi tính thế nào?'}
        leaky = dict(clean, question='Điều 468 Bộ luật dân sự quy định lãi suất thế nào?')

        def reply(messages):
            return clean if 'vi phạm quy tắc' in messages[-1]['content'] else leaky
        backend = ScriptedBackend(reply)
        summary = run_rewrite(self.paths, self.settings, limit=1, client=LLMClient(self.settings, backend))
        self.assertEqual(summary['statuses'], {'ok': 1})
        record = next(iter(latest_by_key(self.paths.work_dir / 'rewrite' / 'rewrites.jsonl', 'cand_id').values()))
        self.assertEqual(record['leak_retries_used'], 1)
        self.assertEqual(record['styles']['question']['leaks'], [])
        self.assertIn('provision_number', backend.calls[1][-1]['content'])
        self.assertEqual(record['usage']['calls'], 2)

    def test_rewrite_keeps_leak_status_when_retry_still_leaks(self):
        from retrieval_gt.llm import LLMClient
        from retrieval_gt.stages import run_rewrite
        leaky = {'usable': True, 'legal_issue': 'x', 'reason': '', 'question': 'BLDS 2015 quy định lãi suất ra sao?',
                 'situation': 'Theo Bộ luật dân sự, lãi suất tính thế nào trong vụ vay tiền này?'}
        backend = ScriptedBackend(lambda messages: leaky)
        run_rewrite(self.paths, self.settings, limit=1, client=LLMClient(self.settings, backend))
        record = next(iter(latest_by_key(self.paths.work_dir / 'rewrite' / 'rewrites.jsonl', 'cand_id').values()))
        self.assertEqual(record['status'], 'leak')
        self.assertIn('law_abbreviation', record['styles']['question']['leaks'])
        self.assertIn('law_name', record['styles']['situation']['leaks'])

    def test_prompt_version_change_is_refused(self):
        from retrieval_gt.stages import run_rewrite
        run_rewrite(self.paths, self.settings, limit=1)
        with mock.patch.object(prompts, 'REWRITE_VERSION', 'rewrite-v999'):
            with self.assertRaisesRegex(ValueError, 'rewrite-v1'):
                run_rewrite(self.paths, self.settings, limit=1)

    def test_verify_maps_shuffled_labels_back_to_units(self):
        from retrieval_gt.llm import LLMClient
        from retrieval_gt.stages import run_rewrite, run_verify
        run_rewrite(self.paths, self.settings)
        gold_text = {'95942-D468': 'Lãi suất vay do các bên thỏa thuận'}

        def reply(messages):  # grade 3 only the passage that is the real gold of 1001:95942-D468
            text = messages[-1]['content']
            labels = re.findall(r'^\[([A-Z])\] ', text, re.M)
            grades = {}
            for label in labels:
                block = text.split(f'[{label}] ', 1)[1].split('\n\n[', 1)[0]
                grades[label] = 3 if gold_text['95942-D468'] in block else 0
            return {'Q': {'grades': grades, 'self_contained': True},
                    'S': {'grades': grades, 'self_contained': False}, 'note': ''}
        run_verify(self.paths, self.settings, client=LLMClient(self.settings, ScriptedBackend(reply)))
        verified = latest_by_key(self.paths.work_dir / 'verify' / 'verified.jsonl', 'cand_id')
        record = verified['1001:95942-D468']
        self.assertEqual(record['status'], 'accepted')
        self.assertEqual(record['styles']['question']['gold_grade'], 3)
        self.assertFalse(record['styles']['situation']['accepted'])  # not self-contained
        self.assertEqual(sorted(g for g in record['styles']['question']['grades'].values()), [0, 0, 3])
        other = verified['1001:95942-D357']
        self.assertEqual(other['status'], 'rejected')
        # Neighbours are the closest articles of the same document in reading order.
        self.assertEqual(set(other['styles']['question']['grades']), {'95942-D357', '95942-D466', '95942-D467'})

if __name__ == '__main__':
    unittest.main()
