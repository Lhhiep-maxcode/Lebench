"""Prompt templates (Vietnamese), reply validators and offline mock responders.

Bump a ``*_VERSION`` when a template changes: it is stored in every record so
outputs of different prompt versions are never mixed silently.
"""

import re

from .llm import register_mock
from .textnorm import OTHER_MASK, TARGET_MASK, tokens

REWRITE_VERSION = 'rewrite-v1'
VERIFY_VERSION = 'verify-v1'
JUDGE_VERSION = 'judge-v1'

CATEGORY_VI = {
    'Criminal': 'vụ án hình sự', 'Civil': 'vụ việc dân sự', 'Marriage & Family': 'vụ việc hôn nhân và gia đình',
    'Commercial': 'vụ việc kinh doanh, thương mại', 'Labor': 'vụ việc lao động',
    'Administrative': 'vụ án hành chính', 'Bankruptcy': 'vụ việc phá sản', 'Economic': 'vụ án kinh tế',
}
SYSTEM = ('Bạn là chuyên gia pháp luật Việt Nam, hỗ trợ xây dựng bộ dữ liệu đánh giá hệ thống tìm kiếm '
          'điều luật. Luôn trả lời bằng đúng một đối tượng JSON hợp lệ, không thêm văn bản nào khác.')
GRADE_SCALE = """Thang điểm:
3 = Điều luật trực tiếp quy định và giải quyết được vấn đề được hỏi (là căn cứ pháp lý chính).
2 = Điều luật liên quan và cung cấp một phần căn cứ cần thiết để trả lời (căn cứ bổ trợ).
1 = Cùng chủ đề nhưng không giúp trả lời vấn đề được hỏi.
0 = Không liên quan."""
QUERY_LABEL = {'question': 'Q', 'situation': 'S'}


def rewrite_messages(candidate):
    category = CATEGORY_VI.get(candidate.get('category'), 'vụ việc')
    facts = candidate.get('facts_excerpt') or '(không có)'
    user = f"""Đoạn dưới đây trích từ phần nhận định của bản án trong một {category}. Mọi trích dẫn văn bản pháp luật đã bị che: {TARGET_MASK} là điều luật mục tiêu; {OTHER_MASK} là các trích dẫn khác.

Tóm tắt nội dung vụ việc (có thể không đầy đủ):
\"\"\"{facts}\"\"\"

Đoạn nhận định:
\"\"\"{candidate['masked_context']}\"\"\"

Nhiệm vụ: xác định vấn đề pháp lý mà Tòa án dùng {TARGET_MASK} để giải quyết, rồi viết hai truy vấn mà người cần tra cứu sẽ dùng để tìm đúng điều luật đó trong kho văn bản pháp luật:
1. "question": một câu hỏi pháp lý ngắn (tối đa 40 từ), tự đứng độc lập.
2. "situation": mô tả tình huống pháp lý khái quát trong 2 đến 4 câu, kết thúc bằng một câu hỏi.

Quy tắc bắt buộc:
- Không nêu tên, số hiệu, năm ban hành của bất kỳ văn bản pháp luật nào; không nêu số điều, khoản, điểm; không viết tắt tên luật (BLDS, BLHS, ...).
- Không nêu tên người, tổ chức, địa danh, số tiền, ngày tháng cụ thể; hãy khái quát hóa (ví dụ: "người vay", "một khoản vay", "người phạm tội").
- Chỉ dựa vào những gì đoạn nhận định thể hiện; không thêm nội dung của quy định mà đoạn văn không cho biết.
- Viết tiếng Việt tự nhiên như người dùng thật đặt câu hỏi.
- Đặt "usable": false nếu đoạn văn không cho thấy {TARGET_MASK} được dùng để giải quyết vấn đề pháp lý gì (ví dụ chỉ liệt kê căn cứ, chỉ nói về thủ tục tố tụng hoặc án phí, hoặc văn bản lỗi, khó hiểu). Khi đó để "question" và "situation" là chuỗi rỗng.

Trả về JSON:
{{"usable": true, "reason": "lý do ngắn nếu usable là false", "legal_issue": "vấn đề pháp lý, một câu", "question": "...", "situation": "..."}}"""
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]


def rewrite_fix_messages(messages, reply_text, problems):
    note = ('Truy vấn vừa viết vi phạm quy tắc: ' + '; '.join(problems)
            + '. Hãy viết lại cả hai truy vấn, tuân thủ đầy đủ các quy tắc, và trả về JSON cùng định dạng.')
    return list(messages) + [{'role': 'assistant', 'content': reply_text},
                             {'role': 'user', 'content': note}]


def validate_rewrite(obj):
    if not isinstance(obj.get('usable'), bool):
        return 'thiếu trường "usable" kiểu true/false'
    if obj['usable']:
        for name in ('question', 'situation'):
            if not isinstance(obj.get(name), str) or len(obj[name].strip()) < 10:
                return f'trường "{name}" rỗng hoặc quá ngắn'
    return None


def passages_block(labelled):
    """``labelled``: list of (label, passage)."""
    return '\n\n'.join(f'[{label}] {passage}' for label, passage in labelled)


def verify_messages(queries, labelled):
    """``queries``: {'question': text, 'situation': text} (only clean styles)."""
    query_lines = '\n'.join(
        f'Truy vấn {QUERY_LABEL[style]} ({"câu hỏi" if style == "question" else "tình huống"}): """{text}"""'
        for style, text in queries.items())
    labels = [label for label, _ in labelled]
    grade_example = ', '.join(f'"{label}": 0' for label in labels)
    per_query = ', '.join(f'"{QUERY_LABEL[s]}": {{"grades": {{{grade_example}}}, "self_contained": true}}'
                          for s in queries)
    user = f"""Đánh giá mức độ từng điều luật đáp ứng nhu cầu tra cứu của truy vấn.

{GRADE_SCALE}

{query_lines}

Các điều luật ứng viên:
{passages_block(labelled)}

Chấm điểm mọi điều luật cho từng truy vấn, độc lập với nhau, chỉ dựa vào nội dung điều luật. Đồng thời cho biết mỗi truy vấn có "self_contained" hay không: đủ rõ để biết cần tìm quy định về vấn đề gì mà không cần biết thêm chi tiết của vụ án.

Trả về JSON đúng dạng (thay các số 0 bằng điểm thực tế):
{{{per_query}, "note": "ghi chú ngắn"}}"""
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]


def _grade(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and float(value).is_integer() and 0 <= value <= 3:
        return int(value)
    if isinstance(value, str) and value.strip() in ('0', '1', '2', '3'):
        return int(value.strip())
    return None


def parse_grades(raw, labels):
    """{label: grade} for all labels or None."""
    if not isinstance(raw, dict):
        return None
    grades = {str(k).strip().strip('[]'): _grade(v) for k, v in raw.items()}
    if any(grades.get(label) is None for label in labels):
        return None
    return {label: grades[label] for label in labels}


def validate_verify(obj, labels, styles):
    for style in styles:
        part = obj.get(QUERY_LABEL[style])
        if not isinstance(part, dict):
            return f'thiếu khóa "{QUERY_LABEL[style]}"'
        if parse_grades(part.get('grades'), labels) is None:
            return f'"{QUERY_LABEL[style]}.grades" phải có điểm 0-3 cho mọi nhãn {labels}'
        if not isinstance(part.get('self_contained'), bool):
            return f'"{QUERY_LABEL[style]}.self_contained" phải là true/false'
    return None


def judge_messages(query, labelled):
    labels = [label for label, _ in labelled]
    example = ', '.join(f'"{label}": 0' for label in labels)
    user = f"""Đánh giá mức độ từng điều luật đáp ứng nhu cầu tra cứu của truy vấn.

{GRADE_SCALE}

Truy vấn: \"\"\"{query}\"\"\"

Các điều luật:
{passages_block(labelled)}

Chấm điểm mọi điều luật, độc lập với nhau, chỉ dựa vào nội dung điều luật (không dựa vào thứ tự xuất hiện).

Trả về JSON đúng dạng (thay các số 0 bằng điểm thực tế):
{{"grades": {{{example}}}}}"""
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]


def validate_judge(obj, labels):
    if parse_grades(obj.get('grades'), labels) is None:
        return f'"grades" phải có điểm 0-3 cho mọi nhãn {labels}'
    return None


# ---------------------------------------------------------------- mock replies
# Deterministic, offline stand-ins used by provider "mock" (tests and dry runs).

def _user(messages):
    return next((m['content'] for m in reversed(messages) if m['role'] == 'user'), '')


def _first_user(messages):
    return next((m['content'] for m in messages if m['role'] == 'user'), '')


def _mock_rewrite(messages):
    text = _first_user(messages)
    match = re.search(r'Đoạn nhận định:\n"""(.*?)"""', text, re.S)
    context = match.group(1) if match else ''
    plain = re.sub(r'\[QUY ĐỊNH[^\]]*\]', ' ', context)
    words = [w for w in re.findall(r'\w+', plain) if not w[0].isupper() and not w.isdigit()][:14]
    if len(words) < 5:
        return {'usable': False, 'reason': 'đoạn văn quá ngắn', 'legal_issue': '', 'question': '', 'situation': ''}
    topic = ' '.join(words)
    return {'usable': True, 'reason': '', 'legal_issue': topic,
            'question': f'Pháp luật quy định thế nào về {topic}?',
            'situation': f'Trong một vụ việc có tình tiết {topic}. Quy định nào được áp dụng?'}


def _labelled_passages(text):
    parts = re.split(r'\n\n(?=\[[A-Z0-9]+\] )', '\n\n' + text.strip())
    result = {}
    for part in parts:
        match = re.match(r'\[([A-Z0-9]+)\] (.*)', part, re.S)
        if match:
            result[match.group(1)] = match.group(2)
    return result


def _overlap_grades(query, passages):
    q = set(tokens(query))
    scores = {label: len(q & set(tokens(p))) / (len(q) or 1) for label, p in passages.items()}
    best = max(scores.values()) if scores else 0
    return {label: (3 if s == best and s > 0 else 1 if s > 0.3 else 0) for label, s in scores.items()}


def _mock_verify(messages):
    text = _user(messages)
    passages = _labelled_passages(text.split('Các điều luật ứng viên:', 1)[-1].split('\n\nChấm điểm', 1)[0])
    reply = {'note': 'mock'}
    for style, label in QUERY_LABEL.items():
        match = re.search(rf'Truy vấn {label} \([^)]*\): """(.*?)"""', text, re.S)
        if match:
            reply[label] = {'grades': _overlap_grades(match.group(1), passages), 'self_contained': True}
    return reply


def _mock_judge(messages):
    text = _user(messages)
    query = re.search(r'Truy vấn: """(.*?)"""', text, re.S)
    passages = _labelled_passages(text.split('Các điều luật:', 1)[-1].split('\n\nChấm điểm', 1)[0])
    return {'grades': _overlap_grades(query.group(1) if query else '', passages)}


register_mock('rewrite', _mock_rewrite)
register_mock('verify', _mock_verify)
register_mock('judge', _mock_judge)
