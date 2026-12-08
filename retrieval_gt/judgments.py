"""Judgment helpers: section boundaries, paragraphs and benchmark exclusion.

Section heading rules are adapted from ``server/extract_situations_rules.py``
(commit 8de0e0e), which built the rule-recall benchmark seeds.
"""

import json
import re
import unicodedata
from pathlib import Path

from .textnorm import fold, fold_with_positions

HEADINGS = {
    'NỘI DUNG VỤ ÁN': 'facts',
    'NỘI DUNG CỦA VỤ ÁN': 'facts',
    'NỘI DUNG VỤ VIỆC': 'facts',
    'NỘI DUNG VIỆC DÂN SỰ': 'facts',
    'NỘI DUNG VIỆC HÔN NHÂN VÀ GIA ĐÌNH': 'facts',
    'NHỮNG VẤN ĐỀ CỤ THỂ YÊU CẦU TÒA ÁN GIẢI QUYẾT': 'facts',
    'NHỮNG VẤN ĐỀ YÊU CẦU TÒA ÁN GIẢI QUYẾT': 'facts',
    'NHẬN THẤY': 'facts',
    'XÉT THẤY': 'application',
    'NHẬN ĐỊNH CỦA HỘI ĐỒNG XÉT XỬ': 'application',
    'NHẬN ĐỊNH CỦA TÒA ÁN': 'application',
    'NHẬN ĐỊNH NHƯ SAU': 'application',
    'NHẬN ĐỊNH': 'application',
    'QUYẾT ĐỊNH': 'decision',
}
HEADING_NAMES = sorted(HEADINGS, key=len, reverse=True)
HEADING_PATTERN = re.compile(r'\b(?:' + '|'.join(
    f'(?P<h{i}>' + r'\s*'.join(re.escape(word) for word in fold(name).split()) + ')'
    for i, name in enumerate(HEADING_NAMES)) + r')\b')
PARAGRAPH_BREAK = re.compile(r'\r?\n[ \t\r]*\n|[.!?;:]["”\')\]]*[ \t\r]*\n[ \t]*')
PAGE_MARKER = re.compile(r'(?i)#{2,6}[ \t]*Page[ \t]*(?:\{[ \t]*)?\d+(?:[ \t]*/[ \t]*\d+)*(?:[ \t]*\})?(?![\w/])')
LISTING_START = re.compile(r'^\W*(?:can\s+cu|ap\s+dung|vi\s+cac\s+le|vi\s+nhung\s+le|bo\s+sung\s+can\s+cu)\b')


def find_headings(text):
    """Section headings with start/end offsets in ``text`` and their role."""
    shadow, positions = fold_with_positions(text)
    headings = []
    for match in HEADING_PATTERN.finditer(shadow):
        start = positions[match.start()]
        end = positions[match.end() - 1] + 1
        while end < len(text) and unicodedata.combining(text[end]):
            end += 1
        name = HEADING_NAMES[int(match.lastgroup[1:])]
        prefix = text[text.rfind('\n', 0, start) + 1:start]
        line_end = text.find('\n', end)
        suffix = text[end:line_end if line_end >= 0 else len(text)]
        at_line_start = not re.sub(r'[\s#*\d\[\]().:–-]', '', prefix)
        standalone = not suffix.strip(' \t\r:*#.;')
        colon = suffix.lstrip(' \t*').startswith(':')
        upper = text[start:end].isupper()
        if HEADINGS[name] == 'decision':
            valid = ((at_line_start and standalone) or (colon and (upper or at_line_start))
                     or (upper and bool(re.match(r'\s*(?:1|I)[.)]', suffix))))
        else:
            valid = (at_line_start and (standalone or colon)) or upper
        if valid:
            headings.append({'start': start, 'end': end, 'heading': name, 'role': HEADINGS[name]})
    return headings


def sections(text):
    """Return {'facts': (s, e), 'application': (s, e)} for the parts found.

    The application (reasoning) section runs from its heading to the first
    decision heading after it. A decision title before the facts is the
    document title, not its operative part, and is ignored.
    """
    headings = find_headings(text)
    first_facts = next((h['start'] for h in headings if h['role'] == 'facts'), None)
    headings = [h for h in headings
                if not (h['role'] == 'decision' and first_facts is not None and h['start'] < first_facts)]
    result = {}

    def body_start(heading):
        start = heading['end']
        while start < len(text) and text[start] in ' \t\r\n:*#.':
            start += 1
        return start
    application = next((h for h in headings if h['role'] == 'application'), None)
    if application:
        decision = next((h for h in headings if h['role'] == 'decision' and h['start'] > application['end']), None)
        result['application'] = (body_start(application), decision['start'] if decision else len(text))
    facts = next((h for h in headings if h['role'] == 'facts'), None)
    if facts:
        stop = application['start'] if application and application['start'] > facts['end'] else None
        if stop is None:
            stop = next((h['start'] for h in headings if h['start'] > facts['end']), len(text))
        result['facts'] = (min(body_start(facts), stop), stop)
    return result


def paragraph_spans(text, start=0, end=None):
    """(start, end) offsets of paragraphs of ``text[start:end]`` in ``text`` offsets."""
    end = len(text) if end is None else end
    segment = text[start:end]
    spans, cursor = [], 0
    for boundary in PARAGRAPH_BREAK.finditer(segment):
        stop = boundary.start() + (1 if segment[boundary.start()] in '.!?;:' else 0)
        if segment[cursor:stop].strip():
            spans.append((start + cursor, start + stop))
        cursor = boundary.end()
    if segment[cursor:].strip():
        spans.append((start + cursor, end))
    return spans


def context_window(text, span, section, min_chars=250, max_chars=1500):
    """Paragraph containing ``span`` (inside ``section``), widened to the previous
    paragraph when short and trimmed around the span when long.
    Returns (context_start, context_end) or None."""
    paragraphs = paragraph_spans(text, *section)
    index = next((i for i, (s, e) in enumerate(paragraphs) if s <= span[0] < e), None)
    if index is None:
        return None
    start, end = paragraphs[index]
    if end - start < min_chars and index > 0:
        start = paragraphs[index - 1][0]
    if end - start > max_chars:
        centre = (span[0] + span[1]) // 2
        new_start = max(start, min(centre - max_chars // 2, end - max_chars))
        end = min(end, new_start + max_chars)
        start = new_start
        # Start at the first full sentence of the window when one begins before the span.
        sentence = text.find('. ', start, span[0])
        if sentence != -1:
            start = sentence + 2
    return start, end


def is_listing(paragraph):
    """'Căn cứ ...', 'Áp dụng ...', 'Vì các lẽ trên' paragraphs only enumerate provisions."""
    return bool(LISTING_START.match(fold(paragraph)))


def count_provisions(paragraph):
    return len(re.findall(r'\bdieu\s+\d', fold(paragraph)))


def clean(text):
    """One line of text: page markers removed, PDF line wraps and runs of spaces collapsed."""
    text = PAGE_MARKER.sub(' ', text or '')
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lstrip(':*#-–. ').strip()


JUDGMENT_ID = re.compile(r'congbobanan\.toaan\.gov\.vn/\d*ta(\d+)t\d*cvn', re.IGNORECASE)


def benchmark_exclusions(files):
    """Judgment doc_names and official numbers used by benchmark files.

    doc_name is taken from ``pdf_url``/``web_url`` (``.../3ta<doc_name>t1cvn/``) and
    from a numeric ``id``; official numbers (e.g. ``3/2026/LĐ-ST``) let the miner
    also drop other judgments of the same case chain.
    """
    names, numbers = set(), set()
    for path in files:
        path = Path(path)
        if not path.exists():
            continue
        with path.open(encoding='utf-8', errors='replace') as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                names.update(JUDGMENT_ID.findall(line))
                if isinstance(row, dict):
                    if re.fullmatch(r'\d+', str(row.get('id', ''))):
                        names.add(str(row['id']))
                    source = row.get('source_judgment') or {}
                    if isinstance(source, dict) and source.get('number'):
                        numbers.add(normalize_case_number(source['number']))
    numbers.discard('')
    return names, numbers


def normalize_case_number(value):
    return re.sub(r'\s+', '', fold(str(value or ''))).replace('-', '')
