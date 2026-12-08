"""Vietnamese text normalisation, legal-reference masking and leakage checks.

All legal-reference patterns run on a *folded* shadow of the text (lowercase,
no diacritics, đ -> d) and are mapped back to the original offsets, so case,
accent and OCR spacing variants are matched without changing the original.
"""

import difflib
import re
import unicodedata

TARGET_MASK = '[QUY ĐỊNH CẦN TÌM]'
JOINERS = {'', 'va', 'hoac', 'cua', 'theo', 'tai', 'quydinhtai', 'vacac'}
OTHER_MASK = '[QUY ĐỊNH]'

SEP = r'\s*(?:,|;|-|–|\bva\b|\bhoac\b|\bden\b)\s*'
POINT = r'diem\s+[a-z](?!\w)(?:' + SEP + r'[a-z](?!\w))*'
NUMBERED = r'(?:khoan|dieu)\s+\d+[a-z]?(?!\w)(?:' + SEP + r'\d+[a-z]?(?!\w))*'
ELEMENT = r'(?:cac\s+)?(?:' + POINT + '|' + NUMBERED + ')'
# "điểm a, b khoản 1, 2 Điều 51, 52 và Điều 54 của" ...
PROVISION = re.compile(
    r'\b' + ELEMENT + r'(?:(?:' + SEP + r'|\s+)' + ELEMENT + r')*'
    + r'(?:\s*,?\s*(?:cua|tai|theo)?\s*(?=bo\s+luat|luat\b|phap\s+lenh|nghi\s+dinh|nghi\s+quyet|thong\s+tu))?'
)
DOC_NUMBER = re.compile(r'\b(?:so\s*:?\s*)?\d+\s*/\s*(?:19|20)\d{2}\s*/\s*[a-z0-9]+(?:\s*-\s*[a-z0-9]+)*')
ABBREVIATION = re.compile(r'\b(?:blds|blhs|blttds|bltths|blld|bltt|lhngd|lhn&gd|ldd|lxlvphc|ttlt|nq-hdtp|nd-cp)\b'
                          r'(?:\s*(?:nam\s+)?(?:19|20)\d{2}(?!\d))?')
DECREE = re.compile(
    r'\b(?:nghi\s+dinh|nghi\s+quyet|thong\s+tu(?:\s+lien\s+tich)?|quyet\s+dinh|chi\s+thi|an\s+le|cong\s+van)'
    r'\s+(?:so\s*:?\s*)?\d+[\w/.\-]*')
LAW_KEYWORD = r'(?:bo\s+luat|(?<!phap\s)luat(?!\s+su\b)|phap\s+lenh)'
YEAR_SUFFIX = r'(?:\s*(?:,\s*)?(?:nam\s+)?(?:19|20)\d{2})?(?:\s+so\s+\d+[\w/.\-]*)?(?:\s*\(\s*(?:sua\s+doi[^)]{0,60})?\))?'


def fold(text):
    text = unicodedata.normalize('NFKD', (text or '').lower().replace('đ', 'd').replace('Đ', 'd'))
    return ''.join(char for char in text if not unicodedata.combining(char))


def fold_with_positions(text):
    """Folded text plus, for every folded character, its index in ``text``."""
    letters, positions = [], []
    for index, char in enumerate(text):
        for folded in fold(char):
            letters.append(folded)
            positions.append(index)
    return ''.join(letters), positions


def tokens(text):
    return re.findall(r'\w+', fold(text))


def normalize_space(text):
    return re.sub(r'\s+', ' ', text or '').strip()


def law_name_key(text):
    """Key of a law name: 'Bộ luật Dân sự số 91/2015/QH13' -> 'dan su'."""
    folded = fold(text)
    # "Pháp lệnh số 10/2009/UBTVQH12 Án phí, lệ phí tòa án": the name follows the number.
    leading = re.match(r'^\s*(?:bo\s+luat|luat|phap\s+lenh)?\s*so\s*:?\s*\S*\d\S*\s+(.+)$', folded)
    if leading:
        folded = leading.group(1)
    folded = re.sub(r'\bso\s*:?\s*(?:\d|khong\s+so\b).*$', '', folded)
    folded = re.sub(r'\b\d+\s*/\s*\d{4}\s*/\s*\S+', ' ', folded)
    folded = re.sub(r'[^\w\s]', ' ', folded)
    folded = ' '.join(folded.split())
    folded = re.sub(r'^(?:bo\s+luat|luat|phap\s+lenh)\b\s*', '', folded)
    folded = re.sub(r'\bso\s+(?:\d.*|khong\s+so.*)$', '', folded)
    folded = re.sub(r'\b(?:nam\s+)?(?:19|20)\d{2}\b.*$', '', folded)
    folded = re.sub(r'\b(?:sua\s+doi|hien\s+hanh)\b.*$', '', folded)
    return ' '.join(folded.split())


def years_in(text):
    return [int(y) for y in re.findall(r'(?<!\d)((?:19|20)\d{2})(?!\d)', text or '')]


class LegalRefMasker:
    """Mask provisions, law names, decree numbers and abbreviations.

    ``law_names`` are law name keys (see :func:`law_name_key`) of the corpus, so
    ``Luật Hôn nhân và gia đình năm 2014`` is masked as a whole.
    """

    def __init__(self, law_names=()):
        names = sorted({n for n in law_names if n and len(n) >= 3}, key=len, reverse=True)
        alternation = '|'.join(r'\s+'.join(map(re.escape, name.split())) for name in names)
        self.named = re.compile(r'\b' + LAW_KEYWORD + r'\s+(?:' + alternation + r')\b') if names else None
        named = (LAW_KEYWORD + r'\s+(?:' + alternation + r')\b' + YEAR_SUFFIX) if names else None
        generic = LAW_KEYWORD + r'(?:\s+(?:nay|tren|do)\b)?' + YEAR_SUFFIX
        self.law = re.compile(r'\b(?:' + (named + '|' if named else '') + generic + r')')

    def spans(self, text):
        """Sorted, merged (start, end) spans of legal references in original offsets."""
        shadow, positions = fold_with_positions(text)
        found = []
        for pattern in (PROVISION, self.law, DECREE, DOC_NUMBER, ABBREVIATION):
            for match in pattern.finditer(shadow):
                if match.end() > match.start():
                    found.append((positions[match.start()], positions[match.end() - 1] + 1))
        found.sort()
        merged = []
        for start, end in found:
            # Join references separated only by spaces, commas or connectives.
            gap = re.sub(r'[\s,;.]', '', fold(text[merged[-1][1]:start])) if merged else None
            if merged and (start <= merged[-1][1] or gap in JOINERS):
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        return merged

    def mask(self, text, target=None):
        """Replace references; the one overlapping ``target`` (start, end) gets TARGET_MASK."""
        out, cursor, target_masked = [], 0, False
        for start, end in self.spans(text):
            hit = target is not None and start < target[1] and target[0] < end
            out.append(text[cursor:start])
            out.append(TARGET_MASK if hit else OTHER_MASK)
            target_masked = target_masked or hit
            cursor = end
        out.append(text[cursor:])
        if target is not None and not target_masked:
            raise ValueError('target span is not inside a recognised legal reference')
        return ''.join(out)

    def leaks(self, query, law_key=None):
        """Reasons why a generated query reveals the citation (empty list = clean)."""
        shadow = fold(query)
        reasons = []
        if re.search(r'\b(?:dieu|khoan|diem)\s+\d', shadow):
            reasons.append('provision_number')
        if DOC_NUMBER.search(shadow) or DECREE.search(shadow):
            reasons.append('document_number')
        if ABBREVIATION.search(shadow):
            reasons.append('law_abbreviation')
        if self._mentions_law(shadow, law_key):
            reasons.append('law_name')
        if MASK_TOKEN_RE.search(query):
            reasons.append('mask_token')
        return reasons

    def _mentions_law(self, shadow, law_key):
        if re.search(r'\b(?:bo\s+luat|phap\s+lenh)\b', shadow):
            return True
        if law_key and re.search(r'\bluat\s+' + r'\s+'.join(map(re.escape, law_key.split())) + r'\b', shadow):
            return True
        return bool(self.named and self.named.search(shadow))


MASK_TOKEN_RE = re.compile(r'\[\s*QUY\s+ĐỊNH', re.IGNORECASE)


def longest_common_run(query, document):
    """Length in tokens of the longest common contiguous token run."""
    a, b = tokens(query), tokens(document)
    if not a or not b:
        return 0
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return matcher.find_longest_match(0, len(a), 0, len(b)).size


def overlap_features(query, heading, text):
    """Lexical overlap of a query with its gold article (for analysis, not filtering)."""
    q = set(tokens(query))
    h = set(tokens(heading))
    t = set(tokens(text))
    return {
        'heading_token_recall': round(len(q & h) / len(h), 3) if h else None,
        'query_token_in_article': round(len(q & t) / len(q), 3) if q else None,
        'longest_common_run': longest_common_run(query, text),
    }
