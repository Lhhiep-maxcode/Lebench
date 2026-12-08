"""S0: article-level corpus (one unit per "Điều") and the law-version index.

Input: the legal corpus snapshot (``data/train-*.jsonl.gz``; fields id, title,
so_ky_hieu, loai_van_ban, ngay_ban_hanh, ngay_co_hieu_luc, ngay_het_hieu_luc,
full_content). Output in ``<work>/corpus``:

* ``units.sqlite``  table ``units`` (one row per article) and ``docs``
* ``law_index.json`` law name key -> versions (base codes, laws, ordinances)
* ``stats.json``
"""

import glob
import gzip
import json
import logging
import re
import sqlite3
import threading
from datetime import date
from multiprocessing import Pool
from pathlib import Path

from .textnorm import fold, law_name_key, years_in

log = logging.getLogger(__name__)

ARTICLE = re.compile(r'(?m)^[ \t]*(?:Điều|ĐIỀU)[ \t]+(\d+[a-zđ]?)[ \t]*(?:[.:][ \t]*([^\n]*)|[ \t]*$)')
STRUCTURE = re.compile(
    r'(?m)^[ \t]*(?P<kind>Phần|PHẦN|Chương|CHƯƠNG|Mục|MỤC|Tiểu mục|TIỂU MỤC)[ \t]+'
    r'(?P<label>thứ[ \t]+[^\s\n]+|THỨ[ \t]+[^\s\n]+|[IVXLCDM]+\b|\d+[a-z]?\b)[ \t.:]*(?P<rest>[^\n]*)$')
LEVEL = {'phan': 0, 'chuong': 1, 'muc': 2, 'tieu muc': 3}
BASE_LAW_TYPES = ('Bộ luật', 'Luật', 'Pháp lệnh')
MAX_UNIT_CHARS = 60000
NO_ARTICLE_CHARS = 20000

SCHEMA = """
CREATE TABLE IF NOT EXISTS units (
  id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, ord INTEGER NOT NULL, article TEXT,
  dup INTEGER NOT NULL DEFAULT 0, heading TEXT, path TEXT, text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS docs (
  doc_id TEXT PRIMARY KEY, title TEXT, so_ky_hieu TEXT, loai_van_ban TEXT,
  ngay_ban_hanh TEXT, ngay_co_hieu_luc TEXT, ngay_het_hieu_luc TEXT,
  is_amendment INTEGER NOT NULL DEFAULT 0, n_units INTEGER NOT NULL DEFAULT 0
);
"""


def parse_date(value):
    """'dd/mm/yyyy' or 'yyyy-mm-dd' -> ISO string, else None."""
    if not value:
        return None
    value = str(value).strip()
    match = re.fullmatch(r'(\d{1,2})/(\d{1,2})/(\d{4})', value)
    try:
        if match:
            return date(int(match.group(3)), int(match.group(2)), int(match.group(1))).isoformat()
        match = re.match(r'(\d{4})-(\d{2})-(\d{2})', value)
        if match:
            return date(*map(int, match.groups())).isoformat()
    except ValueError:
        return None
    return None


def unit_id(doc_id, article, dup=0):
    base = f'{doc_id}-D{article}'
    return base if not dup else f'{base}~{dup + 1}'


def is_amendment(title):
    folded = fold(title)
    return bool(re.search(r'\bsua\s+doi\b|\bbo\s+sung\s+mot\s+so\b|\bbai\s+bo\b', folded))


def _structure_title(content, match):
    rest = match.group('rest').strip()
    if rest:
        return rest
    tail = content[match.end():match.end() + 300].lstrip('\n')
    line = tail.split('\n', 1)[0].strip()
    if line and not ARTICLE.match(line) and not STRUCTURE.match(line) and len(line) < 250:
        return line
    return ''


def split_articles(content):
    """Return a list of dicts: article, heading, path, text (the "Điều ..." block).

    Text of an article runs to the next article or the next structural heading
    (Phần / Chương / Mục), so chapter titles do not bleed into article text.
    """
    events = []
    for match in ARTICLE.finditer(content):
        events.append((match.start(), 'article', match))
    for match in STRUCTURE.finditer(content):
        events.append((match.start(), 'structure', match))
    events.sort(key=lambda event: event[0])
    path = {}
    units = []
    for index, (start, kind, match) in enumerate(events):
        if kind == 'structure':
            level_key = fold(match.group('kind'))
            level = LEVEL.get(level_key, 3)
            for deeper in [k for k in path if k >= level]:
                del path[deeper]
            name = f"{match.group('kind').title()} {match.group('label')}"
            title = _structure_title(content, match)
            path[level] = f'{name}. {title}' if title else name
            continue
        end = events[index + 1][0] if index + 1 < len(events) else len(content)
        text = content[start:end].strip()
        heading = (match.group(2) or '').strip()
        if not heading:
            lines = text.split('\n')
            following = lines[1].strip() if len(lines) > 1 else ''
            if following and len(following) < 250 and not re.match(r'^\d+[.)]', following):
                heading = following
        units.append({
            'article': match.group(1),
            'heading': heading[:500],
            'path': ' > '.join(path[k] for k in sorted(path)),
            'text': text[:MAX_UNIT_CHARS],
        })
    return units


def document_units(record):
    """Units of one corpus record; a document without articles becomes one unit 'D0'."""
    content = record.get('full_content') or ''
    if not content.strip():
        return []
    doc_id = str(record['id'])
    units = split_articles(content)
    if not units:
        units = [{'article': '0', 'heading': '', 'path': '', 'text': content.strip()[:NO_ARTICLE_CHARS]}]
    seen = {}
    rows = []
    for order, unit in enumerate(units):
        dup = seen.get(unit['article'], 0)
        seen[unit['article']] = dup + 1
        rows.append((unit_id(doc_id, unit['article'], dup), doc_id, order, unit['article'], dup,
                     unit['heading'], unit['path'], unit['text']))
    return rows


def document_meta(record, n_units):
    title = record.get('title') or ''
    return (str(record['id']), title, record.get('so_ky_hieu'), record.get('loai_van_ban'),
            parse_date(record.get('ngay_ban_hanh')), parse_date(record.get('ngay_co_hieu_luc')),
            parse_date(record.get('ngay_het_hieu_luc')), int(is_amendment(title)), n_units)


def _process_shard(args):
    path, exclude_types = args
    units, docs = [], []
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            record = json.loads(line)
            if record.get('loai_van_ban') in exclude_types:
                continue
            rows = document_units(record)
            if rows:
                units.extend(rows)
                docs.append(document_meta(record, len(rows)))
    return units, docs


def build_corpus(paths, workers=16, exclude_types=('Bản dịch văn bản',), max_shards=None, progress=False):
    """Build ``units.sqlite`` and ``law_index.json``. Rebuilds from scratch."""
    shards = sorted(glob.glob(str(paths.legal_corpus_dir / 'data' / 'train-*.jsonl.gz')))
    if not shards:
        raise FileNotFoundError(f'no data/train-*.jsonl.gz under {paths.legal_corpus_dir} '
                                '(set RGT_LEGAL_CORPUS_DIR)')
    if max_shards:
        shards = shards[:max_shards]
    db_path = paths.units_db
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix('.sqlite.tmp')
    if tmp_path.exists():
        tmp_path.unlink()
    connection = sqlite3.connect(tmp_path)
    connection.executescript('PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;' + SCHEMA)
    n_units = n_docs = 0
    bar = _bar(progress, len(shards), 'build-corpus')
    with Pool(max(1, workers)) as pool:
        for units, docs in pool.imap(_process_shard, [(s, set(exclude_types)) for s in shards]):
            connection.executemany('INSERT INTO units VALUES (?,?,?,?,?,?,?,?)', units)
            connection.executemany('INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?)', docs)
            n_units += len(units)
            n_docs += len(docs)
            if bar:
                bar.update(1)
    if bar:
        bar.close()
    connection.execute('CREATE INDEX IF NOT EXISTS units_doc ON units(doc_id, ord)')
    connection.commit()
    connection.close()
    tmp_path.replace(db_path)
    index = build_law_index(db_path)
    paths.law_index.write_text(json.dumps(index, ensure_ascii=False), encoding='utf-8')
    stats = {'shards': len(shards), 'documents': n_docs, 'units': n_units,
             'law_index_keys': len(index), 'law_index_docs': sum(len(v) for v in index.values()),
             'excluded_types': list(exclude_types)}
    (paths.units_db.parent / 'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def build_law_index(db_path):
    """name key -> versions of base codes/laws/ordinances (amendment laws excluded)."""
    connection = sqlite3.connect(db_path)
    rows = connection.execute(
        'SELECT doc_id, title, so_ky_hieu, loai_van_ban, ngay_ban_hanh, ngay_co_hieu_luc, ngay_het_hieu_luc '
        'FROM docs WHERE is_amendment = 0 AND loai_van_ban IN (%s)' % ','.join('?' * len(BASE_LAW_TYPES)),
        BASE_LAW_TYPES).fetchall()
    connection.close()
    index = {}
    for doc_id, title, number, kind, issued, effective, expired in rows:
        key = law_name_key(title)
        if not key:
            continue
        effective = effective or issued
        years = sorted({*(years_in(number or '')[:1]), *([int(issued[:4])] if issued else []),
                        *([int(effective[:4])] if effective else [])})
        index.setdefault(key, []).append({
            'doc_id': doc_id, 'title': title, 'type': kind, 'so_ky_hieu': number,
            'issued': issued, 'effective': effective, 'expired': expired, 'years': years,
        })
    for versions in index.values():
        versions.sort(key=lambda v: (v['effective'] or v['issued'] or '', v['doc_id']))
    return index


def _bar(progress, total, desc):
    if not progress:
        return None
    try:
        from tqdm import tqdm
        return tqdm(total=total, desc=desc)
    except ImportError:
        return None


class UnitStore:
    """Read access to ``units.sqlite`` (safe to open once per process)."""

    def __init__(self, db_path):
        if not Path(db_path).exists():
            raise FileNotFoundError(f'{db_path} not found: run `python -m retrieval_gt build-corpus` first')
        self.connection = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True, check_same_thread=False)
        self.lock = threading.Lock()  # one connection shared by LLM worker threads

    def get(self, uid):
        with self.lock:
            return self._get(uid)

    def _get(self, uid):
        row = self.connection.execute(
            'SELECT u.id, u.doc_id, u.ord, u.article, u.heading, u.path, u.text, d.title, d.so_ky_hieu, '
            'd.loai_van_ban, d.ngay_co_hieu_luc, d.ngay_het_hieu_luc FROM units u JOIN docs d '
            'ON u.doc_id = d.doc_id WHERE u.id = ?', (uid,)).fetchone()
        if row is None:
            return None
        keys = ('id', 'doc_id', 'ord', 'article', 'heading', 'path', 'text', 'title', 'so_ky_hieu',
                'loai_van_ban', 'effective', 'expired')
        return dict(zip(keys, row))

    def neighbours(self, uid, count=2):
        """Up to ``count`` other articles of the same document closest in order."""
        with self.lock:
            unit = self.connection.execute('SELECT doc_id, ord FROM units WHERE id = ?', (uid,)).fetchone()
            if unit is None:
                return []
            doc_id, order = unit
            rows = self.connection.execute(
                "SELECT id FROM units WHERE doc_id = ? AND id != ? AND dup = 0 AND article != '0' "
                'ORDER BY ABS(ord - ?), ord LIMIT ?', (doc_id, uid, order, count)).fetchall()
        return [row[0] for row in rows]

    def doc_articles(self, doc_ids):
        """doc_id -> {article: (unit_id, heading)} for first occurrences only."""
        result = {}
        doc_ids = list(doc_ids)
        for start in range(0, len(doc_ids), 500):
            chunk = doc_ids[start:start + 500]
            for uid, doc_id, article, heading in self.connection.execute(
                    'SELECT id, doc_id, article, heading FROM units WHERE dup = 0 AND doc_id IN (%s)'
                    % ','.join('?' * len(chunk)), chunk):
                result.setdefault(doc_id, {})[article] = (uid, heading)
        return result

    def iter_units(self, batch=5000):
        cursor = self.connection.execute(
            'SELECT u.id, u.doc_id, u.article, u.heading, u.path, u.text, d.title, d.so_ky_hieu, d.loai_van_ban, '
            'd.ngay_ban_hanh, d.ngay_co_hieu_luc, d.ngay_het_hieu_luc, d.is_amendment '
            'FROM units u JOIN docs d ON u.doc_id = d.doc_id ORDER BY u.doc_id, u.ord')
        keys = ('id', 'doc_id', 'article', 'heading', 'path', 'text', 'title', 'so_ky_hieu', 'loai_van_ban',
                'issued', 'effective', 'expired', 'is_amendment')
        while True:
            rows = cursor.fetchmany(batch)
            if not rows:
                return
            for row in rows:
                yield dict(zip(keys, row))

    def count(self):
        return self.connection.execute('SELECT COUNT(*) FROM units').fetchone()[0]


def days_between(first_iso, second_iso):
    return (date.fromisoformat(second_iso) - date.fromisoformat(first_iso)).days


class LawResolver:
    """Map a cited law name (+ optional year) and a judgment date to one corpus document.

    Without an explicit year, the version in force on the judgment date is used;
    if a newer version took effect less than ``ambiguity_days`` before the
    judgment, the older one may still govern the dispute, so the citation is
    reported as ``version_ambiguous`` instead of guessed.
    """

    def __init__(self, index, ambiguity_days=730):
        self.index = index
        self.ambiguity_days = ambiguity_days
        self.keys = sorted(index, key=len, reverse=True)

    def key_for(self, law_name):
        key = law_name_key(law_name or '')
        if not key:
            return None
        if key in self.index:
            return key
        for candidate in self.keys:  # parser noise such as "hình sự xử phạt"
            if key.startswith(candidate + ' '):
                return candidate
        return None

    def resolve(self, law_name, year=None, judgment_date=None):
        """Return ``(version, method)``; version is None when unresolved and method says why."""
        key = self.key_for(law_name)
        if key is None:
            return None, 'unknown_law'
        versions = self.index[key]
        if year:
            hits = [v for v in versions if year in v['years']]
            if len(hits) == 1:
                return hits[0], 'explicit_year'
            if not hits:
                return None, 'year_not_in_corpus'
            versions = hits
        if not judgment_date:
            return None, 'no_judgment_date'
        in_force = [v for v in versions if v['effective'] and v['effective'] <= judgment_date
                    and (not v['expired'] or judgment_date < v['expired'])]
        if not in_force:
            return None, 'no_version_in_force'
        chosen = in_force[-1]
        if year:
            return chosen, 'explicit_year'
        older = [v for v in self.index[key] if (v['effective'] or '') < chosen['effective']]
        if older and days_between(chosen['effective'], judgment_date) < self.ambiguity_days:
            return None, 'version_ambiguous'
        return chosen, 'judgment_date'


def load_law_index(paths):
    if not paths.law_index.exists():
        raise FileNotFoundError(f'{paths.law_index} not found: run `python -m retrieval_gt build-corpus` first')
    return json.loads(paths.law_index.read_text(encoding='utf-8'))


def unit_passage(unit, max_chars=None):
    """Text shown to LLM judges and written to the BEIR corpus."""
    text = unit['text'] if not max_chars or len(unit['text']) <= max_chars else unit['text'][:max_chars] + ' …'
    header = unit.get('title') or ''
    if unit.get('path'):
        header += ' — ' + unit['path']
    return f'{header}\n{text}' if header else text
