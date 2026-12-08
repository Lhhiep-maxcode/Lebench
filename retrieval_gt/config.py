"""Configuration from environment variables and an optional ``.env`` file.

Every machine-specific value (corpus locations, output folder, LLM endpoint,
model, keys) is read from the environment so the code can move to another
server unchanged. Variables already set in the process environment win over
the ``.env`` file.
"""

import glob
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_LINE = re.compile(r'^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$')
ROLES = ('rewrite', 'verify', 'judge')


def parse_env_file(path):
    """Parse KEY=VALUE lines: comments, blank lines, quotes and ``export`` are handled."""
    values = {}
    for raw in Path(path).read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        match = ENV_LINE.match(line)
        if not match:
            continue
        key, value = match.group(1), match.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        else:
            value = re.split(r'\s+#', value, maxsplit=1)[0].strip()
        values[key] = value
    return values


def load_env(path=None, override=None):
    """Load a .env file into ``os.environ``. Returns the keys that were set.

    The file is ``path``, else ``$RGT_ENV_FILE``, else ``<repo>/.env``. A missing
    file is not an error: all settings can come from the real environment.
    Values in the file override variables already set in the process (a stale
    ``OPENAI_API_KEY`` exported by a shell profile must not shadow the project
    file); set ``RGT_ENV_NO_OVERRIDE=1`` to let the process environment win.
    """
    if override is None:
        override = os.environ.get('RGT_ENV_NO_OVERRIDE', '').strip().lower() not in ('1', 'true', 'yes')
    path = Path(path or os.environ.get('RGT_ENV_FILE') or REPO_ROOT / '.env')
    if not path.is_file():
        return []
    loaded = []
    for key, value in parse_env_file(path).items():
        current = os.environ.get(key)
        if current is not None and current != value:
            if not override:
                continue
            log.warning('%s from %s overrides the value already set in the environment', key, path.name)
        os.environ[key] = value
        loaded.append(key)
    return loaded


def env(name, default=None):
    value = os.environ.get(name)
    return default if value is None or value.strip() == '' else value.strip()


def resolve_path(value):
    """Relative paths are relative to the repository root, not the current directory."""
    path = Path(os.path.expanduser(str(value)))
    return path if path.is_absolute() else REPO_ROOT / path


def split_list(value):
    return [part.strip() for part in re.split(r'[,;\n]', value or '') if part.strip()]


@dataclass
class Paths:
    legal_corpus_dir: Path
    judgment_corpus_dir: Path
    work_dir: Path
    benchmark_files: list = field(default_factory=list)

    @classmethod
    def from_env(cls):
        patterns = split_list(env('RGT_BENCHMARK_FILES', 'input/*.jsonl'))
        files = []
        for pattern in patterns:
            matches = sorted(glob.glob(str(resolve_path(pattern))))
            files.extend(Path(m) for m in matches)
        return cls(
            legal_corpus_dir=resolve_path(env('RGT_LEGAL_CORPUS_DIR', 'corpus/vietnamese-legal-corpus')),
            judgment_corpus_dir=resolve_path(env('RGT_JUDGMENT_CORPUS_DIR', 'corpus/cbba-toaan-gov-vn')),
            work_dir=resolve_path(env('RGT_WORK_DIR', 'output/retrieval_gt')),
            benchmark_files=files,
        )

    # Stage locations inside the work directory.
    @property
    def units_db(self):
        return self.work_dir / 'corpus' / 'units.sqlite'

    @property
    def law_index(self):
        return self.work_dir / 'corpus' / 'law_index.json'

    def stage(self, name):
        path = self.work_dir / name
        path.mkdir(parents=True, exist_ok=True)
        return path


# Defaults of every LLM field. Each field is looked up as
#   RGT_LLM_<ROLE>_<FIELD>  ->  RGT_LLM_<FIELD>  ->  fallback variable  ->  default
LLM_DEFAULTS = {
    'PROVIDER': 'openai',            # openai | litellm | mock
    'MODEL': None,
    'BASE_URL': None,
    'API_KEY': None,
    'TEMPERATURE': None,             # empty = do not send (reasoning models reject it)
    'MAX_TOKENS': '4096',
    'MAX_TOKENS_PARAM': 'max_tokens',  # max_tokens | max_completion_tokens | none
    'REASONING_EFFORT': None,        # e.g. low / medium / high; empty = do not send
    'RESPONSE_FORMAT': 'json_object',  # json_object | none
    'EXTRA_BODY': None,              # JSON object merged into the request body
    'TIMEOUT': '300',
    'MAX_RETRIES': '6',
    'CONCURRENCY': '8',
    'PRICE_INPUT_PER_M': None,       # USD per 1M input tokens, for cost estimates only
    'PRICE_OUTPUT_PER_M': None,
}
LLM_FALLBACK = {'API_KEY': 'OPENAI_API_KEY', 'BASE_URL': 'OPENAI_BASE_URL', 'MODEL': 'OPENAI_MODEL'}


@dataclass
class LLMSettings:
    role: str
    provider: str
    model: str
    base_url: str = None
    api_key: str = None
    temperature: float = None
    max_tokens: int = 4096
    max_tokens_param: str = 'max_tokens'
    reasoning_effort: str = None
    response_format: str = 'json_object'
    extra_body: dict = None
    timeout: float = 300.0
    max_retries: int = 6
    concurrency: int = 8
    price_input_per_m: float = None
    price_output_per_m: float = None

    def describe(self):
        """Settings without the API key, safe to log or store in run metadata."""
        data = dict(self.__dict__)
        data['api_key'] = '<set>' if self.api_key else None
        return data

    def cost(self, prompt_tokens, completion_tokens):
        if self.price_input_per_m is None or self.price_output_per_m is None:
            return None
        return (prompt_tokens * self.price_input_per_m + completion_tokens * self.price_output_per_m) / 1e6


def _lookup(role, name):
    for key in (f'RGT_LLM_{role.upper()}_{name}', f'RGT_LLM_{name}', LLM_FALLBACK.get(name)):
        if key:
            value = env(key)
            if value is not None:
                return value
    return LLM_DEFAULTS[name]


def _number(value, kind, name):
    if value is None:
        return None
    try:
        return kind(value)
    except ValueError as exc:
        raise ValueError(f'{name} must be a {kind.__name__}, got {value!r}') from exc


def llm_settings(role):
    """Resolve the LLM settings of one pipeline role (rewrite, verify or judge)."""
    if role not in ROLES:
        raise ValueError(f'unknown LLM role {role!r}; expected one of {ROLES}')
    get = lambda name: _lookup(role, name)  # noqa: E731
    provider = (get('PROVIDER') or 'openai').lower()
    if provider not in ('openai', 'litellm', 'mock'):
        raise ValueError(f'RGT_LLM_PROVIDER must be openai, litellm or mock, got {provider!r}')
    model = get('MODEL')
    if not model:
        if provider != 'mock':
            raise ValueError(f'No model for role {role}: set RGT_LLM_MODEL or RGT_LLM_{role.upper()}_MODEL')
        model = 'mock'
    extra = get('EXTRA_BODY')
    if extra:
        try:
            extra = json.loads(extra)
        except json.JSONDecodeError as exc:
            raise ValueError(f'RGT_LLM_EXTRA_BODY must be a JSON object: {exc}') from exc
        if not isinstance(extra, dict):
            raise ValueError('RGT_LLM_EXTRA_BODY must be a JSON object')
    param = (get('MAX_TOKENS_PARAM') or 'max_tokens').lower()
    if param not in ('max_tokens', 'max_completion_tokens', 'none'):
        raise ValueError('RGT_LLM_MAX_TOKENS_PARAM must be max_tokens, max_completion_tokens or none')
    response_format = (get('RESPONSE_FORMAT') or 'none').lower()
    if response_format not in ('json_object', 'none'):
        raise ValueError('RGT_LLM_RESPONSE_FORMAT must be json_object or none')
    return LLMSettings(
        role=role,
        provider=provider,
        model=model,
        base_url=get('BASE_URL'),
        api_key=get('API_KEY'),
        temperature=_number(get('TEMPERATURE'), float, 'TEMPERATURE'),
        max_tokens=_number(get('MAX_TOKENS'), int, 'MAX_TOKENS'),
        max_tokens_param=param,
        reasoning_effort=get('REASONING_EFFORT'),
        response_format=response_format,
        extra_body=extra or None,
        timeout=_number(get('TIMEOUT'), float, 'TIMEOUT'),
        max_retries=_number(get('MAX_RETRIES'), int, 'MAX_RETRIES'),
        concurrency=max(1, _number(get('CONCURRENCY'), int, 'CONCURRENCY')),
        price_input_per_m=_number(get('PRICE_INPUT_PER_M'), float, 'PRICE_INPUT_PER_M'),
        price_output_per_m=_number(get('PRICE_OUTPUT_PER_M'), float, 'PRICE_OUTPUT_PER_M'),
    )
