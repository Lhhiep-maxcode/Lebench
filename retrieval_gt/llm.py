"""Provider-agnostic chat client.

Providers:
  openai   official ``openai`` SDK; works with OpenAI and any OpenAI-compatible
           server (vLLM, SGLang, TGI, llama.cpp, Ollama, a LiteLLM proxy, ...)
  litellm  ``litellm.completion``; model strings such as ``openai/<name>``,
           ``hosted_vllm/<name>``, ``azure/<deployment>``, ``anthropic/<name>``
  mock     deterministic offline replies for tests and dry runs (no network)
"""

import json
import logging
import re
import threading
import time
from dataclasses import dataclass

log = logging.getLogger(__name__)

UNSUPPORTED_MARKERS = ('unsupported', 'not supported', 'does not support', 'unrecognized',
                       'unknown parameter', 'extra inputs are not permitted', 'only the default',
                       'not allowed', 'invalid parameter')
FATAL_STATUS = {401, 403, 404}
FATAL_NAMES = ('AuthenticationError', 'PermissionDeniedError', 'NotFoundError')
MOCK_RESPONDERS = {}


class LLMError(RuntimeError):
    """A request failed; ``usage`` keeps the tokens spent before the failure."""

    def __init__(self, message, usage=None, fatal=False):
        super().__init__(message)
        self.usage = usage or Usage()
        self.fatal = fatal


@dataclass
class LLMResult:
    text: str
    model: str = None
    finish_reason: str = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency: float = 0.0


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, result):
        self.calls += 1
        self.prompt_tokens += result.prompt_tokens or 0
        self.completion_tokens += result.completion_tokens or 0

    def merge(self, other):
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens

    def as_dict(self):
        return {'calls': self.calls, 'prompt_tokens': self.prompt_tokens,
                'completion_tokens': self.completion_tokens}


def register_mock(task, responder):
    """Register ``responder(messages) -> dict`` used by the mock provider for ``task``."""
    MOCK_RESPONDERS[task] = responder


def strip_reasoning(text):
    """Drop <think>...</think> blocks that some servers leave in the content."""
    if not text:
        return text
    text = re.sub(r'(?s)<think>.*?</think>', '', text)
    return re.sub(r'(?s)^.*</think>', '', text).strip()


def extract_json(text):
    """Return the first JSON object in a reply; code fences and surrounding prose are tolerated."""
    if not text:
        return None
    body = strip_reasoning(text)
    body = re.sub(r'^```[a-zA-Z]*\s*|\s*```$', '', body.strip())
    try:
        value = json.loads(body)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start = body.find('{')
    while start >= 0:
        depth, in_string, escaped = 0, False, False
        for index in range(start, len(body)):
            char = body[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == '\\':
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(body[start:index + 1])
                        if isinstance(value, dict):
                            return value
                    except json.JSONDecodeError:
                        pass
                    break
        start = body.find('{', start + 1)
    return None


def redact(text, secret):
    text = str(text)
    if secret and len(secret) > 4:
        text = text.replace(secret, '<redacted>')
    return re.sub(r'sk-[A-Za-z0-9_\-]{8,}', 'sk-<redacted>', text)


def is_fatal(exc):
    status = getattr(exc, 'status_code', None)
    return status in FATAL_STATUS or type(exc).__name__ in FATAL_NAMES


def _result(response, latency=0.0):
    choice = response.choices[0]
    usage = getattr(response, 'usage', None)
    return LLMResult(
        text=choice.message.content,
        model=getattr(response, 'model', None),
        finish_reason=getattr(choice, 'finish_reason', None),
        prompt_tokens=getattr(usage, 'prompt_tokens', 0) or 0 if usage else 0,
        completion_tokens=getattr(usage, 'completion_tokens', 0) or 0 if usage else 0,
        latency=latency,
    )


class OpenAIBackend:
    """OpenAI SDK against any OpenAI-compatible ``/chat/completions`` endpoint.

    When the server rejects an optional parameter (``temperature``,
    ``reasoning_effort``, ``response_format``) or wants ``max_completion_tokens``
    instead of ``max_tokens``, the request is adapted once and the choice is kept.
    """

    def __init__(self, settings, http_client=None):
        try:
            import openai
        except ImportError as exc:
            raise LLMError('provider "openai" needs the openai package: pip install openai', fatal=True) from exc
        self.openai = openai
        self.settings = settings
        self.client = openai.OpenAI(api_key=settings.api_key or 'EMPTY', base_url=settings.base_url,
                                    timeout=settings.timeout, max_retries=settings.max_retries,
                                    http_client=http_client)
        self.lock = threading.Lock()
        self.dropped = set()
        self.token_param = settings.max_tokens_param

    def _kwargs(self, messages):
        s = self.settings
        kwargs = {'model': s.model, 'messages': messages}
        with self.lock:
            dropped, token_param = set(self.dropped), self.token_param
        if s.temperature is not None and 'temperature' not in dropped:
            kwargs['temperature'] = s.temperature
        if s.max_tokens and token_param != 'none':
            kwargs[token_param] = s.max_tokens
        if s.reasoning_effort and 'reasoning_effort' not in dropped:
            kwargs['reasoning_effort'] = s.reasoning_effort
        if s.response_format == 'json_object' and 'response_format' not in dropped:
            kwargs['response_format'] = {'type': 'json_object'}
        if s.extra_body:
            kwargs['extra_body'] = dict(s.extra_body)
        return kwargs

    def _adapt(self, message, sent):
        """Adapt to a rejected optional parameter of the request ``sent``.

        The decision uses the parameters that request carried, so concurrent
        requests rejected for the same reason do not flip the choice back.
        Returns True when the request should be retried with new parameters.
        """
        text = message.lower()
        if not any(marker in text for marker in UNSUPPORTED_MARKERS):
            return False
        with self.lock:
            if 'max_tokens' in sent and re.search(r'\bmax_tokens\b', text):
                if self.token_param == 'max_tokens':
                    self.token_param = 'max_completion_tokens'
                    log.warning('server rejected max_tokens; using max_completion_tokens')
            elif ('max_completion_tokens' in sent and 'max_completion_tokens' in text
                  and not re.search(r'\bmax_tokens\b', text)):
                if self.token_param == 'max_completion_tokens':
                    self.token_param = 'max_tokens'
                    log.warning('server rejected max_completion_tokens; using max_tokens')
            else:
                for param in ('temperature', 'reasoning_effort', 'response_format'):
                    if param in sent and param in text and param not in self.dropped:
                        self.dropped.add(param)
                        log.warning('server rejected %s; it will no longer be sent', param)
                        break
        return self._kwargs(sent['messages']) != sent

    def complete(self, messages, task=None):
        for _ in range(5):
            start = time.time()
            kwargs = self._kwargs(messages)
            try:
                response = self.client.chat.completions.create(**kwargs)
            except self.openai.BadRequestError as exc:
                if self._adapt(str(exc), kwargs):
                    continue
                raise
            return _result(response, time.time() - start)
        raise LLMError('request still rejected after adapting its parameters')


class LiteLLMBackend:
    """``litellm.completion``; unsupported optional parameters are dropped by LiteLLM."""

    def __init__(self, settings):
        try:
            import litellm
        except ImportError as exc:
            raise LLMError('provider "litellm" needs the litellm package: pip install litellm', fatal=True) from exc
        self.litellm = litellm
        self.settings = settings

    def complete(self, messages, task=None):
        s = self.settings
        kwargs = {'model': s.model, 'messages': messages, 'timeout': s.timeout,
                  'num_retries': s.max_retries, 'drop_params': True}
        if s.base_url:
            kwargs['api_base'] = s.base_url
        if s.api_key:
            kwargs['api_key'] = s.api_key
        if s.temperature is not None:
            kwargs['temperature'] = s.temperature
        if s.max_tokens and s.max_tokens_param != 'none':
            kwargs[s.max_tokens_param] = s.max_tokens
        if s.reasoning_effort:
            kwargs['reasoning_effort'] = s.reasoning_effort
        if s.response_format == 'json_object':
            kwargs['response_format'] = {'type': 'json_object'}
        if s.extra_body:
            kwargs['extra_body'] = dict(s.extra_body)
        start = time.time()
        response = self.litellm.completion(**kwargs)
        return _result(response, time.time() - start)


class MockBackend:
    """Offline replies from responders registered per task. No network, no cost."""

    def __init__(self, settings=None):
        self.settings = settings

    def complete(self, messages, task=None):
        responder = MOCK_RESPONDERS.get(task)
        reply = responder(messages) if responder else {}
        text = json.dumps(reply, ensure_ascii=False)
        prompt_chars = sum(len(m.get('content') or '') for m in messages)
        return LLMResult(text=text, model='mock', finish_reason='stop',
                         prompt_tokens=prompt_chars // 3, completion_tokens=len(text) // 3)


def make_backend(settings, http_client=None):
    if settings.provider == 'openai':
        return OpenAIBackend(settings, http_client=http_client)
    if settings.provider == 'litellm':
        return LiteLLMBackend(settings)
    if settings.provider == 'mock':
        return MockBackend(settings)
    raise ValueError(f'unknown provider {settings.provider!r}')


class LLMClient:
    def __init__(self, settings, backend=None):
        self.settings = settings
        self.backend = backend or make_backend(settings)

    def complete(self, messages, task=None):
        try:
            return self.backend.complete(messages, task=task)
        except LLMError:
            raise
        except Exception as exc:  # SDK errors after the SDK's own retries
            raise LLMError(redact(f'{type(exc).__name__}: {exc}', self.settings.api_key),
                           fatal=is_fatal(exc)) from exc

    def complete_json(self, messages, task=None, validate=None, attempts=2):
        """Return ``(object, usage)``. A reply that is not valid JSON, or that
        ``validate(obj)`` rejects with a message, is asked for once more."""
        usage = Usage()
        conversation = list(messages)
        problem = None
        for _ in range(max(1, attempts)):
            try:
                result = self.complete(conversation, task=task)
            except LLMError as exc:
                exc.usage.merge(usage)
                raise
            usage.add(result)
            value = extract_json(result.text)
            if value is None:
                problem = 'phản hồi không phải một đối tượng JSON'
                if result.finish_reason == 'length':
                    problem += ' (bị cắt do hết max tokens)'
            else:
                problem = validate(value) if validate else None
                if not problem:
                    return value, usage
            conversation = list(messages) + [
                {'role': 'assistant', 'content': result.text or ''},
                {'role': 'user', 'content': f'Phản hồi chưa hợp lệ: {problem}. '
                                            'Chỉ trả về đúng một đối tượng JSON theo định dạng đã yêu cầu.'},
            ]
        raise LLMError(f'invalid reply: {problem}', usage=usage)
