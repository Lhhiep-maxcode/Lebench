"""Private text output for benchmark traces, which can contain case facts."""

import os
import gzip
import io
from contextlib import contextmanager


def private_text_output(path):
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_NOFOLLOW', 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        if os.name == 'posix':
            os.fchmod(descriptor, 0o600)
        return os.fdopen(descriptor, 'w', encoding='utf-8')
    except BaseException:
        os.close(descriptor)
        raise


@contextmanager
def private_gzip_text_output(path):
    """Write compressed trajectories with the same private file permissions."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_NOFOLLOW', 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, 'wb') as raw:
        if os.name == 'posix':
            os.fchmod(raw.fileno(), 0o600)
        with gzip.GzipFile(fileobj=raw, mode='wb') as compressed:
            with io.TextIOWrapper(compressed, encoding='utf-8') as text:
                yield text
