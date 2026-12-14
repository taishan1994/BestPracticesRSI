"""Normalize temporary shell-script uploads without mutating the source.

This is transport hygiene only. It does not change candidate Python code,
references, evaluation roots, benchmark semantics, clocks or source identity
checks. The immutable source is never overwritten; No caller-managed temporary files.
"""
from __future__ import annotations
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@contextmanager
def script_for_upload(local_script: str, *, staging_root: str | Path | None = None):
    """Yield LF-normalized shell script or the unchanged non-shell input.

    Any generated copy is a uniquely named, new file beneath the project
    .observability/shell-lf directory (or an explicitly supplied test root).
    Only that new file is removed on exit or error; the input is preserved.
    Works in bytes, so UTF-8 contents are not silently re-encoded.
    """
    source = Path(local_script)
    if source.suffix.lower() != '.sh':
        yield str(source)
        return
    original = source.read_bytes()
    normalized = original.replace(b'\r\n', b'\n').replace(b'\r', b'\n')
    if normalized == original:
        yield str(source)
        return

    root = Path(staging_root) if staging_root is not None else _project_root() / '.observability' / 'shell-lf'
    root.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=source.stem + '-', suffix='.sh', dir=root)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(normalized)
        yield temporary
    finally:
        Path(temporary).unlink(missing_ok=True)
