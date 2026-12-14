from pathlib import Path
import hashlib
import pytest
from tools.shell_upload import script_for_upload


def test_crlf_is_normalized_only_for_a_new_staged_copy(tmp_path):
    source = tmp_path / 'canonical.sh'
    raw = '#!/usr/bin/env bash\r\nset -euo pipefail\r\n# private‑query full D 注释 stays UTF8\nprintf "end";\n'.encode('utf-8')
    original_digest = hashlib.sha256(raw).hexdigest()
    source.write_bytes(raw)
    stage = tmp_path / 'owned stage'
    with script_for_upload(str(source), staging_root=stage) as upload:
        file = Path(upload)
        assert file != source
        assert file.is_file()
        expected = raw.replace(b'\r\n', b'\n').replace(b'\r', b'\n')
        assert file.read_bytes() == expected
        assert b'\r' not in expected
        assert u'private‑query full D 注释 stays UTF8'.encode('utf-8') in expected
        assert file.parent == stage
        assert file.suffix == '.sh'
    assert not file.exists(), 'only the new temporary file is cleaned up'
    assert source.exists(), 'source must never be deleted'
    assert source.read_bytes() == raw
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_digest, 'source input bytes are immutable'


def test_lone_carriage_return_becomes_unix_newline(tmp_path):
    source = tmp_path / 'old_mac.sh'
    raw = b'echo first\recho second\r'
    source.write_bytes(raw)
    with script_for_upload(source, staging_root=tmp_path / 'lf') as upload:
        assert Path(upload).read_bytes() == b'echo first\necho second\n'
    assert source.read_bytes() == raw


def test_lone_carriage_return_has_unique_upload_copies_and_error_cleanup(tmp_path):
    source = tmp_path / 'failing-launch.sh'
    raw = b'set -euo pipefail\r\necho test\r'
    source.write_bytes(raw)
    copies = []
    with pytest.raises(RuntimeError, match='upload failed'):
        with script_for_upload(source, staging_root=tmp_path / 'private_stage') as upload:
            copies.append(Path(upload))
            assert Path(upload).exists()
            raise RuntimeError('upload failed')
    normalized_path = copies[0]
    assert not normalized_path.exists(), 'failed upload also must not leave stale remote-source copies'
    assert source.read_bytes() == raw
    with script_for_upload(source, staging_root=tmp_path / 'private_stage') as second:
        assert Path(second) != normalized_path, 'a later call must not overwrite the failed attempt'
        assert Path(second).exists()
    assert not Path(second).exists()


def test_lf_shell_payload_is_used_verbatim(tmp_path):
    source = tmp_path / 'already-lf.sh'
    raw = b'#!/usr/bin/env bash\nset -euo pipefail\nROOT=/workspace\n'
    source.write_bytes(raw)
    staging = tmp_path / 'no-new-files'
    with script_for_upload(source, staging_root=staging) as upload:
        assert upload == str(source)
        assert source.read_bytes() == raw
    assert not staging.exists(), 'already valid LF requires no duplicate upload'


def test_non_shell_payload_path_and_its_exact_bytes_do_not_change(tmp_path):
    source = tmp_path / 'solution.py'
    raw = b'CUDA_SOURCE = "raw CUDA"\r\nSHA ?= empty\r\n'
    source.write_bytes(raw)
    before = source.read_bytes()
    no_stage = tmp_path / 'do-not-create-a-copy'
    with script_for_upload(source) as upload:
        assert upload == str(source)
        assert source.read_bytes() == before
    assert not (tmp_path.parent/'.observability').exists() or not list(tmp_path.glob('shell-*')), 'no unintended shell-stage in this isolated test path'


def test_default_project_staging_preserves_source_and_cleans_new_copy_only(tmp_path, monkeypatch):
    import tools.shell_upload as shell_upload
    monkeypatch.setattr(shell_upload, '_project_root', lambda: tmp_path)
    source = tmp_path / 'default-production-path.sh'
    raw = b'#!/usr/bin/env bash\r\nset -euo pipefail\r\necho valid-stage\r\n'
    source.write_bytes(raw)
    expected = raw.replace(b'\r\n', b'\n').replace(b'\r', b'\n')
    with shell_upload.script_for_upload(source) as staged:
        generated = Path(staged)
        assert generated.parent == tmp_path / '.observability' / 'shell-lf'
        assert generated.read_bytes() == expected
        assert generated.exists()
        assert source.read_bytes() == raw, 'source must remain CRLF-preserved outside the staged upload'
    assert not generated.exists(), 'only the new normalized temp gets removed after upload'
    assert source.exists()
    assert source.read_bytes() == raw
