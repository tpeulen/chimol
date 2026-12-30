"""The vendored PTO reader follows ptolib without a compiled dependency."""
from pathlib import Path
import pytest


def test_pto_reader_matches_upstream_when_present():
    repo = Path(__file__).resolve().parents[1]
    upstream = repo.parent / "ptolib/python/ptolib/pto.py"
    if not upstream.is_file():
        pytest.skip("sibling ptolib checkout is absent")
    vendored = repo / "chimol/render/pto.py"
    assert not vendored.is_symlink()
    lines = vendored.read_bytes().split(b"\n", 2)
    assert lines[0].startswith(b"# Vendored from https://github.com/tpeulen/ptolib")
    assert lines[2] == upstream.read_bytes(), "refresh with ptolib/scripts/vendor_py.sh"
