"""mmlab/core must not depend on the v1 code: no import of experiments, slab or job_server, anywhere under it.

Checked on the source (ast), so a lazy import inside a function is caught too.
"""
import ast
from pathlib import Path

CORE = Path(__file__).resolve().parent.parent / "mmlab" / "core"
FORBIDDEN = ("experiments", "slab", "job_server")


def _imports(path: Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module


def test_core_does_not_import_v1_code():
    bad = [(p.relative_to(CORE).as_posix(), m) for p in CORE.rglob("*.py") for m in _imports(p)
           if m.split(".")[0] in FORBIDDEN]
    assert not bad, f"mmlab/core imports v1 code: {bad}"


def test_the_check_sees_a_forbidden_import(tmp_path):
    p = tmp_path / "x.py"
    p.write_text("def f():\n    from slab import AttrDict\n")
    assert [m for m in _imports(p) if m.split('.')[0] in FORBIDDEN] == ["slab"]


def test_only_compile_and_mock_import_qick():
    """rebuild.md decision 6: the rest of the core is pure, so it runs and tests without qick."""
    users = sorted({p.relative_to(CORE).as_posix() for p in CORE.rglob("*.py") for m in _imports(p)
                    if m.split(".")[0] == "qick"})
    assert set(users) <= {"compile.py", "mock.py"}, users
