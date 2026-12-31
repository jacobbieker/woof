"""No module defines a method twice or holds statements after a ``return``.

THE BREAKAGE THIS PREVENTS (the 1.2.13 merge): two sides added to the same place, and the text merged without a
conflict.  Five lines of a constructor came to stand after another method's ``return``, so every native hex suite
stopped at its first output frame; and ``setup.py`` had two ``run`` methods, of which only the last one runs, so the
wheel lost its backend start-up hook.  Both files import, so only a run showed it.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def lost_statements(source: str) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source)):
        for field in ("body", "orelse", "finalbody"):
            body = getattr(node, field, None)
            if not isinstance(body, list):
                continue
            for before, after in zip(body, body[1:]):
                if isinstance(before, (ast.Return, ast.Raise, ast.Continue, ast.Break)) \
                        and not (isinstance(after, ast.Expr) and isinstance(after.value, (ast.Yield, ast.Constant))):
                    found.append(f"line {after.lineno}: never reached")
        if isinstance(node, ast.ClassDef):
            seen = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.decorator_list:
                    if item.name in seen:
                        found.append(f"line {item.lineno}: {node.name}.{item.name} is defined twice")
                    seen.add(item.name)
    return found


def test_the_check_sees_both_faults():
    assert lost_statements("def f():\n    return 1\n    x = 2\n") == ["line 3: never reached"]
    assert lost_statements("class A:\n    def run(self): pass\n    def run(self): pass\n") == [
        "line 3: A.run is defined twice"]


def test_no_shipped_module_has_a_statement_that_cannot_run():
    # woof/verify holds transcriptions of Fortran references, dead statements included.
    paths = [ROOT / "setup.py", *(path for path in (ROOT / "woof").rglob("*.py")
                                  if path.relative_to(ROOT).parts[:2] != ("woof", "verify"))]
    found = {str(path.relative_to(ROOT)): lost for path in paths
             if (lost := lost_statements(path.read_text(encoding="utf-8")))}
    assert not found, found
