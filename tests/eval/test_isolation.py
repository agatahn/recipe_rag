"""System code must never touch the evaluation side (constitution I, FR-001, FR-007, SC-007)."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "recipes_rag"
SYSTEM_PACKAGES = ("dictionary", "core", "index", "data")
SYSTEM_FILES = ("variants", "mcp_server.py")
EVAL_SQL = re.compile(r"\beval\.[a-z_]+")
FORBIDDEN_FOR_STATES = ("states.py", "supply.py")


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                ids.add(id(body[0].value))
    return ids


def _strings(tree: ast.AST) -> Iterable[str]:
    docs = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            yield node.value


def _imports(tree: ast.AST) -> Iterable[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names)


def scan(paths: Iterable[Path], *, allow_ner: Iterable[Path] = ()) -> list[str]:
    """System-side rules: no eval imports, no eval-schema SQL, no "NER" literal outside `allow_ner`."""
    allowed = tuple(allow_ner)
    problems: list[str] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for name in _imports(tree):
            if name == "recipes_rag.eval" or name.startswith("recipes_rag.eval."):
                problems.append(f"{path.name}: imports {name}")
        for text in _strings(tree):
            if EVAL_SQL.search(text):
                problems.append(f"{path.name}: eval-schema reference in {text[:40]!r}")
            if text == "NER" and not any(path.is_relative_to(base) for base in allowed):
                problems.append(f"{path.name}: reads the NER column")
    return problems


def scan_judge_side(paths: Iterable[Path]) -> list[str]:
    """FR-007: states, supply and judges must not use the auxiliary ground truth."""
    problems: list[str] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for name in _imports(tree):
            if name.endswith("eval.ground_truth"):
                problems.append(f"{path.name}: imports {name}")
        for text in _strings(tree):
            if "eval.ground_truth" in text:
                problems.append(f"{path.name}: SQL names eval.ground_truth")
    return problems


def _system_files() -> list[Path]:
    files: list[Path] = []
    for package in SYSTEM_PACKAGES:
        files.extend(sorted((SRC / package).rglob("*.py")))
    for name in SYSTEM_FILES:
        target = SRC / name
        if target.is_dir():
            files.extend(sorted(target.rglob("*.py")))
        elif target.exists():
            files.append(target)
    return files


def _judge_side_files() -> list[Path]:
    files = [SRC / "eval" / name for name in FORBIDDEN_FOR_STATES if (SRC / "eval" / name).exists()]
    judges = SRC / "eval" / "judges"
    if judges.exists():
        files.extend(sorted(judges.rglob("*.py")))
    return files


def test_system_code_is_isolated_from_evaluation() -> None:
    files = _system_files()
    assert files, "no system modules found"
    assert scan(files, allow_ner=[SRC / "data"]) == []


def test_variants_package_is_scanned() -> None:
    """Block 5: the variants package is system code (constitution I, FR-002); all of it is scanned."""
    variants = SRC / "variants"
    assert variants.is_dir(), "src/recipes_rag/variants/ is missing"
    scanned = set(_system_files())
    modules = sorted(variants.rglob("*.py"))
    assert modules
    assert all(module in scanned for module in modules)


def test_scan_flags_result_trace_sql(tmp_path: Path) -> None:
    """System code must not read what the eval runner stored about it (FR-002)."""
    (tmp_path / "reads_traces.py").write_text(
        'SQL = "SELECT trace FROM eval.result_traces WHERE run_id = %s"\n', encoding="utf-8"
    )
    assert any("reads_traces.py" in p for p in scan([tmp_path / "reads_traces.py"]))


def test_judge_side_modules_do_not_use_ground_truth() -> None:
    assert scan_judge_side(_judge_side_files()) == []


def test_scan_flags_planted_violations(tmp_path: Path) -> None:
    (tmp_path / "imports_eval.py").write_text("from recipes_rag.eval import cli\n", encoding="utf-8")
    (tmp_path / "eval_sql.py").write_text('QUERY = "SELECT * FROM eval.queries"\n', encoding="utf-8")
    (tmp_path / "reads_ner.py").write_text('COLUMNS = ["id", "NER"]\n', encoding="utf-8")
    (tmp_path / "docstring_only.py").write_text('"""Mentions NER and eval.queries."""\n', encoding="utf-8")
    problems = scan(sorted(tmp_path.glob("*.py")))
    assert any("imports_eval.py" in p and "imports recipes_rag.eval" in p for p in problems)
    assert any("eval_sql.py" in p for p in problems)
    assert any("reads_ner.py" in p for p in problems)
    assert not any("docstring_only.py" in p for p in problems)


def test_scan_allows_ner_under_data_package(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "prepare.py").write_text('COLUMNS = ["NER"]\n', encoding="utf-8")
    assert scan([data / "prepare.py"], allow_ner=[data]) == []


def test_judge_scan_flags_ground_truth_use(tmp_path: Path) -> None:
    (tmp_path / "states.py").write_text(
        "from recipes_rag.eval.ground_truth import gt_state\n", encoding="utf-8"
    )
    (tmp_path / "supply.py").write_text('SQL = "SELECT 1 FROM eval.ground_truth"\n', encoding="utf-8")
    problems = scan_judge_side(sorted(tmp_path.glob("*.py")))
    assert any("states.py" in p for p in problems)
    assert any("supply.py" in p for p in problems)
