"""Unit tests for centralized configuration dataclasses in ``configs/configs.py``.

Verifies stdlib-only imports so the slim serving Docker image stays isolated
from training dependencies.
"""

import ast
from pathlib import Path
import sys

CONFIGS_PATH = Path(__file__).resolve().parents[2] / "configs" / "configs.py"


def test_configs_module_imports_only_stdlib_modules() -> None:
    tree = ast.parse(CONFIGS_PATH.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])

    non_stdlib = imported_roots - sys.stdlib_module_names
    assert not non_stdlib, f"configs/configs.py must stay stdlib-only, found: {sorted(non_stdlib)}"
