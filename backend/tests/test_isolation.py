"""Architectural guarantee: the causal inference engine (and baselines) never
import the ground-truth simulator, so discovery cannot peek at the true graph."""
import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "causaltwin"
ISOLATED = ["engine", "baselines"]
FORBIDDEN = ("causaltwin.simulator", "causaltwin.evaluation")


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:  # relative import -> resolve against package path
                parts = path.relative_to(PKG.parent).with_suffix("").parts[: -node.level]
                mod = ".".join([*parts, mod]) if mod else ".".join(parts)
            names.append(mod)
    return names


def test_engine_and_baselines_never_import_ground_truth():
    offenders = []
    for sub in ISOLATED:
        for py in (PKG / sub).rglob("*.py"):
            for name in _imports(py):
                if name.startswith(FORBIDDEN) or name.split(".")[-1] == "simulator":
                    offenders.append(f"{py.relative_to(PKG)} -> {name}")
    assert not offenders, f"Isolation violated: {offenders}"
