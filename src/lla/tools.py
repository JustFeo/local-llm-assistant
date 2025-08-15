from __future__ import annotations

import ast
import operator as op
from pathlib import Path
from typing import Callable, Dict, List, Tuple


def file_search(path: Path, query: str, max_results: int = 20) -> List[Tuple[Path, int, str]]:
    """Very small fuzzy-ish search over text files. Returns (file, line_no, line)."""
    results: List[Tuple[Path, int, str]] = []
    if path.is_dir():
        files = [p for p in path.rglob("*") if p.is_file() and p.suffix in {".py", ".md", ".txt"}]
    else:
        files = [path]
    q = query.lower()
    for f in files:
        try:
            for i, line in enumerate(
                f.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
            ):
                if q in line.lower():
                    results.append((f, i, line.strip()))
                    if len(results) >= max_results:
                        return results
        except Exception:
            continue
    return results


# explicitly type allowed ops as callables on floats
_ALLOWED_OPS: Dict[type, Callable[[float, float], float] | Callable[[float], float]] = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,  # unary minus
    ast.Mod: op.mod,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Num):  # py<3.8 compatibility
        return float(node.n)  # type: ignore[attr-defined]
    if isinstance(node, ast.BinOp):
        left = _eval(node.left)
        right = _eval(node.right)
        fn = _ALLOWED_OPS.get(type(node.op))
        if not callable(fn):
            raise ValueError("unsupported operator")
        return float(fn(left, right))  # type: ignore[misc]
    if isinstance(node, ast.UnaryOp):
        operand = _eval(node.operand)
        fn = _ALLOWED_OPS.get(type(node.op))
        if not callable(fn):
            raise ValueError("unsupported operator")
        return float(fn(operand))  # type: ignore[misc]
    raise ValueError("unsupported expression")


def calc(expr: str) -> float:
    node = ast.parse(expr, mode="eval").body
    return float(_eval(node))
