"""Alpha-renaming of reference implementations.

Renames every user-defined identifier in a reference solution except the fixed
entry point (``solve``) and builtins, using a pinned PRNG so each task instance
has distinct surface identifiers while preserving exact semantics. This prevents
a model from memorizing helper/variable names instead of learning the algorithm.
"""

from __future__ import annotations

import ast
import builtins
import keyword
import random
import string
from typing import Set


def _fresh_names(rng: random.Random, count: int, used: Set[str]) -> List[str]:
    pool: List[str] = []
    n = 0
    while len(pool) < count + len(used):
        n += 1
        name = _int_to_base26(n)
        if name in used or name in dir(builtins):
            continue
        if name in keyword.kwlist or name in {"True", "False", "None"}:
            continue
        pool.append(name)
    rng.shuffle(pool)
    names: List[str] = []
    for name in pool:
        if name in used:
            continue
        used.add(name)
        names.append(name)
        if len(names) == count:
            break
    return names


def _int_to_base26(n: int) -> str:
    chars = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(string.ascii_lowercase[rem])
    return "".join(reversed(chars))


class AlphaRenamer(ast.NodeTransformer):
    """Rename all non-kept identifiers consistently throughout an AST."""

    def __init__(self, mapping: dict):
        self.mapping = mapping

    def _rename(self, name: str) -> str:
        return self.mapping.get(name, name)

    def _rename(self, name: str) -> str:
        return self.mapping.get(name, name)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._rename(node.id)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._rename(node.arg)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._rename(node.name)
        self.generic_visit(node)
        return node

    visit_AsyncFunctionDef = visit_FunctionDef


def _strip_annotations(source: str) -> str:
    """Remove all type annotations from source so it execs standalone."""

    class Stripper(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            node.returns = None
            for arg in node.args.args:
                arg.annotation = None
            for arg in node.args.posonlyargs:
                arg.annotation = None
            for arg in node.args.kwonlyargs:
                arg.annotation = None
            if node.args.kwarg:
                node.args.kwarg.annotation = None
            if node.args.vararg:
                node.args.vararg.annotation = None
            self.generic_visit(node)
            return node

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
            # Convert `x: T = value` to a plain assignment `x = value`.
            return ast.Assign(targets=[node.target], value=node.value)

    tree = ast.parse(source)
    new_tree = Stripper().visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)


def alpha_rename_source(
    source: str,
    rng: random.Random,
    keep: Set[str] | None = None,
    force_map: Dict[str, str] | None = None,
) -> str:
    """Return ``source`` with non-kept identifiers alpha-renamed.

    ``force_map`` takes precedence: those identifiers are renamed to the given
    replacement (used to map the original def name to the fixed entry point so
    recursive calls and the def stay consistent).
    """
    if keep is None:
        keep = {"solve"}
    if force_map is None:
        force_map = {}
    tree = ast.parse(source)

    # Collect every identifier used (excluding builtins and kept names).
    names: Set[str] = set()

    class Collector(ast.NodeVisitor):
        def visit_Name(self, node):
            names.add(node.id)
            self.generic_visit(node)

        def visit_arg(self, node):
            names.add(node.arg)
            self.generic_visit(node)

    Collector().visit(tree)

    # Force-mapped names override everything; they are not drawn from fresh pool.
    for name in force_map:
        names.discard(name)
        keep.add(name)

    rename_candidates = sorted(n for n in names if n not in keep and n not in dir(builtins))
    used = set(keep) | set(dir(builtins)) | set(force_map.values())
    fresh = _fresh_names(rng, len(rename_candidates), used)
    mapping = dict(zip(rename_candidates, fresh))
    mapping.update(force_map)

    renamer = AlphaRenamer(mapping)
    new_tree = renamer.visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)
