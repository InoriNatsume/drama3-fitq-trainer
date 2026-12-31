"""Resolve package imports statically, without importing Torch or CUDA."""

import ast
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "drama_trainer"
PACKAGE = ROOT.name


def module_name(path: Path) -> str:
    parts = path.relative_to(ROOT.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


class Imports(ast.NodeVisitor):
    """Index public bindings and separate eager from deferred import edges."""

    def __init__(self, name: str, path: Path) -> None:
        self.package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        self.symbols: set[str] = set()
        self.imports: list[tuple[int, str, str | None, bool]] = []
        self.eager = True
        self.module_scope = True
        self.visit(ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path)))

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if self.module_scope:
                self.symbols.add(alias.asname or alias.name.split(".")[0])
            self.imports.append((node.lineno, alias.name, None, self.eager))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        source = resolve_name("." * node.level + (node.module or ""), self.package)
        for alias in node.names:
            if self.module_scope:
                self.symbols.add(alias.asname or alias.name)
            self.imports.append((node.lineno, source, alias.name, self.eager))

    def visit_Name(self, node: ast.Name) -> None:
        if self.module_scope and isinstance(node.ctx, ast.Store):
            self.symbols.add(node.id)

    def visit_ClassDef(
        self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        if self.module_scope:
            self.symbols.add(node.name)
        outer, eager = self.module_scope, self.eager
        self.module_scope = False
        self.eager = eager and isinstance(node, ast.ClassDef)
        self.generic_visit(node)
        self.module_scope, self.eager = outer, eager

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef

    def visit_If(self, node: ast.If) -> None:
        eager = self.eager
        if ast.unparse(node.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):
            self.eager = False
        for child in node.body:
            self.visit(child)
        self.eager = eager
        for child in node.orelse:
            self.visit(child)


def check() -> list[str]:
    errors = []
    modules = {}
    for path in sorted(ROOT.rglob("*.py")):
        name = module_name(path)
        try:
            modules[name] = Imports(name, path)
        except (SyntaxError, ImportError, UnicodeError) as exc:
            errors.append(f"{name}: {exc}")
    if not modules:
        return errors or ["no Python modules found"]
    graph: dict[str, set[str]] = {name: set() for name in modules}
    for name, info in modules.items():
        layer = name.removeprefix(PACKAGE + ".").partition(".")[0]
        for line, source, symbol, eager in info.imports:
            if source.split(".")[0] != PACKAGE:
                continue
            location = f"{name}:{line}"
            target = source
            if source not in modules:
                errors.append(f"{location} missing module {source}")
            elif symbol and symbol != "*":
                member = f"{source}.{symbol}"
                if member in modules:
                    target = member
                elif symbol not in modules[source].symbols:
                    errors.append(f"{location} missing symbol {member}")
            # Only the layer itself and its lower-level dependencies are legal.
            dependency = target.removeprefix(PACKAGE + ".").partition(".")[0]
            if layer in {"config", "core"} and dependency not in {layer, "config"}:
                errors.append(f"{location} forbidden import {target}")
            if eager:
                graph[name].add(target)
    try:
        tuple(TopologicalSorter(graph).static_order())
    except CycleError as exc:
        errors.append("circular import: " + " -> ".join(exc.args[1]))
    return errors


if __name__ == "__main__":
    problems = check()
    for problem in problems:
        print("FAIL", problem)
    if not problems:
        print("PASS import boundaries")
    raise SystemExit(int(bool(problems)))
