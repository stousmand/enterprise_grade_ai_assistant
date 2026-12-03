"""Run generated Python plans safely (spec §6 step 3).

A plan is short Python that the research agent's model writes, using only
`search()`, `filter_by()`, `batch()` and `analyze()` (the caller passes these
in) plus basic control flow. It's checked before it runs, and limited while it
runs:

1. **Check (`check_plan`):** the AST must use only allow-listed nodes, calls
   and attribute names. No imports, no function or class definitions, no names
   starting with `_` (so no dunders), no `exec`, `eval`, `open`, `getattr`… The
   error names the forbidden construct and its line.
2. **Rewrite:** every loop body and comprehension calls a step counter, and
   arithmetic goes through `_arith`, which refuses huge results.
3. **Run (`run_plan`):** with no builtins except a safe list, a step bound and a
   deadline. The result is the value of the last expression, or of `result`.
"""

import ast
import operator
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

MAX_STEPS = 10_000
TIMEOUT_SECONDS = 5.0
MAX_PLAN_CHARS = 5_000
MAX_SEQUENCE = 10_000  # longest string, list or range a plan may build
MAX_INT_BITS = 4_096  # biggest number a plan may compute

PLAN_FUNCTIONS = frozenset({"search", "filter_by", "batch", "analyze"})

_SAFE_BUILTINS: dict[str, Any] = {
    "len": len,
    "min": min,
    "max": max,
    "sorted": sorted,
    "sum": sum,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "enumerate": enumerate,
    "zip": zip,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "abs": abs,
    "round": round,
    "any": any,
    "all": all,
    "reversed": reversed,
}

# Methods of str, list and dict that only read or append data. No `format`: a
# format string can walk attributes ("{0.__class__}").
SAFE_ATTRIBUTES = frozenset(
    {
        "append",
        "extend",
        "items",
        "keys",
        "values",
        "get",
        "lower",
        "upper",
        "strip",
        "split",
        "join",
        "startswith",
        "endswith",
        "count",
        "index",
    }
)

_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.For,
    ast.While,
    ast.If,
    ast.IfExp,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Compare,
    ast.BoolOp,
    ast.UnaryOp,
    ast.BinOp,
    ast.Call,
    ast.keyword,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Name,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Load,
    ast.Store,
    # operators
    ast.And,
    ast.Or,
    ast.Not,
    ast.USub,
    ast.UAdd,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
)

_NODE_NAMES = {
    ast.Import: "import",
    ast.ImportFrom: "import",
    ast.FunctionDef: "function definition",
    ast.AsyncFunctionDef: "function definition",
    ast.Lambda: "lambda",
    ast.ClassDef: "class definition",
    ast.Global: "global",
    ast.Nonlocal: "nonlocal",
    ast.With: "with",
    ast.Try: "try",
    ast.Raise: "raise",
    ast.Delete: "del",
    ast.Yield: "yield",
    ast.Await: "await",
    ast.Starred: "star unpacking",
    ast.Pow: "power operator (**)",
    ast.JoinedStr: "f-string",
    ast.NamedExpr: "walrus (:=)",
}

_ARITHMETIC = {
    "Add": operator.add,
    "Sub": operator.sub,
    "Mult": operator.mul,
    "Div": operator.truediv,
    "FloorDiv": operator.floordiv,
    "Mod": operator.mod,
}


class SandboxError(Exception):
    """Base for every plan failure; the message is safe to show and log."""


class SandboxViolation(SandboxError):
    """The plan uses a forbidden construct. Raised before anything runs."""


class SandboxLimitExceeded(SandboxError):
    """The plan ran too many steps or built something too large."""


class SandboxTimeout(SandboxError):
    """The plan ran past its deadline."""


class PlanFailed(SandboxError):
    """The plan raised while running (bad arguments, a missing key…)."""


@dataclass(frozen=True)
class PlanResult:
    value: Any
    steps: int


def _where(node: ast.AST) -> str:
    line = getattr(node, "lineno", None)
    return f" (line {line})" if line else ""


def check_plan(source: str, functions: frozenset[str] = PLAN_FUNCTIONS) -> ast.Module:
    """Parse and check the plan; raise `SandboxViolation` naming the first problem."""
    if len(source) > MAX_PLAN_CHARS:
        raise SandboxViolation(f"plan too long ({len(source)} characters)")
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise SandboxViolation(f"syntax error: {exc.msg} (line {exc.lineno})") from None
    except (RecursionError, MemoryError):
        raise SandboxViolation("plan too deeply nested") from None

    callable_names = functions | set(_SAFE_BUILTINS) | {"range"}
    # Every problem, ranked so the error names the real attack: a forbidden
    # construct, then a private name, then an unknown call, then the rest.
    found: list[tuple[int, int, int, str]] = []

    def flag(rank: int, construct: str, node: ast.AST) -> None:
        position = (getattr(node, "lineno", 0), getattr(node, "end_col_offset", 0) or 0)
        found.append((rank, *position, f"forbidden {construct}{_where(node)}"))

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            # Name the construct (import, lambda…), not its parts (alias, arguments…).
            named = type(node) in _NODE_NAMES
            flag(0 if named else 4, _NODE_NAMES.get(type(node), type(node).__name__), node)
        elif isinstance(node, ast.Name) and node.id.startswith("_"):
            flag(1, f"name {node.id!r}", node)
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                flag(1, f"attribute {node.attr!r}", node)
            elif node.attr not in SAFE_ATTRIBUTES:
                flag(3, f"attribute {node.attr!r}", node)
        elif isinstance(node, ast.keyword) and (node.arg is None or node.arg.startswith("_")):
            flag(1, "keyword unpacking (**)" if node.arg is None else f"keyword {node.arg!r}", node)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id not in callable_names:
                flag(2, f"call {func.id!r}", node)
            elif not isinstance(func, ast.Name | ast.Attribute):
                flag(3, "call of a computed function", node)
        elif isinstance(node, ast.Assign | ast.AugAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(not isinstance(t, ast.Name | ast.Tuple | ast.Subscript) for t in targets):
                flag(3, "assignment target", node)
    if found:
        raise SandboxViolation(min(found)[3])
    return tree


class _Instrument(ast.NodeTransformer):
    """Count a step on every loop pass and comprehension item; guard arithmetic."""

    @staticmethod
    def _tick() -> ast.Expr:
        return ast.Expr(ast.Call(ast.Name("_tick", ast.Load()), [], []))

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._tick())
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._tick())
        return node

    def visit_comprehension(self, node: ast.comprehension) -> ast.AST:
        self.generic_visit(node)
        node.ifs.insert(0, ast.Call(ast.Name("_tick", ast.Load()), [], []))
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        op = ast.Constant(type(node.op).__name__)
        return ast.Call(ast.Name("_arith", ast.Load()), [op, node.left, node.right], [])

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        target = node.target
        load = ast.Name(target.id, ast.Load()) if isinstance(target, ast.Name) else None
        if load is None:
            return node
        op = ast.Constant(type(node.op).__name__)
        value = ast.Call(ast.Name("_arith", ast.Load()), [op, load, node.value], [])
        return ast.Assign([target], value)


def _size(value: Any) -> int:
    return len(value) if isinstance(value, str | list | tuple | dict | set | range) else 0


def run_plan(
    source: str,
    functions: Mapping[str, Callable[..., Any]],
    max_steps: int = MAX_STEPS,
    timeout: float = TIMEOUT_SECONDS,
) -> PlanResult:
    """Check, then run the plan with `functions` available. Raises a `SandboxError`."""
    tree = check_plan(source, frozenset(functions))
    deadline = time.monotonic() + timeout
    steps = 0

    def tick() -> bool:
        nonlocal steps
        steps += 1
        if steps > max_steps:
            raise SandboxLimitExceeded(f"loop bound exceeded ({max_steps} steps)")
        if time.monotonic() > deadline:
            raise SandboxTimeout(f"timed out after {timeout:g}s")
        return True

    def arith(name: str, left: Any, right: Any) -> Any:
        if name == "Mult" and (
            (_size(left) and isinstance(right, int) and _size(left) * right > MAX_SEQUENCE)
            or (_size(right) and isinstance(left, int) and _size(right) * left > MAX_SEQUENCE)
        ):
            raise SandboxLimitExceeded(f"result longer than {MAX_SEQUENCE} items")
        result = _ARITHMETIC[name](left, right)
        if _size(result) > MAX_SEQUENCE:
            raise SandboxLimitExceeded(f"result longer than {MAX_SEQUENCE} items")
        if isinstance(result, int) and result.bit_length() > MAX_INT_BITS:
            raise SandboxLimitExceeded(f"number larger than {MAX_INT_BITS} bits")
        return result

    def safe_range(*args: int) -> range:
        values = range(*args)
        if len(values) > MAX_SEQUENCE:
            raise SandboxLimitExceeded(f"range longer than {MAX_SEQUENCE} items")
        return values

    body = list(tree.body)
    last_is_expression = bool(body) and isinstance(body[-1], ast.Expr)
    if last_is_expression:
        # Keep the last expression's value as the plan's result.
        last = body.pop()
        target = ast.Name("result", ast.Store())
        body.append(ast.Assign([target], last.value))  # type: ignore[attr-defined]
    module = ast.fix_missing_locations(_Instrument().visit(ast.Module(body=body, type_ignores=[])))
    code = compile(module, "<plan>", "exec")

    scope: dict[str, Any] = {
        "__builtins__": {},
        **_SAFE_BUILTINS,
        "range": safe_range,
        **functions,
        "_tick": tick,
        "_arith": arith,
    }
    try:
        exec(code, scope)  # noqa: S102 - checked and instrumented above
    except SandboxError:
        raise
    except RecursionError:
        raise SandboxLimitExceeded("too deeply nested") from None
    except Exception as exc:
        raise PlanFailed(f"plan failed: {type(exc).__name__}: {exc}") from None
    return PlanResult(value=scope.get("result"), steps=steps)
