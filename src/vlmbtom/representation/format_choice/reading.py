"""Run one measurement in a time-limited process with its declared observations."""
import ast
from contextlib import redirect_stdout
import json
import math
import subprocess
import sys

from ..quantity_code.execution import generated_namespace, rejection_reason, SECONDS_PER_SCENE, WORKER_STARTUP_SECONDS


def interface(_rows):
    """Format computations receive declared observations and no scene API."""
    return ""


def sequence_key(value):
    if isinstance(value, (list, tuple)):
        return tuple(sequence_key(item) for item in value)
    return value


class SequenceEquality(ast.NodeTransformer):
    """Compare the contents of a list and tuple in ordinary binary equality tests."""
    def visit_Compare(self, node):
        self.generic_visit(node)
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            def key(expr):
                return ast.Call(ast.Name("__sequence_key", ast.Load()), [expr], [])
            node.left = key(node.left)
            node.comparators = [key(node.comparators[0])]
        return node


def argument(value, kind):
    if kind == "position" and isinstance(value, list) and len(value) == 2 and all(type(x) in (int, float) for x in value):
        return tuple(value)
    if kind == "segment" and isinstance(value, list) and len(value) == 2 and all(
        isinstance(p, list) and len(p) == 2 and all(type(x) in (int, float) for x in p) for p in value
    ):
        return tuple(map(tuple, value))
    if isinstance(value, list):
        return [argument(item, kind) for item in value]
    return value


def evaluate(code, inputs):
    reason = rejection_reason(code, "compute")
    if reason:
        return None, reason
    try:
        proc = subprocess.run([sys.executable, "-m", __spec__.name], input=json.dumps([code, inputs]),
                              capture_output=True, text=True, timeout=SECONDS_PER_SCENE + WORKER_STARTUP_SECONDS)
    except subprocess.TimeoutExpired:
        return None, "computation timed out"
    if proc.returncode:
        return None, proc.stderr.strip() or f"worker exit {proc.returncode}"
    return json.loads(proc.stdout)


def worker(code, inputs):
    import signal
    def timeout(*_):
        raise TimeoutError("computation timed out")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(SECONDS_PER_SCENE)
    try:
        with redirect_stdout(sys.stderr):
            env = generated_namespace(sys.modules[__name__], {})
            env["__sequence_key"] = sequence_key
            tree = ast.fix_missing_locations(SequenceEquality().visit(ast.parse(code)))
            exec(compile(tree, "<generated>", "exec"), env)
            result = env["compute"]({name: argument(value, kind) for name, (kind, value) in inputs.items()})
        if result is None:
            return None, "returned None"
        items = result if isinstance(result, (list, tuple)) else [result]
        if not all(type(x) in (str, bool, int) or type(x) is float and math.isfinite(x) for x in items):
            return None, "expected a finite scalar or flat list of scalars"
        return result, None
    except (TimeoutError, ArithmeticError, ValueError, TypeError, LookupError, NameError, AttributeError,
            RuntimeError, AssertionError, ImportError) as error:
        return None, f"{type(error).__name__}: {error}"
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    print(json.dumps(worker(*json.load(sys.stdin)), allow_nan=False))
