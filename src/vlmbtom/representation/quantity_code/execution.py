"""Validate and execute generated quantity functions on scenes."""

import ast
import builtins
from contextlib import redirect_stdout
import importlib
import json
import math
import signal
import subprocess
import sys
import traceback

SECONDS_PER_SCENE = 5
WORKER_STARTUP_SECONDS = 10

FORBIDDEN_NAMES = set(
    "exit quit open eval exec compile __import__ input globals locals getattr setattr delattr vars".split()
)


def rejection_reason(code, name):
    """Check code for the requested function name and forbidden syntax. Return the reason or None."""
    try:
        tree = ast.parse(code)
        compile(tree, "<generated>", "exec")
    except SyntaxError as error:
        return str(error)
    if not any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body):
        return f"missing top-level function {name}"
    allowed = {"math", "itertools", "collections"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.level or node.module not in allowed):
            return f"import from {node.module} is not allowed"
        if isinstance(node, ast.Import) and any(a.name not in allowed for a in node.names):
            return "import outside allowed modules"
        for field in (
            "id",
            "attr",
            "arg",
            "name",
            "asname",
            "names",
            "rest",
            "kwd_attrs",
        ):
            value = getattr(node, field, None)
            for identifier in value if isinstance(value, list) else [value]:
                if isinstance(identifier, str) and (identifier in FORBIDDEN_NAMES or identifier.startswith("__")):
                    if identifier in {"exit", "quit"}:
                        return "name exit or quit is not allowed"
                    return f"name {identifier} is not allowed"


def generated_namespace(module, row):
    """Return builtins and the top-level symbols advertised by module's interface for row."""
    builtins_allowed = {key: value for key, value in vars(builtins).items() if key not in FORBIDDEN_NAMES}
    builtins_allowed["__import__"] = __import__
    namespace = {"__builtins__": builtins_allowed}
    stub = module.interface([row]).removeprefix("```python").removesuffix("```")
    for definition in ast.parse(stub.strip()).body:
        if isinstance(definition, (ast.FunctionDef, ast.ClassDef)):
            namespace[definition.name] = getattr(module, definition.name)
    return namespace


def worker(code, name, rows, module):
    """Evaluate name from code on module worlds built from rows. Return values and the first error."""
    values = []

    def timeout(*_):
        """Raise a time-limit error when the worker receives its alarm signal."""
        raise TimeoutError(f"It did not finish within {SECONDS_PER_SCENE} seconds.")

    signal.signal(signal.SIGALRM, timeout)
    for index, row in enumerate(rows):
        signal.alarm(SECONDS_PER_SCENE)
        try:
            current_world = module.world(row)
            if index == 0:
                env = generated_namespace(module, row)
                with redirect_stdout(sys.stderr):
                    exec(compile(code, "<generated>", "exec"), env)
            with redirect_stdout(sys.stderr):
                value = env[name](current_world)
            ok = type(value) in (int, float) or (type(value) is bool or value is None)
            if not ok or (type(value) is float and math.isnan(value)):
                return (
                    values,
                    f"It returned {repr(value)[:80]} of type {type(value).__name__}; it must return a number, True or False, or None.",
                )
            values.append(value)
        except TimeoutError as failure:
            return values, str(failure)
        except (ArithmeticError, ValueError, TypeError, LookupError, NameError, AttributeError, RuntimeError, AssertionError, ImportError) as failure:  # Preserve first failing trial, exception and generated source.
            error = traceback.format_exception_only(type(failure), failure)[-1].strip()
            lines = [
                f.lineno
                for f in traceback.extract_tb(failure.__traceback__)
                if f.filename == "<generated>"
            ]
            if lines:
                error += (
                    f"\nLine {lines[-1]} of your code: {code.splitlines()[lines[-1]-1]}"
                )
            return values, error
        finally:
            signal.alarm(0)
    return values, None


def execute(code, name, rows, module_name, *, independent):
    """Evaluate code defining name on rows via module_name. Return aligned value and error lists.

    Independent execution resets globals between trials. Validation stops at the first error.
    """
    reason = rejection_reason(code, name)
    if reason:
        return [None] * len(rows), [f"The code is not allowed: {reason}."] * len(rows)
    try:
        reply = subprocess.run(
            [sys.executable, "-m", "vlmbtom.representation.quantity_code.execution"],
            input=json.dumps([code, name, rows, module_name, independent]),
            text=True, capture_output=True, timeout=SECONDS_PER_SCENE * len(rows) + WORKER_STARTUP_SECONDS,
        )
    except subprocess.TimeoutExpired as error:
        return [None] * len(rows), [str(error)] * len(rows)
    if reply.returncode and independent and len(rows) > 1:
        # Isolate an unexpected worker crash while retaining results for unaffected trials.
        answers = [execute(code, name, [row], module_name, independent=True) for row in rows]
        return [values[0] for values, _ in answers], [errors[0] for _, errors in answers]
    if reply.returncode:
        return [None] * len(rows), [reply.stderr.strip() or f"worker exit {reply.returncode}"] * len(rows)
    if not reply.stdout.strip():
        return [None] * len(rows), [reply.stderr.strip() or "worker exited without results"] * len(rows)
    values, errors = json.loads(reply.stdout.splitlines()[-1])
    return values, errors


if __name__ == "__main__":
    code, name, rows, module_name, independent = json.load(sys.stdin)
    module = importlib.import_module(module_name)
    if independent:
        answers = [worker(code, name, [row], module) if row is not None else ([], "unreadable scene")
                   for row in rows]
        values = [result[0] if result else None for result, _ in answers]
        errors = [error for _, error in answers]
    else:
        values, error = worker(code, name, rows, module)
        errors = [None] * len(values)
        if error:
            errors += [error] + ["skipped after validation failure"] * (len(rows) - len(values) - 1)
            values += [None] * (len(rows) - len(values))
    print(json.dumps((values, errors)))
