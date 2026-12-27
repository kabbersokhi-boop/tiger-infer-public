"""Evaluate one local coding completion at a time in a bounded Linux sandbox."""
import argparse
import ast
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryFile
from time import perf_counter

CASES = Path(__file__).with_name("coding_cases.json")
LANGUAGE_FENCE = re.compile(r"\A\s*```(?:python|py|sql)?[ \t]*\n(.*?)\n```\s*\Z", re.I | re.S)

# Run in the child's namespaces. No expected outputs are sent to the child.
RUNNER = """
import builtins, json, resource, sqlite3, sys
resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
resource.setrlimit(resource.RLIMIT_AS, (96 * 1024**2, 96 * 1024**2))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
resource.setrlimit(resource.RLIMIT_FSIZE, (16384, 16384))
resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
request = json.load(sys.stdin)
try:
    code, kind = request["code"], request["kind"]
    if kind == "sql":
        with sqlite3.connect(":memory:") as db:
            for statement in request["setup"]:
                db.execute(statement)
            db.commit()
            db.set_authorizer(lambda op, a, b, _c, _d: sqlite3.SQLITE_OK if
                op in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ) or
                (op == sqlite3.SQLITE_FUNCTION and b in {"count", "sum", "min", "max", "coalesce", "avg"})
                else sqlite3.SQLITE_DENY)
            db.set_progress_handler(lambda: 1, 10000)
            actual = db.execute(code).fetchmany(65)
    else:
        allowed = {k:getattr(builtins, k) for k in (
            "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance",
            "len", "list", "map", "max", "min", "range", "reversed", "set", "sorted", "str", "sum",
            "tuple", "zip", "AssertionError", "ValueError", "TypeError", "IndexError")}
        def import_json(name, *_args, **_kwargs):
            if name != "json":
                raise ImportError("module unavailable")
            return json
        allowed["__import__"] = import_json
        env = {"__builtins__":allowed}
        exec(compile(code, "<completion>", "exec"), env)
        work = env[request["entry"]]
        if kind == "test":
            actual = []
            for impl in (lambda xs: sum(xs), lambda xs: 17 if not xs else sum(xs)):
                try:
                    work(impl)
                except AssertionError:
                    actual.append(False)
                else:
                    actual.append(True)
        else:
            actual = [work(*args) for args in request["args"]]
    result = {"status":"executed", "actual":actual}
except BaseException as error:
    result = {"status":"execution_error", "error":type(error).__name__}
data = json.dumps(result, allow_nan=False)
if len(data) > 8192:
    raise SystemExit(1)
print(data)
"""


def sandbox():
    executable = shutil.which("bwrap")
    if not executable or not Path("/usr/bin/python").is_file():
        return None
    return [executable, "--unshare-all", "--unshare-user", "--disable-userns", "--cap-drop", "ALL", "--die-with-parent", "--new-session",
            "--clearenv", "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind", "/usr/bin/python", "/usr/bin/python",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
            "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp", "/usr/bin/python", "-I", "-S", "-c", RUNNER]


def evaluate(case, text, *, static_only=False):
    match = LANGUAGE_FENCE.fullmatch(text)
    code = (match[1] if match else text).strip()
    if not code or len(code.encode()) > 4096:
        return {"status":"invalid_output", "syntax_valid":None, "accepted":None}
    result = dict(syntax_valid=None, accepted=None)
    if case["kind"] != "sql":
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return result | {"status":"syntax_error", "syntax_valid":False}
        result["syntax_valid"] = True
        if any((isinstance(node, ast.Attribute) and node.attr.startswith("_")) or
               (isinstance(node, ast.Name) and node.id.startswith("__")) for node in ast.walk(tree)):
            return result | {"status":"restricted_syntax"}
    command = None if static_only else sandbox()
    if not command:
        return result | {"status":"static_review_only"}
    data = {"code":code, "kind":case["kind"]}
    if case["kind"] == "sql":
        data["setup"] = case["setup"]
    else:
        data.update(entry=case["entry"], args=[example[0] for example in case.get("cases", ())])
    try:
        with TemporaryFile() as output:
            proc = subprocess.run(command, input=json.dumps(data).encode(), stdout=output, stderr=output, timeout=4)
            output.seek(0)
            response = output.read(16385)
    except subprocess.TimeoutExpired:
        return result | {"status":"sandbox_timeout"}
    if proc.returncode or not response or len(response) > 16384:
        status = "static_review_only" if response.startswith(b"bwrap:") else "sandbox_failure"
        return result | {"status":status, "returncode":proc.returncode}
    try:
        reply = json.loads(response)
    except (ValueError, RecursionError):
        return result | {"status":"sandbox_failure"}
    if reply["status"] != "executed":
        return result | reply
    expected = case["expected"] if "expected" in case else [example[1] for example in case["cases"]]
    return result | {"status":"executed", "syntax_valid":True, "accepted":reply["actual"] == expected,
                     "actual":reply["actual"], "expected":expected}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task")
    p.add_argument("completion", type=Path)
    p.add_argument("--static-only", action="store_true")
    args = p.parse_args()
    case = next((c for c in json.loads(CASES.read_bytes()) if c["id"] == args.task), None)
    if case is None:
        p.error("unknown task")
    with args.completion.open("rb") as source:
        text = source.read(4097).decode()
    tick = perf_counter()
    result = evaluate(case, text, static_only=args.static_only)
    print(json.dumps({"task":args.task, "evaluation_ms":(perf_counter()-tick)*1000, **result}))
    return int(result.get("accepted") is not True)


if __name__ == "__main__":
    sys.exit(main())
