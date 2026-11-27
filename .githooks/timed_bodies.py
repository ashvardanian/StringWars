"""Rejects transfers, uploads, missing device synchronizes and per-call allocations inside timed bodies.

A timed body is the callable or closure argument of a timer call, never its other arguments. An allocation an API
forces stays allowed with a trailing `# timed: <API> allocates ...` or `// timed: ...` marker on its line.

    python3 -I .githooks/timed_bodies.py [--worktree] <bench, device or harness files>

Files are read from the index, as `git show ":<file>"` prints them, unless `--worktree` reads them from disk.
"""

import ast
import re
import subprocess
import sys

# Timer -> position of its timed callable; `measure_rival` takes a `walk` that returns the timed callable.
PYTHON_TIMERS = {
    "measure": 3,
    "measure_with_setup": 4,
    "measure_rival": 4,
    "pass_over": 0,
    "bench_hash_function": 3,
    "bench_sort_operation": 3,
    "bench_op": 5,
    "bench_build": 4,
    "bench_query": 3,
    "bench_multihash": 3,
    "measure_pairwise_baseline": 2,
}
PYTHON_RETURNS_TIMED = {"measure_rival"}

PYTHON_TRANSFERS = {"to_arrow", "to_pandas", "to_numpy", "values_host", "to_pylist", "tolist", "asnumpy", "from_dlpack"}
PYTHON_DEVICE_TRANSFERS = {"item", "get", "sum", "max", "min", "mean"}
PYTHON_UPLOADS = {("cudf", "Series"), ("cudf", "concat"), ("cp", "asarray"), ("cp", "array"), ("cupy", "asarray")}
PYTHON_UPLOADS |= {("cupy", "array"), ("torch", "tensor"), ("mx", "array")}
PYTHON_ALLOCATIONS = {("np", name) for name in ("empty", "zeros", "array", "asarray")}
PYTHON_PER_CALL_CONTEXTS = {"no_grad", "sdpa_kernel"}
PYTHON_DEVICE_NAMES = {"cp", "cupy", "cudf", "cuml", "mx"}

RUST_TIMERS = (
    "measure",
    "measure_with_setup",
    "measure_per_thread",
    "measure_search",
    "measure_multihash",
    "measure_build",
    "measure_query",
    "measure_argsort",
    "measure_line_tokenizer",
    "measure_mut_token",
    "measure_rival",
    "bench_each_token",
    "bench_stateless_hash",
)
# A `copy_in` into the `Global` allocator stays on the host, as the memory suite's own row measures.
RUST_RULES = [
    ("transfer", re.compile(r"\b(dtoh|htod|clone_dtoh|memcpy_dtov|sync_reclaim)\b")),
    ("upload", re.compile(r"\bcopy_in\((?![^;]*\bGlobal\b)|\bUnifiedAllocator::new\b|\balloc_zeros\b")),
]
RUST_ALLOCATIONS = re.compile(
    r"\.to_vec\(|\.collect\b|\bvec!|\.to_string\(|\.to_owned\(|\bformat!|::zeros\(|\bfrom_vec\b|\bBox::new\b"
    r"|\bextend_from_slice\b|\.dot\(\s*&[^;]*?\.t\(\)|&\w+\s*[*-]\s*&\w+|\bCrypter::new\b|\bmean_length\("
)
ESCAPE = re.compile(r"(#|//)\s*timed:")


def read(path: str, worktree: bool) -> str:
    if worktree:
        with open(path, encoding="utf-8") as file:
            return file.read()
    return subprocess.run(["git", "show", f":{path}"], check=True, capture_output=True, text=True).stdout


def dotted(node: ast.expr) -> tuple[str, ...]:
    """`np.zeros` as `("np", "zeros")`, or empty for anything but a chain of names."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ()
    return (node.id, *reversed(parts))


def called_name(node: ast.Call) -> str:
    function = node.func
    return (
        function.attr if isinstance(function, ast.Attribute) else function.id if isinstance(function, ast.Name) else ""
    )


class PythonFile:
    def __init__(self, path: str, source: str) -> None:
        self.path, self.lines = path, source.splitlines()
        self.tree = ast.parse(source, path)
        self.bindings: dict[str, list[ast.AST]] = {}
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.bindings.setdefault(node.name, []).append(node)
            elif isinstance(node, ast.Assign) and isinstance(node.value, (ast.Lambda, ast.Call)):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.bindings.setdefault(target.id, []).append(node.value)
        self.findings: set[tuple[int, str]] = set()

    def bodies(self, node: ast.AST, returned: bool = False, depth: int = 0) -> list[list[ast.AST]]:
        """The statements a timer runs when handed `node`, one list per callable it may be: a lambda's body, a
        `def`'s statements, a partial's or a `pass_over`'s function; with `returned`, what `node` returns instead."""
        if depth > 8:
            return []
        if isinstance(node, ast.Lambda):
            return self.bodies(node.body, False, depth + 1) if returned else [[node.body]]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not returned:
                return [list(node.body)]
            values = [child.value for child in ast.walk(node) if isinstance(child, ast.Return) and child.value]
            return [body for value in values for body in self.bodies(value, False, depth + 1)]
        if isinstance(node, ast.Call) and not returned:
            if called_name(node) in ("partial", "pass_over") and node.args:
                return self.bodies(node.args[0], False, depth + 1)
            return []
        if isinstance(node, ast.Name):
            return [
                body for bound in self.bindings.get(node.id, []) for body in self.bodies(bound, returned, depth + 1)
            ]
        return []

    def report(self, node: ast.AST, rule: str, escapable: bool = False) -> None:
        line = self.lines[node.lineno - 1] if node.lineno <= len(self.lines) else ""
        if escapable and ESCAPE.search(line):
            return
        self.findings.add((node.lineno, f"{rule}: {line.strip()}"))

    def check_body(self, body: list[ast.AST]) -> None:
        nodes = [node for statement in body for node in ast.walk(statement)]
        device = any(
            isinstance(node, ast.Name)
            and (node.id in PYTHON_DEVICE_NAMES or node.id.startswith(("device_", "cudf_", "Cuml")))
            for node in nodes
        )
        synchronized = any(
            isinstance(node, ast.Call) and ("ynchronize" in called_name(node) or dotted(node.func) == ("mx", "eval"))
            for node in nodes
        )
        if device and not synchronized:
            self.report(body[0], "device body without a synchronize")
        for node in nodes:
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                self.report(node, "allocation", escapable=True)
            if isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    expression = item.context_expr
                    if isinstance(expression, ast.Call) and called_name(expression) in PYTHON_PER_CALL_CONTEXTS:
                        self.report(node, "allocation: a context entered per call", escapable=True)
            if not isinstance(node, ast.Call):
                continue
            name, chain = called_name(node), dotted(node.func)
            keywords = {keyword.arg for keyword in node.keywords}
            if name in PYTHON_TRANSFERS or (name in ("cpu", "numpy") and isinstance(node.func, ast.Attribute)):
                self.report(node, "transfer")
            elif device and isinstance(node.func, ast.Attribute) and name in PYTHON_DEVICE_TRANSFERS:
                self.report(node, "transfer")
            elif device and isinstance(node.func, ast.Name) and name in ("int", "float", "bool"):
                self.report(node, "transfer")
            elif chain[-2:] in PYTHON_UPLOADS or (name == "to" and (node.args or "device" in keywords)):
                self.report(node, "upload")
            elif (
                chain[-2:] in PYTHON_ALLOCATIONS
                or (isinstance(node.func, ast.Name) and name in ("list", "bytes"))
                or (name == "copy" and isinstance(node.func, ast.Attribute))
                or (name == "matmul" and "out" not in keywords)
            ):
                self.report(node, "allocation", escapable=True)

    def check(self) -> list[str]:
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Call):
                continue
            name = called_name(node)
            if name not in PYTHON_TIMERS or isinstance(node.func, ast.Attribute) and name != "pass_over":
                continue
            position = PYTHON_TIMERS[name]
            if position >= len(node.args):
                continue
            for body in self.bodies(node.args[position], returned=name in PYTHON_RETURNS_TIMED):
                self.check_body(body)
        return [f"{self.path}:{line}: {text}" for line, text in sorted(self.findings)]


def rust_masked(source: str) -> str:
    """`source` with comments and string or char literals blanked, keeping every offset and newline."""
    out, index, length = list(source), 0, len(source)
    while index < length:
        if source.startswith("//", index):
            end = source.find("\n", index)
            end = length if end < 0 else end
        elif source.startswith("/*", index):
            end = source.find("*/", index + 2)
            end = length if end < 0 else end + 2
        elif match := re.compile(r'r(#*)"').match(source, index):
            if index and (source[index - 1].isalnum() or source[index - 1] == "_"):
                index += 1
                continue
            closer = '"' + match.group(1)
            end = source.find(closer, match.end())
            end = length if end < 0 else end + len(closer)
        elif source[index] == '"':
            end = index + 1
            while end < length and source[end] != '"':
                end += 2 if source[end] == "\\" else 1
            end += 1
        elif match := re.compile(r"'(\\.[^']*|[^\\'])'").match(source, index):
            end = match.end()
        else:
            index += 1
            continue
        for position in range(index, min(end, length)):
            if out[position] != "\n":
                out[position] = " "
        index = end
    return "".join(out)


def rust_arguments(code: str, opening: int) -> list[tuple[int, int]]:
    """Spans of the top-level arguments of the call whose `(` sits at `opening`."""
    spans, depth, start = [], 0, opening + 1
    for index in range(opening, len(code)):
        character = code[index]
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
            if depth == 0:
                if code[start:index].strip():
                    spans.append((start, index))
                return spans
        elif character == "," and depth == 1:
            opened = code[start:index].lstrip()
            # A comma between a closure's `|` parameters splits no argument.
            if not (re.match(r"(move\s*)?\|", opened) and opened.count("|") % 2):
                spans.append((start, index))
                start = index + 1
    return spans


def check_rust(path: str, source: str) -> list[str]:
    code, lines = rust_masked(source), source.splitlines()
    timer = re.compile(r"(?<![\w.])(?<!fn )(" + "|".join(RUST_TIMERS) + r")\s*\(")
    findings = set()
    for call in timer.finditer(code):
        arguments = rust_arguments(code, call.end() - 1)
        if not arguments:
            continue
        start, end = arguments[-1]
        closure = code[start:end].lstrip()
        if not re.match(r"(move\s*)?\|", closure):
            continue
        for offset, text in enumerate(code[start:end].split("\n")):
            line_number = code.count("\n", 0, start) + offset + 1
            line = lines[line_number - 1]
            for rule, pattern in RUST_RULES:
                if pattern.search(text):
                    findings.add((line_number, f"{rule}: {line.strip()}"))
            if RUST_ALLOCATIONS.search(text) and not ESCAPE.search(line):
                findings.add((line_number, f"allocation: {line.strip()}"))
    return [f"{path}:{line}: {text}" for line, text in sorted(findings)]


def main(arguments: list[str]) -> int:
    worktree = bool(arguments) and arguments[0] == "--worktree"
    findings = []
    for path in arguments[worktree:]:
        source = read(path, worktree)
        if path.endswith(".py"):
            findings += PythonFile(path, source).check()
        elif path.endswith(".rs"):
            findings += check_rust(path, source)
    if findings:
        print("pre-commit: a timed body transfers, uploads, skips a device synchronize or allocates per call;")
        print("            move it before the clock, or mark an API-forced allocation `timed: <API> allocates`:")
        print("\n".join(findings))
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
