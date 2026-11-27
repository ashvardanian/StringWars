"""Rejects imports inside function bodies and StringZilla item imports.

    python3 -I .githooks/imports.py [--worktree] <Python and Rust files>

Python imports belong at module scope, optional libraries behind one `try`/`except ImportError` guard. Rust reaches
StringZilla only through `use stringzilla as sz;` and `sz::Name` paths, and keeps `use` out of function bodies.
Files are read from the index, as `git show ":<file>"` prints them, unless `--worktree` reads them from disk.
"""

import ast
import re
import subprocess
import sys

RUST_TOKENS = re.compile(r'\br(#*)"|"|\'(?:\\.|[^\'\\])\'|//[^\n]*|/\*|[{};]|\buse\b|\bmod\s+\w+|\bstringzilla\s*::')


def read(path: str, worktree: bool) -> str:
    if worktree:
        with open(path, encoding="utf-8") as file:
            return file.read()
    return subprocess.run(["git", "show", f":{path}"], check=True, capture_output=True, text=True).stdout


def python_findings(path: str, source: str) -> list[str]:
    findings = []

    def walk(node: ast.AST, in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if in_function and isinstance(child, (ast.Import, ast.ImportFrom)):
                findings.append(f"{path}:{child.lineno}: no imports inside functions; hoist to module scope")
            walk(child, in_function or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)))

    walk(ast.parse(source), False)
    return findings


def rust_findings(path: str, source: str) -> list[str]:
    findings = []
    blocks: list[str] = []
    statement = 0
    position = 0
    while match := RUST_TOKENS.search(source, position):
        token = match.group()
        line = source.count("\n", 0, match.start()) + 1
        position = match.end()
        if token.startswith('r') and token.endswith('"') or token == '"':
            hashes = match.group(1) or ""
            closer = re.compile(r'"' + re.escape(hashes) if token != '"' else r'(?<!\\)(?:\\\\)*"')
            end = closer.search(source, position)
            position = end.end() if end else len(source)
        elif token == "/*":
            depth = 1
            while depth and (end := re.compile(r"/\*|\*/").search(source, position)):
                depth += 1 if end.group() == "/*" else -1
                position = end.end()
        elif token.startswith(("//", "'")):
            continue
        elif token == "{":
            blocks.append("mod" if re.search(r"\bmod\s+\w+\s*$", source[statement : match.start()]) else "other")
            statement = position
        elif token == "}":
            blocks and blocks.pop()
            statement = position
        elif token == ";":
            statement = position
        elif token == "use":
            if blocks and blocks[-1] != "mod":
                findings.append(f"{path}:{line}: no `use` inside function bodies; move it to module scope")
            tail = re.match(r"\s+(::)?stringzilla\b(\s+as\s+sz\s*;)?", source[position:])
            if tail and not tail.group(2):
                findings.append(f"{path}:{line}: reach StringZilla through `use stringzilla as sz;` and `sz::Name`")
        elif token.startswith("stringzilla"):
            if not re.search(r"\buse\s+(::)?$", source[max(0, match.start() - 8) : match.start()]):
                findings.append(f"{path}:{line}: reach StringZilla through `use stringzilla as sz;` and `sz::Name`")
    return findings


def main() -> int:
    arguments = sys.argv[1:]
    worktree = "--worktree" in arguments
    findings = []
    for path in (argument for argument in arguments if argument != "--worktree"):
        source = read(path, worktree)
        if path.endswith(".py"):
            findings += python_findings(path, source)
        elif path.endswith(".rs"):
            findings += rust_findings(path, source)
    for finding in findings:
        print(finding)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
