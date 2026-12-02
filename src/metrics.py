"""Static code metrics for Python source, computed per function.

Standard library only (ast + tokenize). scan.py uses this module, and the
classifier can import it to add features:

    from metrics import analyze_source
    for fm in analyze_source(code):
        print(fm.name, fm.cyclomatic, fm.rule_counts())
"""
from __future__ import annotations

import ast
import builtins
import io
import keyword
import math
import re
import tokenize
from dataclasses import asdict, dataclass, field

# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------

# rule id -> (kind, human-readable message)
RULES = {
    # bug smells
    "bare_except": ("smell", "bare 'except:' catches everything, including KeyboardInterrupt"),
    "except_pass": ("smell", "exception swallowed with 'pass'"),
    "none_eq": ("smell", "comparison to None with ==/!=; use 'is'/'is not'"),
    "bool_eq": ("smell", "comparison to True/False with ==/!="),
    "range_len": ("smell", "range(len(...)); consider enumerate()"),
    "mutable_default": ("smell", "mutable default argument"),
    "shadowed_builtin": ("smell", "name shadows a Python builtin"),
    "unreachable_code": ("smell", "code after return/raise/break/continue never runs"),
    "global_stmt": ("smell", "'global' statement"),
    "star_import": ("smell", "'from x import *'"),
    # security
    "eval_exec": ("security", "eval()/exec() on dynamic input"),
    "os_command": ("security", "os.system/os.popen runs a shell command"),
    "shell_true": ("security", "subprocess call with shell=True"),
    "unsafe_deserialize": ("security", "unsafe deserialization (pickle/marshal/dill/shelve)"),
    "yaml_unsafe_load": ("security", "yaml.load without a Safe loader"),
    "sql_string_build": ("security", "SQL built with string formatting passed to execute()"),
    "hardcoded_secret": ("security", "hardcoded password/secret/token"),
    "tls_verify_off": ("security", "TLS verification disabled (verify=False)"),
    "weak_hash": ("security", "weak hash (md5/sha1)"),
    "insecure_tempfile": ("security", "tempfile.mktemp is race-prone; use mkstemp"),
}

# Limits above (or, for maintainability, below) which a function is flagged.
DEFAULT_THRESHOLDS = {
    "cyclomatic": 10,
    "max_nesting": 4,
    "sloc": 60,
    "params": 5,
    "maintainability": 20.0,
}

BUILTIN_NAMES = frozenset(n for n in dir(builtins) if not n.startswith("_")) - {
    "copyright", "credits", "license", "exit", "quit", "help",
}

SECRET_NAME_RE = re.compile(
    r"(password|passwd|pwd|secret|api_?key|access_?key|private_?key|auth_?token|token|credentials?)$",
    re.IGNORECASE,
)

SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
FUNC_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)

_MATCH = getattr(ast, "Match", None)          # Python 3.10+
_MATCH_CASE = getattr(ast, "match_case", None)
_TRY_STAR = getattr(ast, "TryStar", None)     # Python 3.11+

NEST_NODES = tuple(
    n for n in (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, _TRY_STAR,
                ast.With, ast.AsyncWith, _MATCH)
    if n is not None
)
BRANCH_NODES = (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While,
                ast.ExceptHandler, ast.Assert)
TERMINATORS = (ast.Return, ast.Raise, ast.Continue, ast.Break)

# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------


@dataclass
class Finding:
    line: int
    rule: str
    kind: str
    message: str


@dataclass
class FunctionMetrics:
    file: str
    name: str            # qualified name, e.g. "MyClass.method" or "<module>"
    kind: str            # "function" | "module"
    line: int
    end_line: int
    sloc: int
    comment_lines: int
    comment_ratio: float
    has_docstring: bool
    params: int
    returns: int
    cyclomatic: int
    max_nesting: int
    halstead_volume: float
    halstead_difficulty: float
    halstead_effort: float
    maintainability: float
    findings: list = field(default_factory=list)
    flags: list = field(default_factory=list)

    @property
    def n_security(self) -> int:
        return sum(f.kind == "security" for f in self.findings)

    @property
    def n_smells(self) -> int:
        return sum(f.kind == "smell" for f in self.findings)

    def rule_counts(self) -> dict:
        counts = dict.fromkeys(RULES, 0)
        for f in self.findings:
            counts[f.rule] += 1
        return counts

    def to_dict(self) -> dict:
        d = asdict(self)
        d["n_smells"] = self.n_smells
        d["n_security"] = self.n_security
        return d


# --------------------------------------------------------------------------
# AST helpers
# --------------------------------------------------------------------------


def walk_own(node):
    """Yield descendants of `node` without descending into nested defs/classes.

    Nested def/class nodes are yielded themselves, but not their bodies, so
    each function's metrics only cover its own code.
    """
    stack = list(ast.iter_child_nodes(node))
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, SCOPE_NODES):
            stack.extend(ast.iter_child_nodes(n))


def scope_start(node) -> int:
    """First line of a def/class, including its decorators."""
    lines = [node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]
    return min(lines)


def call_name(func) -> str:
    """Dotted name of a call target: os.path.join -> 'os.path.join'."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = call_name(func.value)
        return f"{base}.{func.attr}" if base else func.attr
    return ""


def _is_const(node, *values) -> bool:
    return isinstance(node, ast.Constant) and any(
        node.value is v if v in (None, True, False) else node.value == v for v in values
    )


def _is_str_const(node) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _is_dynamic_string(node) -> bool:
    """True for f-strings, '...' % x, '...' + x, and '...'.format(x)."""
    if isinstance(node, ast.JoinedStr):
        return any(isinstance(v, ast.FormattedValue) for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.Add)):
        return _is_str_const(node.left) or _is_str_const(node.right) or \
            _is_dynamic_string(node.left) or _is_dynamic_string(node.right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return node.func.attr == "format" and _is_str_const(node.func.value)
    return False


def _target_name(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def cyclomatic_complexity(nodes) -> int:
    cc = 1
    for n in nodes:
        if isinstance(n, BRANCH_NODES):
            cc += 1
        elif isinstance(n, ast.BoolOp):
            cc += len(n.values) - 1
        elif isinstance(n, ast.comprehension):
            cc += 1 + len(n.ifs)
        elif _MATCH_CASE is not None and isinstance(n, _MATCH_CASE):
            cc += 1
    return cc


def max_nesting(body, depth: int = 0) -> int:
    best = depth
    for stmt in body:
        best = max(best, _nesting_of(stmt, depth))
    return best


def _nesting_of(stmt, depth: int) -> int:
    if isinstance(stmt, SCOPE_NODES) or not isinstance(stmt, NEST_NODES):
        return depth
    inner = depth + 1
    best = inner
    for attr in ("body", "orelse", "finalbody"):
        block = getattr(stmt, attr, None) or []
        is_elif = (attr == "orelse" and isinstance(stmt, ast.If)
                   and len(block) == 1 and isinstance(block[0], ast.If))
        if is_elif:
            best = max(best, _nesting_of(block[0], depth))  # elif stays at same level
        else:
            best = max(best, max_nesting(block, inner))
    for handler in getattr(stmt, "handlers", None) or []:
        best = max(best, max_nesting(handler.body, inner))
    for case in getattr(stmt, "cases", None) or []:
        best = max(best, max_nesting(case.body, inner))
    return best


_FSTRING_START = getattr(tokenize, "FSTRING_START", None)  # Python 3.12+


def halstead(tokens):
    """Return (volume, difficulty, effort) from a list of tokenize tokens."""
    operators, operands = [], []
    for tok in tokens:
        if tok.type == tokenize.OP:
            operators.append(tok.string)
        elif tok.type == tokenize.NAME:
            (operators if keyword.iskeyword(tok.string) else operands).append(tok.string)
        elif tok.type in (tokenize.NUMBER, tokenize.STRING) or \
                (_FSTRING_START is not None and tok.type == _FSTRING_START):
            operands.append(tok.string)
    n1, n2 = len(set(operators)), len(set(operands))
    big_n1, big_n2 = len(operators), len(operands)
    vocabulary = n1 + n2
    length = big_n1 + big_n2
    volume = length * math.log2(vocabulary) if vocabulary > 1 else 0.0
    difficulty = (n1 / 2) * (big_n2 / n2) if n2 else 0.0
    return volume, difficulty, volume * difficulty


def maintainability_index(volume: float, cc: int, sloc: int) -> float:
    """Classic MI rescaled to 0-100 (higher is easier to maintain)."""
    if sloc <= 0:
        return 100.0
    mi = 171 - 5.2 * math.log(max(volume, 1.0)) - 0.23 * cc - 16.2 * math.log(sloc)
    return max(0.0, min(100.0, mi * 100 / 171))


# --------------------------------------------------------------------------
# Findings (smells + security)
# --------------------------------------------------------------------------


def _finding(line: int, rule: str) -> Finding:
    kind, message = RULES[rule]
    return Finding(line, rule, kind, message)


def find_issues(nodes, scope_node=None) -> list:
    out = []
    add = lambda node, rule: out.append(_finding(getattr(node, "lineno", 0), rule))

    # function-level checks
    if isinstance(scope_node, FUNC_NODES):
        args = scope_node.args
        for default in list(args.defaults) + [d for d in args.kw_defaults if d is not None]:
            if isinstance(default, (ast.List, ast.Dict, ast.Set)) or (
                isinstance(default, ast.Call) and call_name(default.func) in ("list", "dict", "set")
            ):
                add(default, "mutable_default")
        all_args = args.posonlyargs + args.args + args.kwonlyargs + \
            [a for a in (args.vararg, args.kwarg) if a is not None]
        for a in all_args:
            if a.arg in BUILTIN_NAMES:
                add(a, "shadowed_builtin")
        # secrets as default values: def f(password="hunter22")
        positional = args.posonlyargs + args.args
        pairs = list(zip(positional[len(positional) - len(args.defaults):], args.defaults))
        pairs += [(a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None]
        for a, default in pairs:
            if SECRET_NAME_RE.search(a.arg) and _looks_like_secret(default):
                add(default, "hardcoded_secret")

    for n in nodes:
        # --- smells ---
        if isinstance(n, ast.ExceptHandler):
            if n.type is None:
                add(n, "bare_except")
            if all(isinstance(s, ast.Pass) for s in n.body):
                add(n, "except_pass")
        elif isinstance(n, ast.Compare):
            for op, right in zip(n.ops, n.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)):
                    for side in (n.left, right):
                        if _is_const(side, None):
                            add(n, "none_eq")
                        elif _is_const(side, True, False):
                            add(n, "bool_eq")
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in BUILTIN_NAMES:
            add(n, "shadowed_builtin")
        elif isinstance(n, ast.Global):
            add(n, "global_stmt")
        elif isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names):
            add(n, "star_import")

        # --- calls: smells + security ---
        if isinstance(n, ast.Call):
            name = call_name(n.func)
            short = name.rsplit(".", 1)[-1]
            kwargs = {kw.arg: kw.value for kw in n.keywords if kw.arg}

            if name == "range" and len(n.args) == 1 and isinstance(n.args[0], ast.Call) \
                    and call_name(n.args[0].func) == "len":
                add(n, "range_len")
            if name in ("eval", "exec"):
                add(n, "eval_exec")
            if name in ("os.system", "os.popen"):
                add(n, "os_command")
            if _is_const(kwargs.get("shell"), True):
                add(n, "shell_true")
            if name in ("pickle.load", "pickle.loads", "cPickle.load", "cPickle.loads",
                        "marshal.load", "marshal.loads", "dill.load", "dill.loads", "shelve.open"):
                add(n, "unsafe_deserialize")
            if name in ("yaml.load", "yaml.load_all"):
                loader = kwargs.get("Loader") or (n.args[1] if len(n.args) > 1 else None)
                if loader is None or "Safe" not in call_name(loader):
                    add(n, "yaml_unsafe_load")
            if isinstance(n.func, ast.Attribute) and short in ("execute", "executemany", "raw") \
                    and n.args and _is_dynamic_string(n.args[0]):
                add(n, "sql_string_build")
            if _is_const(kwargs.get("verify"), False):
                add(n, "tls_verify_off")
            if name in ("hashlib.md5", "hashlib.sha1") or (
                name == "hashlib.new" and n.args and _is_const(n.args[0], "md5", "sha1")
            ):
                add(n, "weak_hash")
            if name == "tempfile.mktemp":
                add(n, "insecure_tempfile")
            for kw in n.keywords:
                if kw.arg and SECRET_NAME_RE.search(kw.arg) and _looks_like_secret(kw.value):
                    add(n, "hardcoded_secret")

        # hardcoded secrets in assignments
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and _looks_like_secret(n.value):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(SECRET_NAME_RE.search(_target_name(t)) for t in targets):
                add(n, "hardcoded_secret")

    # unreachable code: a statement after a terminator in the same block.
    # The scope's own body is checked too; nested defs are checked in their own scope.
    owners = ([scope_node] if scope_node is not None else []) + \
        [n for n in nodes if not isinstance(n, SCOPE_NODES)]
    for owner in owners:
        for attr in ("body", "orelse", "finalbody"):
            block = getattr(owner, attr, None)
            if not isinstance(block, list):
                continue
            for i, stmt in enumerate(block[:-1]):
                if isinstance(stmt, TERMINATORS):
                    add(block[i + 1], "unreachable_code")
                    break

    out.sort(key=lambda f: (f.line, f.rule))
    return out


def _looks_like_secret(node) -> bool:
    return _is_str_const(node) and len(node.value) >= 4 and " " not in node.value


# --------------------------------------------------------------------------
# Source-level analysis
# --------------------------------------------------------------------------

_SKIP_TOKENS = {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                tokenize.ENDMARKER, tokenize.COMMENT}


def _line_info(source: str):
    """Return (tokens, code_lines, comment_lines) for the whole source."""
    tokens, code_lines, comment_lines = [], set(), set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            tokens.append(tok)
            if tok.type == tokenize.COMMENT:
                comment_lines.add(tok.start[0])
            elif tok.type not in _SKIP_TOKENS:
                code_lines.update(range(tok.start[0], tok.end[0] + 1))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return tokens, code_lines, comment_lines - code_lines


def _collect_functions(node, prefix, out):
    for child in walk_own(node):
        if isinstance(child, FUNC_NODES):
            qualname = prefix + child.name
            out.append((qualname, child))
            _collect_functions(child, qualname + ".", out)
        elif isinstance(child, ast.ClassDef):
            _collect_functions(child, prefix + child.name + ".", out)


def _own_lines(scope_node, start: int, end: int) -> set:
    lines = set(range(start, end + 1))
    for child in walk_own(scope_node):
        if isinstance(child, SCOPE_NODES):
            lines -= set(range(scope_start(child), child.end_lineno + 1))
    return lines


def apply_flags(fm: FunctionMetrics, thresholds: dict) -> None:
    t = thresholds
    fm.flags = []
    if fm.cyclomatic > t["cyclomatic"]:
        fm.flags.append("complex")
    if fm.max_nesting > t["max_nesting"]:
        fm.flags.append("deep-nesting")
    if fm.sloc > t["sloc"]:
        fm.flags.append("long")
    if fm.params > t["params"]:
        fm.flags.append("many-params")
    if fm.kind == "function" and fm.maintainability < t["maintainability"]:
        fm.flags.append("low-MI")
    if fm.n_security:
        fm.flags.append("security")


def analyze_source(source: str, filename: str = "<string>", thresholds: dict = None) -> list:
    """Analyze Python source; return a list of FunctionMetrics.

    Raises SyntaxError if the source does not parse.
    """
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    tree = ast.parse(source, filename)
    tokens, code_lines, comment_lines = _line_info(source)
    n_lines = source.count("\n") + 1

    scopes = [("<module>", tree)]
    _collect_functions(tree, "", scopes)

    results = []
    for qualname, node in scopes:
        is_module = isinstance(node, ast.Module)
        start = 1 if is_module else scope_start(node)
        end = n_lines if is_module else node.end_lineno
        own = _own_lines(node, start, end)
        own_nodes = list(walk_own(node))

        sloc = len(own & code_lines)
        n_comments = len(own & comment_lines)
        if is_module and sloc == 0:
            continue

        volume, difficulty, effort = halstead(t for t in tokens if t.start[0] in own)
        cc = cyclomatic_complexity(own_nodes)

        if is_module:
            params = 0
        else:
            a = node.args
            names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
            names += [x.arg for x in (a.vararg, a.kwarg) if x is not None]
            params = len([n for n in names if n not in ("self", "cls")])

        fm = FunctionMetrics(
            file=filename,
            name=qualname,
            kind="module" if is_module else "function",
            line=start,
            end_line=end,
            sloc=sloc,
            comment_lines=n_comments,
            comment_ratio=round(n_comments / (sloc + n_comments), 3) if sloc + n_comments else 0.0,
            has_docstring=ast.get_docstring(node) is not None,
            params=params,
            returns=sum(isinstance(n, ast.Return) for n in own_nodes),
            cyclomatic=cc,
            max_nesting=max_nesting(node.body),
            halstead_volume=round(volume, 2),
            halstead_difficulty=round(difficulty, 2),
            halstead_effort=round(effort, 2),
            maintainability=round(maintainability_index(volume, cc, sloc), 2),
            findings=find_issues(own_nodes, node),
        )
        apply_flags(fm, thresholds)
        results.append(fm)
    return results
