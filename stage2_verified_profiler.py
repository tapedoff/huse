"""Stage 2 (verified): LLM component profiler with a deterministic fact-checker.

The LLM only writes the plain-English wording. Everything that CAN be checked
mechanically is extracted with tree-sitter (the same parser ast-grep is built on)
and every AI card is rejected unless it agrees with those facts:

  * Step-by-step coverage : every call / branch / loop / return / mutation /
                            side-effect line must sit inside a behavior step, in
                            order, with no step swallowing too much logic.
  * Inputs                : every real parameter must be described, by exact name.
  * Outputs               : "returns ..." only if the code really returns a value,
                            and outputs must not be empty if it does.
  * Side effects          : "pure" is rejected if file / network / subprocess /
                            database / env / console / sleep / randomness /
                            state-mutation evidence exists, and every detected
                            category must be mentioned.
  * Invented symbols      : identifiers the AI mentions (`backticked`, snake_case,
                            or name()) must literally exist in the component.
  * Line citations        : every step's lines must lie inside the component.

Rejected cards are sent back to the model with the exact reasons (up to
--max-attempts). Optional extras:
  * --judge-model         : a second, skeptical model reviews the English meaning.
  * --effect-rules FILE   : your own ast-grep patterns (needs `pip install ast-grep-py`).
  * Transitive effects    : after profiling, side effects are propagated through
                            the in-repo call graph (A calls B, B writes a file
                            -> A is not really pure).
"""
import argparse
import json
import os
import re
import sqlite3
import subprocess
import textwrap
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from pathlib import Path

_TS_IMPORT_ERR = ""
get_parser = None
try:
    from tree_sitter_language_pack import get_parser as _tslp_get_parser
    get_parser = _tslp_get_parser
except Exception as _ts_exc:  # pragma: no cover - fallback to official tree-sitter grammar wheels
    _TS_IMPORT_ERR = repr(_ts_exc)
    try:
        import importlib as _importlib
        from tree_sitter import Language as _TSLanguage, Parser as _TSParser

        _TS_LANG_MODS = {
            "python": "tree_sitter_python",
            "c": "tree_sitter_c",
            "cpp": "tree_sitter_cpp",
            "rust": "tree_sitter_rust",
            "bash": "tree_sitter_bash",
        }
        _TS_PARSER_CACHE: dict[str, object] = {}

        def _wheel_get_parser(lang: str):
            if lang not in _TS_PARSER_CACHE:
                mod = _importlib.import_module(_TS_LANG_MODS[lang])
                _TS_PARSER_CACHE[lang] = _TSParser(_TSLanguage(mod.language()))
            return _TS_PARSER_CACHE[lang]

        get_parser = _wheel_get_parser
    except Exception as _ts_exc2:
        _TS_IMPORT_ERR = f"{_TS_IMPORT_ERR} | wheel fallback: {_ts_exc2!r}"

try:  # optional: only needed for --effect-rules
    from ast_grep_py import SgRoot
except ImportError:  # pragma: no cover
    SgRoot = None

VERIFIER_VERSION = "3.0"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_OPENROUTER_API_KEY = ""

# ---------------------------------------------------------------------------
# Language specs (node types match Stage 1's tree-sitter grammars)
# ---------------------------------------------------------------------------

LANG_SPECS = {
    "python": {
        "defs": {"function_definition", "class_definition", "decorated_definition"},
        "functions": {"function_definition"},
        "calls": {"call": "function"},
        "branches": {"if_statement", "elif_clause", "match_statement", "case_clause",
                     "try_statement", "except_clause", "conditional_expression"},
        "loops": {"for_statement", "while_statement", "for_in_clause"},
        "exits": {"return_statement", "yield", "raise_statement"},
    },
    "c": {
        "defs": {"function_definition", "struct_specifier", "enum_specifier", "union_specifier"},
        "functions": {"function_definition"},
        "calls": {"call_expression": "function"},
        "branches": {"if_statement", "switch_statement", "case_statement", "conditional_expression"},
        "loops": {"for_statement", "while_statement", "do_statement"},
        "exits": {"return_statement", "goto_statement"},
    },
    "cpp": {
        "defs": {"function_definition", "struct_specifier", "class_specifier", "enum_specifier",
                 "union_specifier", "namespace_definition"},
        "functions": {"function_definition"},
        "calls": {"call_expression": "function"},
        "branches": {"if_statement", "switch_statement", "case_statement", "conditional_expression",
                     "try_statement", "catch_clause"},
        "loops": {"for_statement", "while_statement", "do_statement", "for_range_loop"},
        "exits": {"return_statement", "throw_statement", "goto_statement"},
    },
    "rust": {
        "defs": {"function_item", "function_signature_item", "struct_item", "enum_item", "union_item",
                 "trait_item", "impl_item", "mod_item", "type_item", "associated_type", "macro_definition"},
        "functions": {"function_item", "function_signature_item"},
        "calls": {"call_expression": "function", "macro_invocation": "macro"},
        "branches": {"if_expression", "match_expression", "try_expression"},
        "loops": {"for_expression", "while_expression", "loop_expression"},
        "exits": {"return_expression"},
    },
    "bash": {
        "defs": {"function_definition"},
        "functions": {"function_definition"},
        "calls": {"command": "name"},
        "branches": {"if_statement", "elif_clause", "case_statement", "case_item"},
        "loops": {"for_statement", "c_style_for_statement", "while_statement"},
        "exits": set(),
    },
}

# Same rule as Stage 1: these only count as definitions when they have a body.
NEEDS_BODY_NODES = {"struct_specifier", "class_specifier", "enum_specifier", "union_specifier", "mod_item"}

MUTATING_METHODS = {
    "python": {"append", "extend", "insert", "remove", "pop", "popitem", "clear", "update", "setdefault",
               "add", "discard", "sort", "reverse", "appendleft", "extendleft", "popleft", "put",
               "put_nowait", "fill_", "zero_", "copy_", "add_", "sub_", "mul_", "div_", "clamp_",
               "resize_", "requires_grad_", "set_", "write", "writelines", "seek", "truncate"},
    "cpp": {"push_back", "emplace_back", "insert", "erase", "clear", "pop_back", "push", "pop",
            "resize", "assign", "swap", "emplace", "push_front", "pop_front", "reset", "release"},
    "c": set(),
    "rust": {"push", "push_str", "insert", "remove", "clear", "pop", "extend", "truncate", "drain",
             "retain", "sort", "sort_by", "sort_by_key", "dedup", "append", "swap", "push_back",
             "push_front", "pop_back", "pop_front", "get_mut", "iter_mut", "set", "take", "replace"},
    "bash": set(),
}

# (category, regex over the normalised call name, e.g. "self.conn.commit")
CALL_EFFECT_RULES = [
    ("database", r"(^|\.)(sqlite3|psycopg2?|pymysql|mysql\.connector|duckdb)\.connect$|(^|\.)create_engine$"),
    ("database", r"(^|\.)(execute|executemany|executescript|commit|rollback|fetchone|fetchall|fetchmany|"
                 r"insert_one|insert_many|update_one|update_many|delete_one|delete_many|replace_one|bulk_write)$"),
    ("subprocess", r"^(subprocess\.\w+|os\.(system|popen|exec\w*|spawn\w*|fork|kill)|"
                   r"asyncio\.create_subprocess_\w+|pexpect\.\w+|Popen)$"),
    ("subprocess", r"(^|::)(Command::new|system|popen|execv\w*|execl\w*|fork|posix_spawn\w*)$"),
    ("network", r"^(requests|httpx|aiohttp|urllib\.request|urllib3|http\.client|socket|websockets?|grpc|"
                r"boto3|paramiko|smtplib|ftplib)\.\w+"),
    ("network", r"(^|\.)(urlopen|urlretrieve|getaddrinfo|create_connection|sendall|recv|recvfrom|sendto)$"),
    ("network", r"(^|::)(reqwest::\w+|curl_easy_\w+)"),
    ("network", r"(completions\.create|generate_content|messages\.create|embeddings\.create)$"),
    ("network", r"(^|\.)(session|client|http|requests|httpx)\.(get|post|put|patch|delete|head|request|send)$"),
    ("file_io", r"^(open|io\.open|codecs\.open|gzip\.open|bz2\.open|lzma\.open|tarfile\.open|"
                r"zipfile\.ZipFile|h5py\.File|tempfile\.\w+)$"),
    ("file_io", r"(^|\.)(read_text|write_text|read_bytes|write_bytes|mkdir|makedirs|rmdir|removedirs|unlink|"
                r"rmtree|copyfile|copy2|copytree|copyfileobj|touch|iterdir|rglob|listdir|scandir|savefig|"
                r"imwrite|imread|to_csv|to_parquet|to_pickle|to_excel|read_csv|read_parquet|read_pickle|"
                r"read_excel|read_json|savez|savez_compressed|savetxt|loadtxt|fromfile|tofile|is_file|is_dir)$"),
    ("file_io", r"^(json|pickle|yaml|torch|np|numpy|joblib|dill|cloudpickle|toml|msgpack)\."
                r"(dump|load|save|safe_dump|safe_load|full_load)$"),
    ("file_io", r"^(os\.path\.(exists|isfile|isdir|getsize|getmtime)|os\.(stat|lstat|access|chmod|chown|"
                r"replace|rename|remove|unlink|mkdir|makedirs|listdir|scandir|walk)|glob\.i?glob|"
                r"shutil\.\w+)$"),
    ("file_io", r"(^|::)(fopen|fclose|fread|fwrite|fprintf|fscanf|fputs|fgets|fflush|freopen|remove|rename|"
                r"File::open|File::create|OpenOptions::new|fs::\w+|create_dir_all|read_to_string)$"),
    ("environment", r"^(os\.(putenv|unsetenv|chdir|getenv|getcwd|environ\.\w+)|getenv|setenv|putenv|unsetenv|"
                    r"chdir|(std::)?env::(var|vars|set_var|remove_var|current_dir|set_current_dir|args))$"),
    ("console_output", r"^(print|pprint|pprint\.pprint|printf|puts|perror|tqdm|tqdm\.\w+|warnings\.warn|"
                       r"sys\.(stdout|stderr)\.write|click\.echo|rich\.print|console\.print)$"),
    ("console_output", r"^(self\.)?(logging|logger|log|_logger|_log|LOGGER|LOG)\."
                       r"(debug|info|warning|warn|error|exception|critical|log)$"),
    ("console_output", r"^(println|eprintln|print|eprint|dbg|info|warn|error|debug|trace|log::\w+)!$"),
    ("sleep", r"^(time\.sleep|asyncio\.sleep|sleep|usleep|nanosleep|thread::sleep|std::thread::sleep|"
              r"std::this_thread::sleep_for|tokio::time::sleep)$"),
    ("nondeterminism", r"^(random\.\w+|np\.random\.\w+|numpy\.random\.\w+|torch\.(rand|randn|randint|randperm)\w*|"
                       r"uuid\.uuid[14]|secrets\.\w+|os\.urandom|time\.(time|time_ns|monotonic|perf_counter)|"
                       r"datetime\.(datetime\.)?(now|utcnow|today)|date\.today|rand|srand|random|rand::\w+|"
                       r"thread_rng|Instant::now|SystemTime::now)$"),
]
CALL_EFFECT_RULES = [(cat, re.compile(rx)) for cat, rx in CALL_EFFECT_RULES]

BASH_COMMAND_EFFECTS = {
    "file_io": {"rm", "mv", "cp", "mkdir", "rmdir", "touch", "tee", "ln", "chmod", "chown", "dd", "tar",
                "unzip", "zip", "find", "ls", "cat"},
    "network": {"curl", "wget", "ssh", "scp", "rsync", "nc", "ping"},
    "database": {"sqlite3", "psql", "mysql", "redis-cli"},
    "console_output": {"echo", "printf"},
    "sleep": {"sleep"},
    "environment": {"cd", "export", "pushd", "popd", "source", "."},
    "subprocess": {"rm", "mv", "cp", "mkdir", "curl", "wget", "git", "python", "python3", "pip", "docker",
                   "make", "grep", "sed", "awk", "sort", "xargs", "bash", "sh", "kill", "nohup", "ssh",
                   "tar", "find", "uv", "npm", "node", "cmake", "cargo"},
}

EFFECT_KEYWORDS = {
    "file_io": ("file", "disk", "filesystem", "path", "director", "read", "writ", "save", "load", "i/o"),
    "network": ("network", "http", "request", "api", "url", "socket", "remote", "download", "upload",
                "server", "llm", "endpoint", "internet", "web"),
    "subprocess": ("subprocess", "process", "command", "shell", "spawn", "external program", "system call"),
    "database": ("database", "sqlite", "sql", "db", "query", "commit", "table", "insert", "cursor",
                 "transaction"),
    "environment": ("environment", "env", "working directory", "cwd", "chdir"),
    "console_output": ("print", "log", "console", "stdout", "stderr", "terminal", "progress", "warn", "echo"),
    "sleep": ("sleep", "wait", "pause", "delay", "block", "throttl"),
    "nondeterminism": ("random", "time", "clock", "nondetermin", "non-determin", "uuid", "date",
                       "timestamp", "seed"),
    "state_mutation": ("mutat", "modif", "updat", "set", "assign", "attribute", "field", "member", "state",
                       "in place", "in-place", "append", "increment", "change", "stor", "clear", "remov",
                       "add", "initializ", "configur", "record", "cache", "track", "populat", "writ"),
    "global_mutation": ("global", "module-level", "module level", "static", "shared", "nonlocal", "state"),
}

PURE_CLAIM_RX = re.compile(r"^\s*(pure|none|no side[- ]?effects?)\b", re.IGNORECASE)
IDENT_RX = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
SYMBOL_ALLOW = {"None", "True", "False", "self", "cls", "this", "null", "nullptr", "NULL", "void", "Self",
                "super"}


class CardRejected(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


# ---------------------------------------------------------------------------
# Deterministic fact extraction (tree-sitter)
# ---------------------------------------------------------------------------

def _count_errors(root) -> int:
    count = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            count += 1
            continue
        if node.has_error:
            stack.extend(node.children)
    return count


def parse_best(raw_code: str, language: str):
    """Parse a component. Stage 1 slices methods out of their class, so line 1 has
    lost its indentation (``@decorator`` at column 0, ``def`` at column 4). For Python,
    try re-indenting line 1 and keep whichever variant parses with the fewest errors.
    Only whitespace changes, so line numbers stay identical."""
    parser = get_parser(language)
    best_text = raw_code
    best_tree = parser.parse(raw_code.encode("utf-8", errors="replace"))
    best_err = _count_errors(best_tree.root_node)
    if language == "python" and best_err:
        lines = raw_code.splitlines()
        indents = sorted({re.match(r"[ \t]*", ln).group(0) for ln in lines[1:] if ln.strip()}, key=len)
        for indent in indents:
            if not indent:
                continue
            candidate = textwrap.dedent(indent + raw_code)
            tree = parser.parse(candidate.encode("utf-8", errors="replace"))
            err = _count_errors(tree.root_node)
            if err < best_err:
                best_text, best_tree, best_err = candidate, tree, err
                if err == 0:
                    break
    return best_text, best_tree, best_err


def _key(node) -> tuple:
    return (node.type, node.start_byte, node.end_byte)


def _is_def(node, spec) -> bool:
    if node.type not in spec["defs"]:
        return False
    if node.type in NEEDS_BODY_NODES and node.child_by_field_name("body") is None:
        return False
    return True


def _find_root_def(tree, spec):
    queue = deque([tree.root_node])
    while queue:
        node = queue.popleft()
        if _is_def(node, spec):
            return node
        queue.extend(node.children)
    return tree.root_node


def _inner_def(node):
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition")
        if inner is not None:
            return inner
    return node


def _root_identifier(node, text):
    """Leftmost base name of an expression: self.a.b[0] -> 'self', p->x -> 'p'."""
    for _ in range(25):
        if node is None:
            return None
        if node.type in ("identifier", "self", "this"):
            return text(node)
        nxt = None
        for field in ("object", "value", "argument", "function"):
            nxt = node.child_by_field_name(field)
            if nxt is not None:
                break
        if nxt is None:
            named = [c for c in node.named_children if c.type != "comment"]
            nxt = named[0] if named else None
        node = nxt
    return None


def _param_name(node, text):
    if node is None:
        return None
    if node.type == "identifier":
        return text(node)
    for field in ("name", "pattern", "declarator"):
        child = node.child_by_field_name(field)
        if child is not None:
            return _param_name(child, text)
    for child in node.named_children:
        if child.type == "identifier":
            return text(child)
        if child.type in ("list_splat_pattern", "dictionary_splat_pattern", "mut_pattern",
                          "pointer_declarator", "reference_declarator"):
            return _param_name(child, text)
    return None


def extract_params(def_node, language, text) -> list[str]:
    params_node = None
    if language in ("python", "rust"):
        params_node = def_node.child_by_field_name("parameters")
    elif language in ("c", "cpp"):
        decl = def_node.child_by_field_name("declarator")
        while decl is not None:
            if decl.type == "function_declarator":
                params_node = decl.child_by_field_name("parameters")
                break
            decl = decl.child_by_field_name("declarator")
    if params_node is None:
        return []
    names = []
    for p in params_node.named_children:
        if p.type in ("comment", "self_parameter", "keyword_separator", "positional_separator"):
            continue
        name = _param_name(p, text)
        if name and name not in ("self", "cls", "this") and name not in names:
            names.append(name)
    return names


def _returns_value_static(def_node, language, text):
    if language in ("c", "cpp"):
        type_node = def_node.child_by_field_name("type")
        if type_node is None:
            return False  # constructors / destructors
        declarator = def_node.child_by_field_name("declarator")
        if text(type_node).strip() == "void" and declarator is not None and declarator.type == "function_declarator":
            return False
        return True
    if language == "rust":
        return def_node.child_by_field_name("return_type") is not None
    return None


def categorize_call(name: str, language: str) -> list[str]:
    cats = []
    if language == "bash":
        base = name.strip().split("/")[-1]
        for cat, names in BASH_COMMAND_EFFECTS.items():
            if base in names:
                cats.append(cat)
        return cats
    for cat, rx in CALL_EFFECT_RULES:
        if rx.search(name) and cat not in cats:
            cats.append(cat)
    return cats


def analyze_component(
    raw_code: str,
    language: str,
    base_line: int,
    collapse_over: int = 150,
    custom_rules: list[dict] | None = None,
) -> dict:
    spec = LANG_SPECS.get(language)
    if spec is None:
        raise ValueError(f"unsupported language: {language}")

    parse_text, tree, error_count = parse_best(raw_code, language)
    src = parse_text.encode("utf-8", errors="replace")

    def text(node) -> str:
        return src[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def line_of(node) -> int:
        return base_line + node.start_point[0]

    root = _find_root_def(tree, spec)
    root_inner = _inner_def(root)
    root_keys = {_key(root), _key(root_inner)}
    is_function = root_inner.type in spec["functions"]

    params = extract_params(root_inner, language, text) if is_function else []
    returns_value = _returns_value_static(root_inner, language, text) if is_function else None
    is_generator = False
    if is_function and language == "python":
        returns_value = False

    calls, nested_defs, effects = [], [], []
    branch_lines, loop_lines, exit_lines = set(), set(), set()
    local_names, declared_globals = set(), set()
    candidates = []        # (root_name, line, snippet) for attribute/field/subscript writes
    plain_assigns = []     # (name, line)
    bash_locals_seen = set()

    def add_effect(cat, line, evidence):
        effects.append({"category": cat, "line": line, "evidence": evidence[:120]})

    def collect_targets(node):
        if node is None:
            return
        t = node.type
        if t == "identifier":
            plain_assigns.append((text(node), line_of(node)))
            if language == "python":  # in Python, assignment creates a local; in C/Rust it does not
                local_names.add(text(node))
        elif t in ("attribute", "subscript", "field_expression", "pointer_expression",
                   "subscript_expression", "index_expression", "unary_expression"):
            candidates.append((_root_identifier(node, text), line_of(node), text(node)))
        elif t in ("pattern_list", "tuple_pattern", "list_pattern", "tuple", "list",
                   "parenthesized_expression", "list_splat_pattern", "expression_list"):
            for child in node.named_children:
                collect_targets(child)

    def collect_locals(node):
        stack = [node]
        while stack:
            n = stack.pop()
            if n.type == "identifier":
                local_names.add(text(n))
            stack.extend(n.named_children)

    stack = [root]
    while stack:
        node = stack.pop()
        t = node.type
        line = line_of(node)

        if _key(node) not in root_keys and _is_def(node, spec):
            inner = _inner_def(node)
            name_node = inner.child_by_field_name("name")
            name = text(name_node) if name_node is not None else "<anonymous>"
            end_line = base_line + node.end_point[0]
            body = inner.child_by_field_name("body")
            if body is None:
                header_end = end_line
            else:
                body_row = base_line + body.start_point[0]
                header_end = body_row - 1 if (language == "python" and body_row > line_of(inner)) else body_row
                header_end = max(header_end, line)
            nested_defs.append({"name": name, "start_line": line, "end_line": end_line,
                                "header_end_line": min(header_end, end_line)})
            continue

        if t in spec["calls"]:
            fn = node.child_by_field_name(spec["calls"][t])
            if fn is None and node.named_children:
                fn = node.named_children[0]
            if fn is not None:
                call_name = re.sub(r"\s+", "", text(fn))
                if t == "macro_invocation":
                    call_name += "!"
                if call_name and len(call_name) <= 120:
                    calls.append({"name": call_name, "line": line})
                    for cat in categorize_call(call_name, language):
                        add_effect(cat, line, f"call {call_name}")
                    method_node = None
                    receiver = None
                    if fn.type == "attribute":
                        method_node, receiver = fn.child_by_field_name("attribute"), fn.child_by_field_name("object")
                    elif fn.type == "field_expression":
                        method_node = fn.child_by_field_name("field")
                        receiver = fn.child_by_field_name("value") or fn.child_by_field_name("argument")
                    if method_node is not None and text(method_node) in MUTATING_METHODS.get(language, set()):
                        candidates.append((_root_identifier(receiver, text), line, call_name))
        elif t in spec["branches"]:
            branch_lines.add(line)
        elif t in spec["loops"]:
            loop_lines.add(line)
        elif t in spec["exits"]:
            exit_lines.add(line)
            if t == "return_statement" and language == "python":
                if any(c.type != "comment" for c in node.named_children):
                    returns_value = True
            elif t == "yield" and language == "python":
                is_generator = True
                returns_value = True

        # --- locals & mutations per language ---
        if language == "python":
            if t in ("assignment", "augmented_assignment"):
                collect_targets(node.child_by_field_name("left"))
            elif t in ("for_statement", "for_in_clause"):
                collect_targets(node.child_by_field_name("left"))
            elif t == "named_expression":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    local_names.add(text(name_node))
            elif t in ("as_pattern_target", "import_statement", "import_from_statement"):
                collect_locals(node)
            elif t == "delete_statement":
                for child in node.named_children:
                    collect_targets(child)
            elif t in ("global_statement", "nonlocal_statement"):
                for child in node.named_children:
                    if child.type == "identifier":
                        declared_globals.add(text(child))
                add_effect("global_mutation", line, text(node))
        elif language in ("c", "cpp"):
            if t in ("declaration", "for_range_loop"):
                for child in node.named_children:
                    if child.type in ("init_declarator", "identifier", "pointer_declarator",
                                      "array_declarator", "reference_declarator"):
                        name = _param_name(child, text)
                        if name:
                            local_names.add(name)
                decl = node.child_by_field_name("declarator")
                if t == "for_range_loop" and decl is not None:
                    name = _param_name(decl, text)
                    if name:
                        local_names.add(name)
            elif t == "assignment_expression":
                collect_targets(node.child_by_field_name("left"))
            elif t == "update_expression":
                collect_targets(node.child_by_field_name("argument"))
        elif language == "rust":
            if t == "let_declaration":
                collect_locals(node.child_by_field_name("pattern") or node)
            elif t in ("for_expression", "let_condition"):
                pat = node.child_by_field_name("pattern")
                if pat is not None:
                    collect_locals(pat)
            elif t in ("closure_parameters", "match_pattern"):
                collect_locals(node)
            elif t in ("assignment_expression", "compound_assignment_expr"):
                collect_targets(node.child_by_field_name("left"))
        elif language == "bash":
            if t == "variable_assignment":
                name_node = node.child_by_field_name("name")
                name = text(name_node) if name_node is not None else ""
                parent = node.parent
                decl_kw = text(parent.children[0]) if parent is not None and parent.type == "declaration_command" and parent.children else ""
                if decl_kw in ("local", "declare", "typeset"):
                    bash_locals_seen.add(name)
                elif decl_kw == "export":
                    add_effect("environment", line, f"export {name}")
                elif name:
                    plain_assigns.append((name, line))
            elif t == "file_redirect":
                redirect = text(node)
                if not re.search(r"(/dev/null|&[12])\s*$", redirect):
                    add_effect("file_io", line, f"redirect {redirect.strip()}")

        stack.extend(reversed(node.children))

    # --- classify writes now that all locals are known ---
    param_set = set(params)
    for root_name, line, snippet in candidates:
        if not root_name:
            continue
        if root_name in ("self", "cls", "this"):
            add_effect("state_mutation", line, f"writes {snippet}")
        elif root_name in param_set:
            add_effect("state_mutation", line, f"mutates argument via {snippet}")
        elif root_name in declared_globals:
            add_effect("global_mutation", line, f"writes global {snippet}")
        elif root_name in local_names:
            continue
        elif language == "cpp":
            add_effect("state_mutation", line, f"writes member/global {snippet}")
        else:
            add_effect("global_mutation", line, f"writes non-local {snippet}")
    if language == "python":
        for name, line in plain_assigns:
            if name in declared_globals:
                add_effect("global_mutation", line, f"assigns global {name}")
    else:
        _classify_plain_assigns(language, plain_assigns, local_names, param_set, bash_locals_seen, add_effect)

    # --- optional ast-grep custom rules ---
    if custom_rules:
        if SgRoot is None:
            raise SystemExit("--effect-rules needs ast-grep-py: pip install ast-grep-py")
        sg_root = SgRoot(parse_text, language).root()
        nested_spans = [(d["start_line"], d["end_line"]) for d in nested_defs]
        for rule in custom_rules:
            if rule.get("language") != language:
                continue
            for match in sg_root.find_all(pattern=rule["pattern"]):
                m_line = base_line + match.range().start.line
                if any(s <= m_line <= e for s, e in nested_spans):
                    continue
                add_effect(rule["category"], m_line, f"ast-grep `{rule['pattern']}`: {match.text()[:60]}")

    # --- anchors: every line a behavior step must account for ---
    anchors: dict[int, list[str]] = defaultdict(list)
    for c in calls:
        anchors[c["line"]].append(f"call {c['name']}")
    for ln in branch_lines:
        anchors[ln].append("branch")
    for ln in loop_lines:
        anchors[ln].append("loop")
    for ln in exit_lines:
        anchors[ln].append("return/raise/yield")
    for eff in effects:
        label = f"effect:{eff['category']}"
        if label not in anchors[eff["line"]]:
            anchors[eff["line"]].append(label)
    for d in nested_defs:
        anchors[d["start_line"]].append(f"nested definition {d['name']}")

    lines = raw_code.splitlines()
    end_line = base_line + max(len(lines) - 1, 0)
    hidden, markers = set(), {}
    if len(lines) > collapse_over:
        for d in nested_defs:
            if d["end_line"] > d["header_end_line"]:
                first_hidden = d["header_end_line"] + 1
                hidden.update(range(first_hidden, d["end_line"] + 1))
                markers[first_hidden] = (f"      ... [body of `{d['name']}` L{first_hidden}-L{d['end_line']} "
                                         f"omitted; it is profiled separately]")
    numbered = []
    for idx, ln_text in enumerate(lines):
        ln = base_line + idx
        if ln in hidden:
            if ln in markers:
                numbered.append(markers[ln])
            continue
        numbered.append(f"L{ln}: {ln_text}")

    return {
        "language": language,
        "is_function": is_function,
        "root_type": root_inner.type,
        "parse_error_regions": error_count,
        "params": params,
        "returns_value": returns_value,
        "is_generator": is_generator,
        "calls": calls,
        "call_names": sorted({c["name"] for c in calls}),
        "branch_lines": sorted(branch_lines),
        "loop_lines": sorted(loop_lines),
        "exit_lines": sorted(exit_lines),
        "nested_defs": nested_defs,
        "effects": effects,
        "effect_categories": sorted({e["category"] for e in effects}),
        "anchors": {ln: anchors[ln] for ln in sorted(anchors) if base_line <= ln <= end_line},
        "code_words": set(IDENT_RX.findall(raw_code)),
        "numbered_code": "\n".join(numbered),
        "prompt_line_count": len(numbered),
        "start_line": base_line,
        "end_line": end_line,
    }


def _classify_plain_assigns(language, plain_assigns, local_names, param_set, bash_locals, add_effect):
    """C/C++/Rust/Bash: a bare `x = ...` is only local if `x` was declared in this component."""
    for name, line in plain_assigns:
        if language == "bash":
            if name not in bash_locals:
                add_effect("global_mutation", line, f"assigns shell global {name} (no `local`)")
            continue
        if name in param_set:
            continue
        declared_locally = name in local_names
        if language == "c" and not declared_locally:
            add_effect("global_mutation", line, f"assigns non-local {name}")
        elif language == "cpp" and not declared_locally:
            add_effect("state_mutation", line, f"assigns member/global {name}")
        elif language == "rust" and not declared_locally and name.isupper():
            add_effect("global_mutation", line, f"assigns static {name}")


# ---------------------------------------------------------------------------
# Card verification
# ---------------------------------------------------------------------------

def _normalize_inputs(raw_inputs) -> list[dict]:
    out = []
    for item in raw_inputs:
        if isinstance(item, dict):
            name = str(item.get("name", "")).strip()
            desc = str(item.get("description", "")).strip()
        else:
            s = str(item).strip()
            m = re.match(r"^`?([^`:\-—]+?)`?\s*(?::|—|-)\s*(.*)$", s)
            name, desc = (m.group(1).strip(), m.group(2).strip()) if m else (s.split()[0] if s else "", s)
        name = name.strip("`").lstrip("*&").strip()
        if name:
            out.append({"name": name, "description": desc})
    return out


def _mentioned_symbols(text: str) -> set[str]:
    found = set()
    for token in re.findall(r"`([^`]+)`", text):
        token = re.sub(r"\(.*\)$", "", token.strip())
        if not token or re.search(r"\s", token):
            continue
        for seg in re.split(r"\.|::|->", token):
            seg = seg.rstrip("!")
            if IDENT_RX.fullmatch(seg):
                found.add(seg)
    stripped = re.sub(r"`[^`]*`", " ", text)
    for token in re.findall(r"\b([A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]*)\b", stripped):
        found.add(token)
    for token in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\((?!s\)|es\))", stripped):
        found.add(token)
    return found


def verify_card(card: dict, facts: dict, qualified_name: str, file_path: str,
                max_anchor_lines_per_step: int) -> tuple[dict, dict]:
    errors = []
    start, end = facts["start_line"], facts["end_line"]

    for key in ("what_it_is", "system_role", "side_effects"):
        if not isinstance(card.get(key), str) or not card[key].strip():
            errors.append(f"missing or empty string field '{key}'")
    raw_inputs, outputs, steps = card.get("inputs"), card.get("outputs"), card.get("behavior_steps")
    if isinstance(raw_inputs, dict):
        raw_inputs = [{"name": str(k), "description": str(v)} for k, v in raw_inputs.items()]
    elif isinstance(raw_inputs, str):
        raw_inputs = [raw_inputs] if raw_inputs.strip() else []
    elif raw_inputs is None:
        raw_inputs = []
    if isinstance(outputs, str):
        outputs = [outputs] if outputs.strip() else []
    elif outputs is None:
        outputs = []
    if not isinstance(raw_inputs, list) or not isinstance(outputs, list):
        errors.append("'inputs' and 'outputs' must be JSON lists")
    if not isinstance(steps, list) or not steps:
        errors.append("'behavior_steps' must be a non-empty list")
    if errors:
        raise CardRejected(errors)

    # ---- steps: shape, line bounds, order, granularity, coverage ----
    clean_steps, seen_text_ranges, prev_start = [], defaultdict(list), start
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            errors.append(f"step {idx + 1} is not an object")
            continue
        desc = str(step.get("step", "")).strip()
        try:
            s_line, e_line = int(step.get("start_line")), int(step.get("end_line"))
        except (TypeError, ValueError):
            errors.append(f"step {idx + 1} has non-integer start_line/end_line")
            continue
        if len(desc) < 12:
            errors.append(f"step {idx + 1} description is too short to be meaningful")
        if s_line < start or e_line > end or s_line > e_line:
            errors.append(f"step {idx + 1} cites L{s_line}-L{e_line}, outside the component (L{start}-L{end})")
            continue
        desc_key = desc.lower()
        if any(not (e_line < ps or s_line > pe) for ps, pe in seen_text_ranges[desc_key]):
            errors.append(f"step {idx + 1} repeats an earlier step's text on overlapping lines")
        seen_text_ranges[desc_key].append((s_line, e_line))
        if s_line < prev_start:
            errors.append(f"step {idx + 1} (L{s_line}) is out of order; steps must follow the code top to bottom")
        prev_start = max(prev_start, s_line)
        clean_steps.append({"step": desc, "start_line": s_line, "end_line": e_line})

    anchors = facts["anchors"]
    # Snap 1-line off-by-one boundary misses (e.g. an `if` or `return` line 1 line outside a step)
    # when extending by 1 line stays in bounds and preserves non-decreasing start_line order.
    if clean_steps:
        for ln in anchors:
            if any(s["start_line"] <= ln <= s["end_line"] for s in clean_steps):
                continue
            for i, s in enumerate(clean_steps):
                if s["end_line"] + 1 == ln and ln <= end:
                    s["end_line"] = ln
                    break
                if s["start_line"] - 1 == ln and ln >= start:
                    prev_s = clean_steps[i - 1]["start_line"] if i > 0 else start
                    if ln >= prev_s:
                        s["start_line"] = ln
                        break

    owner_counts: dict[int, list[int]] = defaultdict(list)
    uncovered = []
    for ln in anchors:
        covering = [i for i, s in enumerate(clean_steps) if s["start_line"] <= ln <= s["end_line"]]
        if not covering:
            uncovered.append(ln)
            continue
        owner = min(covering, key=lambda i: (clean_steps[i]["end_line"] - clean_steps[i]["start_line"], -i))
        owner_counts[owner].append(ln)
    if uncovered:
        detail = ", ".join(f"L{ln} ({'/'.join(anchors[ln][:2])})" for ln in uncovered[:8])
        errors.append(f"these lines with real logic are not covered by any step: {detail}")
    for owner, lns in owner_counts.items():
        if len(lns) > max_anchor_lines_per_step:
            s = clean_steps[owner]
            errors.append(
                f"step '{s['step'][:50]}' (L{s['start_line']}-L{s['end_line']}) lumps together "
                f"{len(lns)} logic lines; split it (or add nested sub-steps) so each step owns "
                f"at most {max_anchor_lines_per_step}"
            )

    # ---- inputs ----
    inputs = _normalize_inputs(raw_inputs)
    input_names = {i["name"] for i in inputs}
    input_name_tails = {re.split(r"\.|::|->", n)[-1] for n in input_names}
    missing_params = [p for p in facts["params"] if p not in input_names and p not in input_name_tails]
    if missing_params:
        errors.append(f"inputs must describe every parameter by exact name; missing: {missing_params}")
    words = facts["code_words"]
    for name in input_names:
        tail = re.split(r"\.|::|->", name)[-1]
        if IDENT_RX.fullmatch(tail) and tail not in words and tail not in SYMBOL_ALLOW:
            errors.append(f"input '{name}' does not exist in the code")

    # ---- outputs ----
    out_texts = [str(o).strip() for o in outputs if str(o).strip()]
    if facts["returns_value"] is True and not out_texts:
        errors.append("the code returns/yields a value, but 'outputs' is empty")
    if facts["returns_value"] is False:
        for o in out_texts:
            if re.match(r"^\s*(returns?|yields?)\b", o, re.IGNORECASE) and not re.search(
                r"\b(None|nothing|void|unit|\(\))\b", o
            ):
                errors.append(f"output '{o[:60]}' claims a return value, but the code never returns one")
                break

    # ---- side effects ----
    side = card["side_effects"].strip()
    side_lower = side.lower()
    detected = facts["effect_categories"]
    if detected and PURE_CLAIM_RX.match(side):
        evidence = "; ".join(f"L{e['line']} {e['category']} ({e['evidence']})" for e in facts["effects"][:6])
        errors.append(f"side_effects claims pure, but the code has side effects: {evidence}")
    elif detected:
        for cat in detected:
            if not any(k in side_lower for k in EFFECT_KEYWORDS[cat]):
                ev = next(e for e in facts["effects"] if e["category"] == cat)
                errors.append(f"side_effects never mentions {cat} (e.g. L{ev['line']}: {ev['evidence']})")

    # ---- invented symbols ----
    allowed = (
        words
        | SYMBOL_ALLOW
        | set(EFFECT_KEYWORDS.keys())
        | set(re.split(r"\.|::", qualified_name))
        | {Path(p).stem for p in Path(file_path).parts}
        | {Path(file_path).suffix.lstrip(".")}
    )
    all_text = " ".join([card["what_it_is"], card["system_role"], side]
                        + [i["description"] for i in inputs] + out_texts + [s["step"] for s in clean_steps])
    invented = sorted(sym for sym in _mentioned_symbols(all_text) if sym not in allowed)
    if invented:
        errors.append(f"mentions identifiers that do not exist in this code: {invented[:8]}")

    if errors:
        raise CardRejected(errors)

    clean = {
        "what_it_is": card["what_it_is"].strip(),
        "system_role": card["system_role"].strip(),
        "inputs": [f"{i['name']}: {i['description']}" for i in inputs],
        "outputs": out_texts,
        "behavior_steps": clean_steps,
        "side_effects": side,
    }
    report = {
        "verifier_version": VERIFIER_VERSION,
        "anchor_lines": len(anchors),
        "steps": len(clean_steps),
        "params_checked": facts["params"],
        "returns_value": facts["returns_value"],
        "detected_effects": detected,
        "local_pure": not detected,
        "parse_error_regions": facts["parse_error_regions"],
    }
    return clean, report


# ---------------------------------------------------------------------------
# LLM calls
# ---------------------------------------------------------------------------

def _extract_json_object(text: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s == -1 or e <= s:
            raise
        parsed = json.loads(cleaned[s:e + 1])
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object")
    return parsed


def call_openrouter_json(
    prompt: str,
    model: str,
    api_key: str,
    system: str,
    temperature: float = 0.1,
    base_url: str = OPENROUTER_URL,
    timeout: float = 300.0,
) -> dict:
    payload = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for use_format in (True, False):
        if not use_format:
            payload.pop("response_format", None)
        req = urllib.request.Request(base_url, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and use_format:
                continue  # some models/endpoints reject response_format; retry without it
            raise
    choices = body.get("choices") or []
    if not choices:
        raise ValueError(f"LLM endpoint returned no choices: {str(body)[:200]}")
    content = (choices[0].get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM endpoint returned empty message content")
    return _extract_json_object(content)


def build_prompt(meta: dict, facts: dict, max_anchor_lines_per_step: int) -> str:
    s_line, e_line = facts["start_line"], facts["end_line"]
    anchor_lines = [f"  L{ln}: {', '.join(labels)}" for ln, labels in facts["anchors"].items()]
    if len(anchor_lines) > 250:
        anchor_lines = anchor_lines[:250] + [f"  ... ({len(facts['anchors']) - 250} more)"]
    effects = [f"  L{e['line']}: {e['category']} ({e['evidence']})" for e in facts["effects"][:60]]
    if facts["returns_value"] is True:
        ret = "YES" + (" (generator: yields values)" if facts["is_generator"] else "")
    elif facts["returns_value"] is False:
        ret = "NO (it never returns a value)"
    else:
        ret = "unknown / not applicable"
    tainted = "\nWARNING: Stage 1 marked this component as overlapping a syntax error.\n" if meta.get("tainted") else ""
    return f"""Translate this exact source code component into a verified plain-English card. Return ONLY a JSON object.
{tainted}
COMPONENT:
- ID: {meta['id']}
- Qualified name: {meta['qualified_name']} ({meta['type']} in {meta['language']})
- File: {meta['file_path']} (lines L{s_line}-L{e_line})

DETERMINISTIC FACTS (from the parser - these are ground truth and your card is checked against them):
- Parameters (each MUST appear in "inputs" by exact name): {facts['params'] or 'none'}
- Returns a value: {ret}
- Detected side effects:
{chr(10).join(effects) if effects else '  none detected in this component'}
- Logic lines that MUST each fall inside at least one behavior step:
{chr(10).join(anchor_lines) if anchor_lines else '  none'}

NUMBERED SOURCE CODE:
{facts['numbered_code']}

REQUIRED JSON:
{{
  "what_it_is": "One sentence: what this construct is.",
  "system_role": "One sentence: what job it does for the wider system.",
  "inputs": [{{"name": "exact_parameter_or_state_name", "description": "what it is / how it is used"}}],
  "outputs": ["What it returns or produces. If it returns nothing, describe what it produces or say 'Returns None'."],
  "behavior_steps": [
    {{"step": "Plain-English explanation of one small action", "start_line": {s_line}, "end_line": {s_line}}}
  ],
  "side_effects": "'pure' ONLY if no side effects were detected; otherwise name every detected category in plain words."
}}

RULES (violations are rejected automatically):
1. behavior_steps follow the code top to bottom (non-decreasing start_line); lines are inclusive and inside L{s_line}-L{e_line}.
2. Every logic line listed above is inside some step. A step may contain sub-steps, but the most specific step
   covering a logic line may own at most {max_anchor_lines_per_step} logic lines - use small steps.
3. "inputs" lists every parameter by its exact name (plus any read state such as self.x, if relevant).
4. Never say a function returns something if "Returns a value" is NO.
5. Only mention identifiers (in `backticks`, snake_case, or name()) that literally appear in the code.
6. Describe only what the numbered lines do. Do not guess about code you cannot see."""


def ask_judge(
    meta: dict,
    facts: dict,
    card: dict,
    model: str,
    api_key: str,
    base_url: str = OPENROUTER_URL,
    timeout: float = 300.0,
) -> dict:
    prompt = f"""You are a skeptical code reviewer. Someone translated this code into the English card below.
Do NOT rewrite it. Only find statements that are FALSE, exaggerated, or that omit something important.

CODE ({meta['qualified_name']}, L{facts['start_line']}-L{facts['end_line']}):
{facts['numbered_code']}

CARD:
{json.dumps(card, indent=2)}

Return ONLY JSON: {{"verdict": "pass" or "fail", "issues": [{{"start_line": int, "end_line": int, "problem": "..."}}]}}
Use "fail" only for real, line-cited factual errors. Wording style is not an issue."""
    result = call_openrouter_json(prompt, model, api_key, "You return strictly valid JSON.",
                                  temperature=0.0, base_url=base_url, timeout=timeout)
    issues = []
    for issue in result.get("issues") or []:
        try:
            s, e = int(issue.get("start_line")), int(issue.get("end_line"))
        except (TypeError, ValueError, AttributeError):
            continue
        if facts["start_line"] <= s <= e <= facts["end_line"] and str(issue.get("problem", "")).strip():
            issues.append({"start_line": s, "end_line": e, "problem": str(issue["problem"]).strip()[:300]})
    verdict = "fail" if str(result.get("verdict", "")).lower() == "fail" and issues else "pass"
    return {"verdict": verdict, "issues": issues, "model": model}


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

PROFILE_COLUMNS = {
    "verifier_version": "TEXT",
    "verification_json": "TEXT",
    "local_effects_json": "TEXT",
    "transitive_effects_json": "TEXT",
}


def init_profile_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS component_profiles (
            component_id TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            file_path TEXT NOT NULL,
            qualified_name TEXT NOT NULL,
            what_it_is TEXT NOT NULL,
            system_role TEXT NOT NULL,
            inputs_json TEXT NOT NULL,
            outputs_json TEXT NOT NULL,
            behavior_steps_json TEXT NOT NULL,
            static_calls_json TEXT NOT NULL,
            side_effects TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
        """
    )
    existing = {row[1] for row in conn.execute("PRAGMA table_info(component_profiles)")}
    for col, col_type in PROFILE_COLUMNS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE component_profiles ADD COLUMN {col} {col_type}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_profiles_sha256 ON component_profiles(sha256);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_profiles_file ON component_profiles(file_path);")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS component_failures (
            component_id TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            verifier_version TEXT NOT NULL,
            model TEXT NOT NULL,
            reason TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        );
        """
    )
    conn.commit()


def save_failure(conn: sqlite3.Connection, meta: dict, model: str, reason: str) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO component_failures (
            component_id, sha256, verifier_version, model, reason, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (meta["id"], meta["sha256"], VERIFIER_VERSION, model, reason[:500], int(time.time())),
    )
    conn.commit()


def save_profile(conn, meta, clean, facts_calls, local_effects, report, model, provider: str = "openrouter") -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO component_profiles (
            component_id, sha256, file_path, qualified_name, what_it_is, system_role,
            inputs_json, outputs_json, behavior_steps_json, static_calls_json, side_effects,
            provider, model, created_at, verifier_version, verification_json,
            local_effects_json, transitive_effects_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
        """,
        (
            meta["id"], meta["sha256"], meta["file_path"], meta["qualified_name"],
            clean["what_it_is"], clean["system_role"], json.dumps(clean["inputs"]),
            json.dumps(clean["outputs"]), json.dumps(clean["behavior_steps"]), json.dumps(facts_calls),
            clean["side_effects"], provider, model, int(time.time()), VERIFIER_VERSION,
            json.dumps(report), json.dumps(local_effects),
        ),
    )
    conn.execute("DELETE FROM component_failures WHERE component_id = ?", (meta["id"],))
    conn.commit()


def reuse_cached(conn, meta) -> bool:
    """Reuse a verified card for byte-identical code elsewhere, shifting line numbers."""
    row = conn.execute(
        """
        SELECT p.*, c.start_line AS src_start
        FROM component_profiles p JOIN components c ON c.id = p.component_id
        WHERE p.sha256 = ? AND p.verifier_version = ? AND p.component_id != ?
        LIMIT 1
        """,
        (meta["sha256"], VERIFIER_VERSION, meta["id"]),
    ).fetchone()
    if row is None:
        return False
    shift = meta["start_line"] - row["src_start"]
    steps = json.loads(row["behavior_steps_json"])
    for s in steps:
        s["start_line"] += shift
        s["end_line"] += shift
    effects = json.loads(row["local_effects_json"] or "[]")
    for e in effects:
        e["line"] += shift
    report = json.loads(row["verification_json"] or "{}")
    report["reused_from"] = row["component_id"]
    clean = {
        "what_it_is": row["what_it_is"], "system_role": row["system_role"],
        "inputs": json.loads(row["inputs_json"]), "outputs": json.loads(row["outputs_json"]),
        "behavior_steps": steps, "side_effects": row["side_effects"],
    }
    save_profile(conn, meta, clean, json.loads(row["static_calls_json"]), effects, report, row["model"])
    return True


def propagate_effects(conn: sqlite3.Connection, max_depth: int = 4) -> int:
    """Deterministic transitive side effects through the in-repo call graph."""
    rows = conn.execute(
        """
        SELECT p.component_id, p.static_calls_json, p.local_effects_json, c.name, c.qualified_name, c.file_path
        FROM component_profiles p JOIN components c ON c.id = p.component_id
        WHERE p.verifier_version IS NOT NULL
        """
    ).fetchall()
    info, by_name = {}, defaultdict(list)
    for r in rows:
        cats = sorted({e["category"] for e in json.loads(r["local_effects_json"] or "[]")})
        info[r["component_id"]] = {
            "calls": json.loads(r["static_calls_json"] or "[]"), "cats": cats,
            "qualified_name": r["qualified_name"], "file_path": r["file_path"],
        }
        by_name[r["name"]].append(r["component_id"])
        if r["qualified_name"] != r["name"]:
            by_name[r["qualified_name"]].append(r["component_id"])

    updated = 0
    for comp_id, data in info.items():
        tags, via, ambiguous = set(), [], set()
        seen = {comp_id}
        queue = deque([(comp_id, 0)])
        while queue:
            cur, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for call in info[cur]["calls"]:
                short = re.split(r"\.|::|->", call.rstrip("!"))[-1]
                targets = by_name.get(call) or by_name.get(short) or []
                if len(set(targets)) > 1:
                    ambiguous.add(short)
                for tgt in targets:
                    if tgt in seen:
                        continue
                    seen.add(tgt)
                    if info[tgt]["cats"]:
                        tags.update(info[tgt]["cats"])
                        if len(via) < 25:
                            via.append({"callee": info[tgt]["qualified_name"], "file": info[tgt]["file_path"],
                                        "hops": depth + 1, "effects": info[tgt]["cats"]})
                    queue.append((tgt, depth + 1))
        result = {
            "local": data["cats"],
            "inherited": sorted(tags - set(data["cats"])),
            "all": sorted(tags | set(data["cats"])),
            "truly_pure": not tags and not data["cats"],
            "via": via,
            "ambiguous_call_names": sorted(ambiguous),
        }
        conn.execute("UPDATE component_profiles SET transitive_effects_json = ? WHERE component_id = ?",
                     (json.dumps(result), comp_id))
        updated += 1
    conn.commit()
    return updated


# ---------------------------------------------------------------------------
# Graph-ranked ordering (PageRank over the in-repo call/reference graph)
# ---------------------------------------------------------------------------

CALL_TOKEN_RX = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
SKIP_CALL_NAMES = frozenset({
    # Python dunders
    "__init__", "__new__", "__del__", "__repr__", "__str__", "__len__",
    "__getitem__", "__setitem__", "__delitem__", "__iter__", "__next__",
    "__call__", "__enter__", "__exit__", "__eq__", "__ne__", "__lt__",
    "__le__", "__gt__", "__ge__", "__hash__", "__bool__", "__contains__",
    # Builtins & ubiquitous stdlib/container/tensor/logging methods
    "list", "dict", "set", "str", "int", "float", "bool", "tuple", "bytes",
    "len", "sum", "min", "max", "abs", "all", "any", "zip", "map", "filter",
    "range", "open", "print", "type", "super", "sorted", "reversed", "enumerate",
    "isinstance", "issubclass", "hasattr", "getattr", "setattr", "delattr",
    "id", "hash", "repr", "format", "next", "iter", "round", "pow", "divmod",
    "eval", "exec", "input", "object",
    "get", "put", "pop", "add", "clear", "copy", "keys", "values", "items",
    "update", "append", "extend", "insert", "remove", "read", "write", "close",
    "flush", "join", "split", "strip", "replace", "find", "index", "count",
    "info", "debug", "warning", "error", "exception", "critical", "log",
    "to", "cpu", "cuda", "numpy", "item", "clone", "detach", "view", "reshape",
    "mean", "std", "zeros", "ones", "empty", "tensor", "array", "register",
    "result", "readline", "readlines", "clip", "send", "recv", "wait", "sleep",
    "now", "time", "path", "exists", "mkdir", "glob", "resolve", "decode", "encode",
})


def compute_pagerank(
    conn: sqlite3.Connection,
    damping: float = 0.85,
    iterations: int = 25,
    max_ambiguous: int = 12,
) -> dict[int, float]:
    """Compute PageRank centrality over all components in the SQLite inventory.

    Builds a lightweight call/reference graph (no LLM or tree-sitter required):
      * Edges from caller -> callee when a symbol name in raw_code matches a
        known component name (preferring same-file definitions; skipping
        overly generic names shared by more than `max_ambiguous` components).
      * Edges from method -> parent class (via parent_id) so widely used
        methods reinforce their owning class.
    """
    comp_cols = {row[1] for row in conn.execute("PRAGMA table_info(components)")}
    parent_expr = "parent_id" if "parent_id" in comp_cols else "NULL"
    rows = conn.execute(
        f"SELECT id, name, file_path, {parent_expr} AS parent_id, raw_code "
        "FROM components WHERE raw_code IS NOT NULL"
    ).fetchall()
    if not rows:
        return {}

    nodes: list[int] = []
    by_name: dict[str, list[int]] = defaultdict(list)
    by_file_name: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r in rows:
        cid = r["id"]
        name = r["name"] or ""
        fpath = r["file_path"] or ""
        nodes.append(cid)
        if name and name not in SKIP_CALL_NAMES:
            by_file_name[(fpath, name)].append(cid)
            parts = Path(fpath).parts
            is_test = any(p in ("tests", "test", "__tests__") for p in parts) or Path(fpath).name.startswith("test_")
            if not is_test:
                by_name[name].append(cid)

    node_set = set(nodes)
    out_edges: dict[int, list[int]] = {}
    for r in rows:
        cid = r["id"]
        fpath = r["file_path"]
        targets: set[int] = set()
        pid = r["parent_id"]
        if pid is not None and pid in node_set and pid != cid:
            targets.add(pid)
        for sym in set(CALL_TOKEN_RX.findall(r["raw_code"] or "")):
            if sym in SKIP_CALL_NAMES:
                continue
            local_hits = by_file_name.get((fpath, sym))
            if local_hits:
                for t in local_hits:
                    if t != cid:
                        targets.add(t)
                continue
            global_hits = by_name.get(sym)
            if global_hits and len(global_hits) <= max_ambiguous:
                for t in global_hits:
                    if t != cid:
                        targets.add(t)
        out_edges[cid] = list(targets)

    n = len(nodes)
    rank = {cid: 1.0 / n for cid in nodes}
    for _ in range(iterations):
        dangling = sum(rank[cid] for cid in nodes if not out_edges[cid])
        base = (1.0 - damping) / n + damping * dangling / n
        new_rank = {cid: base for cid in nodes}
        for cid in nodes:
            tgts = out_edges[cid]
            if tgts:
                share = damping * rank[cid] / len(tgts)
                for t in tgts:
                    new_rank[t] += share
        rank = new_rank
    return rank


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_pending(
    conn,
    args,
    ranks: dict[int, float] | None = None,
    active_model: str = "",
) -> list[sqlite3.Row]:
    comp_cols = {row[1] for row in conn.execute("PRAGMA table_info(components)")}
    tainted_expr = "c.tainted" if "tainted" in comp_cols else "0"
    where = ["c.raw_code IS NOT NULL"]
    params: list = []
    if args.redo_unverified:
        where.append("(p.component_id IS NULL OR p.verifier_version IS NULL OR p.verifier_version != ?)")
        params.append(VERIFIER_VERSION)
    else:
        where.append("p.component_id IS NULL")
    if not getattr(args, "retry_failed", False):
        if active_model:
            where.append(
                "NOT EXISTS (SELECT 1 FROM component_failures f "
                "WHERE f.component_id = c.id AND f.sha256 = c.sha256 "
                "AND f.verifier_version = ? AND (f.model = ? OR f.reason LIKE 'parse failure%'))"
            )
            params.extend([VERIFIER_VERSION, active_model])
        else:
            where.append(
                "NOT EXISTS (SELECT 1 FROM component_failures f "
                "WHERE f.component_id = c.id AND f.sha256 = c.sha256 AND f.verifier_version = ?)"
            )
            params.append(VERIFIER_VERSION)
    if args.path_prefix:
        where.append("substr(c.file_path, 1, length(?)) = ?")
        params.extend([args.path_prefix, args.path_prefix])
    query = f"""
        SELECT c.id, c.name, c.qualified_name, c.type, c.language, c.file_path,
               c.start_line, c.end_line, c.sha256, c.raw_code, {tainted_expr} AS tainted
        FROM components c
        LEFT JOIN component_profiles p ON c.id = p.component_id
        WHERE {' AND '.join(where)}
        ORDER BY c.file_path, c.start_line
    """
    rows = conn.execute(query, params).fetchall()
    if getattr(args, "order", "file") == "pagerank":
        if ranks is None:
            ranks = compute_pagerank(conn)
        rows.sort(key=lambda r: (-ranks.get(r["id"], 0.0), r["file_path"], r["start_line"]))
    return rows[: args.limit] if args.limit > 0 else rows


def main() -> None:
    run_start = time.time()
    ap = argparse.ArgumentParser(description="Stage 2 (verified): LLM profiler with deterministic fact-checking")
    ap.add_argument("db_path", help="Path to the Stage 1 SQLite inventory")
    ap.add_argument("--provider", choices=["openrouter", "ollama"], default="openrouter",
                    help="LLM backend (openrouter or local ollama)")
    ap.add_argument("--base-url", default="",
                    help="Custom OpenAI-compatible chat/completions URL (overrides --provider URL)")
    ap.add_argument("--model", default="", help="Model ID (default: Nemotron on OpenRouter, or nemotron-3-super on Ollama)")
    ap.add_argument("--judge-model", default="", help="Optional second model that reviews each card")
    ap.add_argument("--api-key", default="", help="API key (only required for OpenRouter)")
    ap.add_argument("--path-prefix", default="", help="Only profile files starting with this prefix")
    ap.add_argument("--order", choices=["file", "pagerank"], default="file",
                    help="Order to profile components: alphabetical by file (default) or PageRank centrality")
    ap.add_argument("--limit", type=int, default=25, help="Max components to profile (0 = all)")
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="Stop cleanly after this many minutes so progress & side effects are saved (0 = unlimited)")
    ap.add_argument("--deadline-epoch", type=float, default=0.0,
                    help="Stop cleanly before this Unix timestamp (e.g. Kaggle 12h guard; 0 = unlimited)")
    ap.add_argument("--request-timeout", type=float, default=300.0,
                    help="Per-request HTTP timeout in seconds (default: 300)")
    ap.add_argument("--stall-cmd", default="",
                    help="Optional shell command to run after consecutive network/timeout errors (e.g. restart Ollama)")
    ap.add_argument("--stall-threshold", type=int, default=2,
                    help="Consecutive network/timeout errors before running --stall-cmd (default: 2)")
    ap.add_argument("--delay", type=float, default=1.0, help="Seconds to pause between API calls")
    ap.add_argument("--max-attempts", type=int, default=3, help="LLM attempts per component")
    ap.add_argument("--max-anchor-lines-per-step", type=int, default=6,
                    help="Max logic lines the most specific step may own (smaller = finer steps)")
    ap.add_argument("--collapse-over", type=int, default=150,
                    help="Components longer than this show nested definitions as headers only")
    ap.add_argument("--max-prompt-lines", type=int, default=700, help="Skip components whose prompt is longer")
    ap.add_argument("--effect-rules", default="", help="JSON file of extra ast-grep side-effect rules")
    ap.add_argument("--redo-unverified", action="store_true",
                    help="Re-profile cards made by older versions (no deterministic verification)")
    ap.add_argument("--retry-failed", action="store_true",
                    help="Re-attempt components that failed deterministic verification or size limits in earlier runs")
    ap.add_argument("--show-top", type=int, default=0, metavar="N",
                    help="Print the top N most central components by PageRank and exit (no API calls)")
    ap.add_argument("--show-facts", type=int, default=0, metavar="N",
                    help="Print deterministic facts for N pending components and exit (no API calls)")
    ap.add_argument("--propagate-only", action="store_true", help="Only recompute transitive side effects")
    ap.add_argument("--no-propagate", action="store_true", help="Skip transitive side-effect propagation")
    args = ap.parse_args()

    deadlines = []
    if args.max_minutes > 0:
        deadlines.append(run_start + args.max_minutes * 60.0)
    if args.deadline_epoch > 0:
        deadlines.append(args.deadline_epoch)
    deadline = min(deadlines) if deadlines else None

    custom_rules = []
    if args.effect_rules:
        custom_rules = json.loads(Path(args.effect_rules).read_text(encoding="utf-8"))
        if SgRoot is None:
            raise SystemExit("--effect-rules needs ast-grep-py: pip install ast-grep-py")

    conn = sqlite3.connect(args.db_path)
    conn.row_factory = sqlite3.Row
    try:
        init_profile_tables(conn)
        if args.propagate_only:
            print(f"[Stage 2] Transitive side effects updated for {propagate_effects(conn)} components")
            return

        ranks: dict[int, float] | None = None
        if args.show_top:
            ranks = compute_pagerank(conn)
            where = ["c.raw_code IS NOT NULL"]
            params: list = []
            if args.path_prefix:
                where.append("substr(c.file_path, 1, length(?)) = ?")
                params.extend([args.path_prefix, args.path_prefix])
            all_rows = conn.execute(
                f"""
                SELECT c.id, c.qualified_name, c.type, c.file_path, c.start_line, c.end_line,
                       CASE WHEN p.component_id IS NOT NULL THEN 1 ELSE 0 END AS profiled
                FROM components c
                LEFT JOIN component_profiles p ON c.id = p.component_id
                WHERE {' AND '.join(where)}
                """,
                params,
            ).fetchall()
            all_rows.sort(key=lambda r: (-ranks.get(r["id"], 0.0), r["file_path"], r["start_line"]))
            print(f"[Stage 2] Top {min(args.show_top, len(all_rows))} components by PageRank "
                  f"(out of {len(all_rows)}):")
            for i, r in enumerate(all_rows[: args.show_top], start=1):
                mark = "DONE" if r["profiled"] else "TODO"
                print(f"  {i:2d}. [{mark}] {ranks.get(r['id'], 0.0):.6f}  "
                      f"{r['file_path']} :: {r['qualified_name']} (L{r['start_line']}-{r['end_line']})")
            return

        if args.order == "pagerank":
            t0 = time.time()
            ranks = compute_pagerank(conn)
            print(f"[Stage 2] Ranked {len(ranks)} components by PageRank in {time.time() - t0:.2f}s")

        resolved_model = (
            (args.model.strip() or "nemotron-3-super")
            if args.provider == "ollama"
            else (args.model.strip() or DEFAULT_MODEL)
        )
        pending = load_pending(conn, args, ranks=ranks, active_model=resolved_model)

        if get_parser is None:
            raise SystemExit(
                f"Error: No working tree-sitter parser available ({_TS_IMPORT_ERR}). "
                "Run: python3 -m pip install tree-sitter tree-sitter-python tree-sitter-c tree-sitter-cpp tree-sitter-rust tree-sitter-bash"
            )

        if args.show_facts:
            for row in pending[: args.show_facts]:
                facts = analyze_component(row["raw_code"], row["language"], row["start_line"],
                                          args.collapse_over, custom_rules)
                printable = {k: v for k, v in facts.items() if k not in ("code_words", "numbered_code")}
                print(f"=== {row['file_path']} :: {row['qualified_name']} ===")
                print(json.dumps(printable, indent=2, default=list))
            return

        if args.provider == "ollama":
            ollama_host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
            if not ollama_host.startswith("http"):
                ollama_host = "http://" + ollama_host
            base_url = args.base_url.strip() or f"{ollama_host}/v1/chat/completions"
            model = resolved_model
            api_key = args.api_key.strip() or "ollama"
        else:
            base_url = args.base_url.strip() or OPENROUTER_URL
            model = resolved_model
            api_key = args.api_key.strip() or os.environ.get("OPENROUTER_API_KEY", "").strip() or DEFAULT_OPENROUTER_API_KEY
            if not api_key and not args.base_url.strip():
                raise SystemExit("Error: Set OPENROUTER_API_KEY env var, pass --api-key, or use --provider ollama.")
        total = len(pending)
        judge_note = f" | judge: {args.judge_model}" if args.judge_model else ""
        budget_note = f" | time budget: {(deadline - time.time()) / 60.0:.1f}m" if deadline is not None else ""
        print(f"[Stage 2] Provider: {args.provider} ({model}){judge_note} | verifier v{VERIFIER_VERSION} "
              f"| Pending: {total}{budget_note}")

        completed = reused = failed = 0
        consecutive_net_errors = 0
        stopped_by_deadline = False
        remaining_after_stop = 0
        reject_reasons: dict[str, int] = defaultdict(int)
        system_msg = "Return strictly valid JSON matching the requested schema. Never invent code facts."

        for idx, row in enumerate(pending, start=1):
            if deadline is not None and time.time() >= deadline:
                stopped_by_deadline = True
                remaining_after_stop = total - idx + 1
                break

            meta = dict(row)
            label = f"{meta['file_path']} :: {meta['qualified_name']}"

            if reuse_cached(conn, meta):
                reused += 1
                completed += 1
                print(f"[{idx}/{total}] REUSED verified card (identical code): {label}")
                continue

            try:
                facts = analyze_component(meta["raw_code"], meta["language"], meta["start_line"],
                                          args.collapse_over, custom_rules)
            except Exception as exc:  # parser failure is recorded, never fatal
                failed += 1
                reject_reasons["parse failure"] += 1
                save_failure(conn, meta, model, f"parse failure: {exc}")
                print(f"[{idx}/{total}] REJECTED (parse failed: {exc}): {label}")
                continue

            if facts["prompt_line_count"] > args.max_prompt_lines:
                failed += 1
                reject_reasons["too large"] += 1
                save_failure(
                    conn, meta, model,
                    f"too large: {facts['prompt_line_count']} > {args.max_prompt_lines}",
                )
                print(f"[{idx}/{total}] SKIPPED (prompt {facts['prompt_line_count']} lines > "
                      f"--max-prompt-lines {args.max_prompt_lines}): {label}")
                continue

            prompt = build_prompt(meta, facts, args.max_anchor_lines_per_step)
            feedback, last_err, success = "", "", False
            permanent_failure = False

            for attempt in range(1, args.max_attempts + 1):
                if deadline is not None and time.time() >= deadline:
                    stopped_by_deadline = True
                    remaining_after_stop = total - idx + 1
                    break
                base_timeout = max(20.0, float(args.request_timeout))
                req_timeout = min(base_timeout, max(20.0, deadline - time.time())) if deadline is not None else base_timeout
                try:
                    note = (f"\n\nYOUR PREVIOUS ANSWER WAS REJECTED BY THE DETERMINISTIC CHECKER. Fix ALL of these:\n"
                            f"{feedback}") if feedback else ""
                    raw_card = call_openrouter_json(
                        prompt + note, model, api_key, system_msg,
                        base_url=base_url, timeout=req_timeout,
                    )
                    consecutive_net_errors = 0
                    clean, report = verify_card(raw_card, facts, meta["qualified_name"], meta["file_path"],
                                                args.max_anchor_lines_per_step)
                    if args.judge_model:
                        judge_timeout = min(base_timeout, max(20.0, deadline - time.time())) if deadline is not None else base_timeout
                        judge = ask_judge(
                            meta, facts, clean, args.judge_model, api_key,
                            base_url=base_url, timeout=judge_timeout,
                        )
                        report["judge"] = judge
                        if judge["verdict"] == "fail":
                            raise CardRejected([f"reviewer: L{i['start_line']}-L{i['end_line']} {i['problem']}"
                                                for i in judge["issues"][:6]])
                    report["attempts"] = attempt
                    save_profile(conn, meta, clean, facts["call_names"], facts["effects"], report, model, provider=args.provider)
                    completed += 1
                    success = True
                    effects = ",".join(facts["effect_categories"]) or "pure"
                    print(f"[{idx}/{total}] VERIFIED (attempt {attempt}, effects: {effects}): {label} "
                          f"(L{facts['start_line']}-{facts['end_line']})")
                    break
                except CardRejected as exc:
                    feedback = "\n".join(f"- {e}" for e in exc.errors)
                    last_err = f"checker: {exc.errors[0][:140]}"
                    permanent_failure = True
                    print(f"    attempt {attempt} rejected: {'; '.join(e[:110] for e in exc.errors[:3])}")
                    time.sleep(1.0)
                except urllib.error.HTTPError as exc:
                    body = exc.read().decode("utf-8", errors="replace")[:200]
                    last_err = f"HTTP {exc.code}: {body}"
                    permanent_failure = False
                    print(f"    attempt {attempt} failed: {last_err}")
                    time.sleep(8.0 * attempt if exc.code == 429 else 2.0)
                except (urllib.error.URLError, TimeoutError) as exc:
                    last_err = f"network error: {exc}"
                    permanent_failure = False
                    consecutive_net_errors += 1
                    print(f"    attempt {attempt} timed out/network error ({consecutive_net_errors}): {exc}")
                    if args.stall_cmd and consecutive_net_errors >= max(1, args.stall_threshold):
                        print(f"    [watchdog] {consecutive_net_errors} consecutive timeouts — running: {args.stall_cmd}")
                        try:
                            subprocess.run(args.stall_cmd, shell=True, check=False, timeout=120)
                        except Exception as wexc:
                            print(f"    [watchdog] stall command failed: {wexc}")
                        consecutive_net_errors = 0
                    time.sleep(2.0)
                except (ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                    feedback = f"- your output was not valid JSON for the schema ({exc})"
                    last_err = f"bad JSON: {exc}"
                    permanent_failure = True
                    time.sleep(1.0)
                finally:
                    if args.delay > 0:
                        time.sleep(args.delay)

            if stopped_by_deadline and not success:
                break

            if not success:
                failed += 1
                reject_reasons[last_err.split(":")[0] or "unknown"] += 1
                if permanent_failure and last_err:
                    save_failure(conn, meta, model, last_err)
                print(f"[{idx}/{total}] REJECTED ({last_err}): {label}")

        if stopped_by_deadline:
            elapsed_m = (time.time() - run_start) / 60.0
            print(f"[Stage 2] Time budget reached cleanly after {elapsed_m:.1f}m "
                  f"— saving DB with {remaining_after_stop} pending component(s) for next resume run.")

        if not args.no_propagate:
            n = propagate_effects(conn)
            print(f"[Stage 2] Transitive side effects propagated across {n} verified components")
        reasons = ", ".join(f"{k}: {v}" for k, v in sorted(reject_reasons.items())) or "none"
        print(f"[Receipt] Verified: {completed} (reused: {reused}) | Rejected: {failed} ({reasons})")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
