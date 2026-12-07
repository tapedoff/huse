"""Stage 3: Cross-repo Map Generator, Capability Searcher, and Dependency Bundler.

Reads one or more Stage 1 + Stage 2 SQLite inventories and provides three commands:
  1. map    - Generate a Markdown (SYSTEM_MAP.md) or interactive HTML (CODEBASE_MAP.html) map.
  2. search - Search across one or more repo SQLite DBs for functions/classes matching a goal
              (local ranked search, with optional --llm OpenRouter synthesis).
  3. bundle - Trace a component's parent and static call dependencies so you know what to bring
              along when reusing it.
"""

import argparse
import array
import hashlib
import html
import json
import math
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_OPENROUTER_API_KEY = ""

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "get", "have", "how", "i", "if", "in", "into", "is", "it",
    "like", "make", "me", "my", "of", "on", "or", "our", "so", "some", "something",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "to", "up", "use", "using", "want", "we", "what", "when", "where", "which",
    "with", "would", "you", "your",
})


def _repo_label(db_path: Path) -> str:
    return db_path.stem


def _safe_json_loads(raw: str | None, default):
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def _has_profiles_table(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='component_profiles'"
    ).fetchone()
    return row is not None


def load_components(db_path: Path) -> list[dict]:
    """Load components joined with Stage 2 profiles (if present)."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        has_profiles = _has_profiles_table(conn)
        if has_profiles:
            pcols = {r[1] for r in conn.execute("PRAGMA table_info(component_profiles)").fetchall()}
            local_fx_expr = "p.local_effects_json" if "local_effects_json" in pcols else "NULL"
            trans_fx_expr = "p.transitive_effects_json" if "transitive_effects_json" in pcols else "NULL"
            rows = conn.execute(
                f"""
                SELECT
                    c.id, c.name, c.qualified_name, c.scope, c.parent_id, c.parent_link,
                    c.type, c.language, c.file_path, c.start_line, c.end_line,
                    c.sha256, c.tainted, c.raw_code,
                    p.what_it_is, p.system_role, p.inputs_json, p.outputs_json,
                    p.behavior_steps_json, p.static_calls_json, p.side_effects,
                    {local_fx_expr} AS local_effects_json,
                    {trans_fx_expr} AS transitive_effects_json
                FROM components c
                LEFT JOIN component_profiles p ON c.id = p.component_id
                ORDER BY c.file_path, c.start_line
                """
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT
                    c.id, c.name, c.qualified_name, c.scope, c.parent_id, c.parent_link,
                    c.type, c.language, c.file_path, c.start_line, c.end_line,
                    c.sha256, c.tainted, c.raw_code,
                    NULL AS what_it_is, NULL AS system_role, NULL AS inputs_json,
                    NULL AS outputs_json, NULL AS behavior_steps_json,
                    NULL AS static_calls_json, NULL AS side_effects,
                    NULL AS local_effects_json, NULL AS transitive_effects_json
                FROM components c
                ORDER BY c.file_path, c.start_line
                """
            ).fetchall()
    finally:
        conn.close()

    repo = _repo_label(db_path)
    items = []
    for r in rows:
        local_fx = _safe_json_loads(r["local_effects_json"], [])
        trans_fx = _safe_json_loads(r["transitive_effects_json"], {})
        if isinstance(trans_fx, dict) and "all" in trans_fx:
            effect_cats = set(trans_fx.get("all") or [])
            truly_pure = bool(trans_fx.get("truly_pure", not effect_cats))
        else:
            effect_cats = {
                e["category"] for e in local_fx if isinstance(e, dict) and e.get("category")
            }
            truly_pure = bool(r["what_it_is"]) and not effect_cats
        items.append({
            "repo": repo,
            "db_path": str(db_path),
            "id": r["id"],
            "name": r["name"],
            "qualified_name": r["qualified_name"],
            "scope": r["scope"],
            "parent_id": r["parent_id"],
            "parent_link": r["parent_link"],
            "type": r["type"],
            "language": r["language"],
            "file_path": r["file_path"],
            "start_line": r["start_line"],
            "end_line": r["end_line"],
            "sha256": r["sha256"],
            "tainted": bool(r["tainted"]),
            "raw_code": r["raw_code"],
            "what_it_is": r["what_it_is"] or "",
            "system_role": r["system_role"] or "",
            "inputs": _safe_json_loads(r["inputs_json"], []),
            "outputs": _safe_json_loads(r["outputs_json"], []),
            "behavior_steps": _safe_json_loads(r["behavior_steps_json"], []),
            "static_calls": _safe_json_loads(r["static_calls_json"], []),
            "side_effects": r["side_effects"] or "",
            "effect_categories": effect_cats,
            "truly_pure": truly_pure,
            "profiled": bool(r["what_it_is"]),
        })
    return items


# ---------------------------------------------------------------------------
# 1. MAP GENERATOR (SYSTEM_MAP.md / CODEBASE_MAP.html)
# ---------------------------------------------------------------------------

def generate_markdown_map(items: list[dict], title: str) -> str:
    by_repo_folder: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for item in items:
        folder = str(Path(item["file_path"]).parent)
        if folder == ".":
            folder = "<root>"
        by_repo_folder[item["repo"]][folder].append(item)

    profiled_count = sum(1 for i in items if i["profiled"])
    lines = [
        f"# {title}",
        "",
        f"- **Total components**: {len(items)}",
        f"- **Profiled (Stage 2)**: {profiled_count}",
        "",
    ]

    for repo, folders in sorted(by_repo_folder.items()):
        lines.append(f"## Repository: `{repo}`")
        lines.append("")
        for folder, comps in sorted(folders.items()):
            lines.append(f"### `{folder}/` ({len(comps)} components)")
            lines.append("")
            for c in comps:
                loc = f"{c['file_path']}:L{c['start_line']}-{c['end_line']}"
                summary = c["what_it_is"] or "_Not profiled yet (run Stage 2)_"
                effects = f" | **Side effects**: `{c['side_effects']}`" if c["side_effects"] else ""
                lines.append(f"- **`{c['qualified_name']}`** ({c['type']}, `{loc}`){effects}")
                lines.append(f"  - {summary}")
                if c["system_role"]:
                    lines.append(f"  - *Role*: {c['system_role']}")
                if c["static_calls"]:
                    calls_preview = ", ".join(f"`{call}`" for call in c["static_calls"][:10])
                    more = f" (+{len(c['static_calls']) - 10} more)" if len(c["static_calls"]) > 10 else ""
                    lines.append(f"  - *Calls*: {calls_preview}{more}")
            lines.append("")
    return "\n".join(lines)


def generate_html_map(items: list[dict], title: str) -> str:
    cards_html = []
    for c in items:
        searchable = " ".join([
            c["repo"],
            c["qualified_name"],
            c["file_path"],
            c["what_it_is"],
            c["system_role"],
            c["side_effects"],
            " ".join(c["static_calls"]),
        ]).lower()
        badge = (
            f"<span class='badge pure'>pure</span>"
            if c["side_effects"].lower() == "pure"
            else (
                f"<span class='badge fx'>{html.escape(c['side_effects'][:40])}</span>"
                if c["side_effects"]
                else "<span class='badge unprofiled'>unprofiled</span>"
            )
        )
        calls_str = ", ".join(html.escape(x) for x in c["static_calls"][:8])
        cards_html.append(
            f"<div class='card' data-search='{html.escape(searchable)}'>"
            f"<div class='card-head'>"
            f"<span class='repo'>{html.escape(c['repo'])}</span>"
            f"<code>{html.escape(c['qualified_name'])}</code>"
            f"{badge}"
            f"</div>"
            f"<div class='meta'>{html.escape(c['type'])} &middot; "
            f"{html.escape(c['file_path'])}:L{c['start_line']}-{c['end_line']}</div>"
            f"<p>{html.escape(c['what_it_is'] or 'Not profiled yet (run Stage 2).')}</p>"
            + (f"<p class='role'><strong>Role:</strong> {html.escape(c['system_role'])}</p>" if c["system_role"] else "")
            + (f"<p class='calls'><strong>Calls:</strong> <code>{calls_str}</code></p>" if calls_str else "")
            + "</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 1100px; padding: 0 1rem; background: #0f172a; color: #e2e8f0; }}
  h1 {{ margin-bottom: 0.25rem; }}
  .stats {{ color: #94a3b8; margin-bottom: 1.25rem; }}
  input {{ width: 100%; padding: 0.75rem 1rem; font-size: 1rem; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; margin-bottom: 1.5rem; box-sizing: border-box; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 1rem; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 1rem; }}
  .card-head {{ display: flex; flex-wrap: wrap; gap: 0.4rem; align-items: center; margin-bottom: 0.4rem; }}
  .repo {{ background: #334155; color: #cbd5e1; font-size: 0.75rem; padding: 0.15rem 0.45rem; border-radius: 4px; }}
  .badge {{ font-size: 0.75rem; padding: 0.15rem 0.45rem; border-radius: 4px; margin-left: auto; }}
  .pure {{ background: #065f46; color: #a7f3d0; }}
  .fx {{ background: #7c2d12; color: #fed7aa; }}
  .unprofiled {{ background: #475569; color: #e2e8f0; }}
  .meta {{ font-size: 0.8rem; color: #94a3b8; margin-bottom: 0.5rem; }}
  .role, .calls {{ font-size: 0.85rem; color: #cbd5e1; margin: 0.35rem 0 0; }}
  code {{ color: #38bdf8; word-break: break-word; }}
</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="stats">{len(items)} components ({sum(1 for i in items if i['profiled'])} profiled)</div>
  <input id="q" type="search" placeholder="Filter by capability, function name, file path, side effect, or call...">
  <div class="grid" id="grid">
    {"".join(cards_html)}
  </div>
  <script>
    const q = document.getElementById('q');
    const cards = Array.from(document.querySelectorAll('.card'));
    q.addEventListener('input', () => {{
      const terms = q.value.toLowerCase().trim().split(/\\s+/).filter(Boolean);
      for (const card of cards) {{
        const hay = card.dataset.search;
        card.style.display = terms.every(t => hay.includes(t)) ? '' : 'none';
      }}
    }});
  </script>
</body>
</html>
"""


def cmd_map(args: argparse.Namespace) -> None:
    items = []
    for db in args.db_paths:
        items.extend(load_components(Path(db)))

    out_path = Path(args.output)
    title = args.title or f"Codebase Map ({', '.join(_repo_label(Path(p)) for p in args.db_paths)})"
    if out_path.suffix.lower() == ".html":
        content = generate_html_map(items, title)
    else:
        content = generate_markdown_map(items, title)

    out_path.write_text(content, encoding="utf-8")
    print(f"[Stage 3] Wrote {len(items)} components to {out_path.resolve()}")


# ---------------------------------------------------------------------------
# 2. MULTI-REPO CAPABILITY SEARCH
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    expanded = []
    for tok in tokens:
        if tok not in STOPWORDS and len(tok) > 1:
            expanded.append(tok)
    return expanded


def _query_terms(query: str) -> list[str]:
    # Split camelCase/snake_case as well as plain English words.
    split_camel = re.sub(r"([a-z])([A-Z])", r"\1 \2", query)
    return _tokenize(split_camel)


def _flatten_io(entries: list) -> str:
    parts = []
    for e in entries or []:
        if isinstance(e, dict):
            name = str(e.get("name", "")).strip()
            meaning = str(e.get("meaning", "")).strip()
            parts.append(f"{name}: {meaning}" if name and meaning else (name or meaning))
        else:
            s = str(e).strip()
            if s:
                parts.append(s)
    return " ".join(parts)


def _is_test_file(file_path: str) -> bool:
    p = Path(file_path)
    return any(part in ("tests", "test", "__tests__") for part in p.parts) or p.name.startswith("test_")


def _parse_csv_set(raw: str) -> set[str]:
    return {x.strip().lower() for x in (raw or "").split(",") if x.strip()}


def _ast_pattern_matches(raw_code: str, language: str, pattern: str) -> bool:
    try:
        from ast_grep_py import SgRoot
    except ImportError as exc:
        raise SystemExit("Error: --ast-pattern requires ast-grep-py: pip install ast-grep-py") from exc
    if not raw_code:
        return False
    lang_map = {"python": "python", "c": "c", "cpp": "cpp", "rust": "rust", "bash": "bash"}
    sg_lang = lang_map.get((language or "").lower())
    if not sg_lang:
        return False
    try:
        return SgRoot(raw_code, sg_lang).root().find(pattern=pattern) is not None
    except Exception:
        return False


def _filter_by_actions(items: list[dict], args: argparse.Namespace) -> list[dict]:
    """Deterministic AST/effect action filter (never fooled by comments)."""
    pure_only = getattr(args, "pure_only", False)
    req_fx = _parse_csv_set(getattr(args, "require_effect", ""))
    exc_fx = _parse_csv_set(getattr(args, "exclude_effect", ""))
    ast_pat = (getattr(args, "ast_pattern", "") or "").strip()

    if not (pure_only or req_fx or exc_fx or ast_pat):
        return items

    out = []
    for item in items:
        cats = item.get("effect_categories") or set()
        if pure_only and not (item["profiled"] and item.get("truly_pure", False)):
            continue
        if req_fx and not (item["profiled"] and req_fx.issubset(cats)):
            continue
        if exc_fx and (exc_fx & cats):
            continue
        if ast_pat and not _ast_pattern_matches(item.get("raw_code", ""), item.get("language", ""), ast_pat):
            continue
        out.append(item)
    return out


def _score_component(item: dict, terms: list[str], idf: dict[str, float]) -> tuple[float, list[str]]:
    fields = {
        "name": (f"{item['qualified_name']} {item['file_path']}", 2.5),
        "summary": (f"{item['what_it_is']} {item['system_role']}", 2.2),
        "io": (f"{_flatten_io(item['inputs'])} {_flatten_io(item['outputs'])}", 1.5),
        "steps": (" ".join(str(s.get("step", "")) for s in item["behavior_steps"]), 1.2),
        "calls": (" ".join(item["static_calls"]) + " " + item["side_effects"], 1.0),
    }

    score = 0.0
    matched_terms = set()
    for term in terms:
        term_weight = idf.get(term, 1.0)
        best_field = 0.0
        for text, boost in fields.values():
            low = text.lower()
            if term in low:
                # Exact word match gets a bonus over substring match.
                is_word = bool(re.search(rf"\b{re.escape(term)}\b", low))
                best_field = max(best_field, boost * (1.4 if is_word else 0.8))
        if best_field > 0:
            matched_terms.add(term)
            score += best_field * term_weight

    if item["profiled"] and score > 0:
        score *= 1.15
    return score, sorted(matched_terms)


def rank_components(
    items: list[dict],
    query: str,
    only_profiled: bool = False,
    include_tests: bool = False,
) -> list[tuple[float, list[str], dict]]:
    pool = [
        i for i in items
        if (not only_profiled or i["profiled"])
        and (include_tests or not _is_test_file(i["file_path"]))
    ]
    terms = _query_terms(query)
    if not terms or not pool:
        return []

    n_docs = len(pool)
    df = defaultdict(int)
    for item in pool:
        blob = " ".join([
            item["qualified_name"],
            item["file_path"],
            item["what_it_is"],
            item["system_role"],
            _flatten_io(item["inputs"]),
            _flatten_io(item["outputs"]),
            " ".join(str(s.get("step", "")) for s in item["behavior_steps"]),
            " ".join(item["static_calls"]),
        ]).lower()
        for term in set(terms):
            if term in blob:
                df[term] += 1

    idf = {term: math.log((n_docs + 1) / (df[term] + 1)) + 1.0 for term in set(terms)}

    scored = []
    for item in pool:
        score, matched = _score_component(item, terms, idf)
        if score > 0:
            scored.append((score, matched, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


# ---------------------------------------------------------------------------
# 2B. VECTOR EMBEDDINGS + HYBRID SEARCH + ANTI-BAD-MATCH GUARDRAILS
# ---------------------------------------------------------------------------

OPENROUTER_EMBED_URL = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_OLLAMA_EMBED_MODEL = "nomic-embed-text"
DEFAULT_OPENROUTER_EMBED_MODEL = "openai/text-embedding-3-small"


def _init_embeddings_table(conn: sqlite3.Connection) -> None:
    cols = {r[1]: (r[2] or "").upper() for r in conn.execute("PRAGMA table_info(component_embeddings)").fetchall()}
    if cols and cols.get("component_id") != "TEXT":
        # Earlier schema mistakenly used INTEGER PRIMARY KEY, which rejects TEXT component IDs.
        conn.execute("DROP TABLE component_embeddings")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS component_embeddings (
            component_id TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            text_hash TEXT NOT NULL,
            dim INTEGER NOT NULL,
            vector BLOB NOT NULL,
            updated_at INTEGER NOT NULL
        )
        """
    )
    conn.commit()


def _pack_vector(vec: list[float]) -> bytes:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        vec = [x / norm for x in vec]
    return array.array("f", vec).tobytes()


def _unpack_vector(blob: bytes) -> array.array:
    arr = array.array("f")
    arr.frombytes(blob)
    return arr


def _dot(a: array.array, b: array.array) -> float:
    return sum(x * y for x, y in zip(a, b))


def _build_embed_text(item: dict) -> str:
    header = f"{item['repo']} | {item['file_path']} :: {item['qualified_name']} ({item['type']})"
    if item["profiled"]:
        steps = "; ".join(str(s.get("step", "")).strip() for s in item["behavior_steps"][:12])
        parts = [
            header,
            f"What it is: {item['what_it_is']}",
            f"Role: {item['system_role']}" if item["system_role"] else "",
            f"Inputs: {_flatten_io(item['inputs'])}" if item["inputs"] else "",
            f"Outputs: {_flatten_io(item['outputs'])}" if item["outputs"] else "",
            f"Steps: {steps}" if steps else "",
            f"Side effects: {item['side_effects']}" if item["side_effects"] else "",
        ]
        return "\n".join(p for p in parts if p)[:1600]
    snippet = (item.get("raw_code") or "")[:1000]
    return f"{header}\n{snippet}"


def _resolve_embed_config(args: argparse.Namespace) -> tuple[str, str, str, str]:
    provider = getattr(args, "embed_provider", "") or getattr(args, "provider", "ollama")
    if provider == "ollama":
        ollama_host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        if not ollama_host.startswith("http"):
            ollama_host = "http://" + ollama_host
        base_url = (getattr(args, "embed_base_url", "") or getattr(args, "base_url", "")).strip()
        if not base_url:
            base_url = f"{ollama_host}/v1/embeddings"
        model = (getattr(args, "embed_model", "") or getattr(args, "model", "")).strip() or DEFAULT_OLLAMA_EMBED_MODEL
        api_key = (getattr(args, "api_key", "") or "").strip() or "ollama"
        return provider, base_url, model, api_key
    base_url = (getattr(args, "embed_base_url", "") or getattr(args, "base_url", "")).strip() or OPENROUTER_EMBED_URL
    model = (getattr(args, "embed_model", "") or getattr(args, "model", "")).strip() or DEFAULT_OPENROUTER_EMBED_MODEL
    api_key = (getattr(args, "api_key", "") or "").strip() or os.environ.get("OPENROUTER_API_KEY", "").strip()
    return provider, base_url, model, api_key


def _fetch_embeddings(texts: list[str], model: str, api_key: str, base_url: str) -> list[list[float]]:
    """Fetch embeddings via OpenAI-compatible /v1/embeddings (with Ollama /api/embeddings & 400 fallback)."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {"model": model, "input": texts}
    req = urllib.request.Request(base_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        data = sorted(body["data"], key=lambda x: x.get("index", 0))
        return [d["embedding"] for d in data]
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and len(texts) > 1:
            # Retry one-by-one so one oversized text doesn't break the whole batch.
            return [_fetch_embeddings([t], model, api_key, base_url)[0] for t in texts]
        if exc.code == 400 and len(texts) == 1 and len(texts[0]) > 400:
            # Shrink text if it still exceeds the embedding model's context window.
            return _fetch_embeddings([texts[0][: len(texts[0]) // 2]], model, api_key, base_url)
        if exc.code == 404 and "/v1/embeddings" in base_url:
            # Older Ollama versions expose /api/embeddings (single prompt per request).
            legacy_url = base_url.replace("/v1/embeddings", "/api/embeddings")
            out = []
            for t in texts:
                lreq = urllib.request.Request(
                    legacy_url,
                    data=json.dumps({"model": model, "prompt": t}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(lreq, timeout=180) as lresp:
                    lbody = json.loads(lresp.read().decode("utf-8"))
                out.append(lbody["embedding"])
            return out
        raise


def load_embeddings(db_path: Path, model: str = "") -> dict[str, tuple[str, array.array]]:
    conn = sqlite3.connect(str(db_path))
    try:
        has = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='component_embeddings'"
        ).fetchone()
        if not has:
            return {}
        if model:
            rows = conn.execute(
                "SELECT component_id, model, vector FROM component_embeddings WHERE model = ?",
                (model,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT component_id, model, vector FROM component_embeddings").fetchall()
        return {r[0]: (r[1], _unpack_vector(r[2])) for r in rows}
    finally:
        conn.close()


def cmd_embed(args: argparse.Namespace) -> None:
    provider, base_url, model, api_key = _resolve_embed_config(args)
    if provider == "openrouter" and not api_key:
        raise SystemExit("Error: Set OPENROUTER_API_KEY or pass --api-key (or use --provider ollama).")

    for db in args.db_paths:
        db_path = Path(db)
        items = load_components(db_path)
        if args.profiled_only:
            items = [i for i in items if i["profiled"]]
        if not args.include_tests:
            items = [i for i in items if not _is_test_file(i["file_path"])]

        conn = sqlite3.connect(str(db_path))
        try:
            _init_embeddings_table(conn)
            existing = {
                r[0]: (r[1], r[2])
                for r in conn.execute("SELECT component_id, model, text_hash FROM component_embeddings").fetchall()
            }
            todo: list[tuple[str, str, str]] = []
            for item in items:
                text = _build_embed_text(item)
                th = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
                prev = existing.get(item["id"])
                if prev == (model, th):
                    continue
                todo.append((item["id"], text, th))

            print(f"[Stage 3 embed] {db_path.name}: {len(todo)} to embed "
                  f"({len(items) - len(todo)} already up-to-date) | {provider} ({model})")
            bs = max(1, args.batch_size)
            done = 0
            for start in range(0, len(todo), bs):
                batch = todo[start : start + bs]
                vecs = _fetch_embeddings([b[1] for b in batch], model, api_key, base_url)
                now = int(time.time())
                for (cid, _, th), vec in zip(batch, vecs):
                    conn.execute(
                        """
                        INSERT INTO component_embeddings (component_id, model, text_hash, dim, vector, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(component_id) DO UPDATE SET
                            model=excluded.model, text_hash=excluded.text_hash,
                            dim=excluded.dim, vector=excluded.vector, updated_at=excluded.updated_at
                        """,
                        (cid, model, th, len(vec), _pack_vector(vec), now),
                    )
                conn.commit()
                done += len(batch)
                if done % (bs * 5) == 0 or done == len(todo):
                    print(f"  [{done}/{len(todo)}] embedded in {db_path.name}")
        finally:
            conn.close()


def _rerank_with_llm(
    query: str,
    candidates: list[dict],
    model: str,
    api_key: str,
    base_url: str,
    min_grade: int = 2,
) -> list[tuple[int, str, dict]]:
    """Strict LLM relevance gate (0=unrelated, 1=loose, 2=partial, 3=direct). Drops < min_grade."""
    compact = []
    for idx, c in enumerate(candidates):
        compact.append({
            "idx": idx,
            "repo": c["repo"],
            "qualified_name": c["qualified_name"],
            "file_path": c["file_path"],
            "what_it_is": c["what_it_is"] or "(unprofiled)",
            "system_role": c["system_role"],
            "side_effects": c["side_effects"],
        })
    prompt = (
        f"QUERY:\n{query}\n\n"
        f"CANDIDATES:\n{json.dumps(compact, indent=2)}\n\n"
        "Grade EVERY candidate strictly on whether it actually helps solve the QUERY:\n"
        "  3 = direct match (clearly implements what the query asks for)\n"
        "  2 = useful partial building block for the query\n"
        "  1 = only loosely related / wrong abstraction / boilerplate\n"
        "  0 = unrelated\n"
        "Be strict: if none truly fit, give 0 or 1.\n"
        'Return ONLY JSON: {"grades": [{"idx": 0, "grade": 0, "reason": "short 1-line reason"}]}'
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": "Return strictly valid JSON. Be skeptical and reject weak matches."},
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(base_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw = re.sub(r"<think>.*?</think>", "", body["choices"][0]["message"]["content"], flags=re.DOTALL).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    data = json.loads(raw)
    kept: list[tuple[int, str, dict]] = []
    for g in data.get("grades", []):
        idx = int(g.get("idx", -1))
        grade = int(g.get("grade", 0))
        reason = str(g.get("reason", "")).strip()
        if 0 <= idx < len(candidates) and grade >= min_grade:
            kept.append((grade, reason, candidates[idx]))
    kept.sort(key=lambda x: x[0], reverse=True)
    return kept


def rank_components_hybrid(
    items: list[dict],
    db_paths: list[str],
    query: str,
    args: argparse.Namespace,
) -> list[tuple[float, list[str], dict]]:
    """Hybrid keyword + vector search with anti-bad-match guardrails:
      1. Excludes tests/mocks by default (--include-tests to opt in).
      2. Fuses keyword + cosine similarity via Reciprocal Rank Fusion (RRF).
      3. Drops weak semantic hits below --min-sim and trailing drop-off > --max-drop.
      4. Optionally runs --rerank LLM gate to reject false positives.
    """
    only_profiled = getattr(args, "profiled_only", False)
    include_tests = getattr(args, "include_tests", False)
    action_filtered = _filter_by_actions(items, args)
    kw_ranked = rank_components(action_filtered, query, only_profiled=only_profiled, include_tests=include_tests)

    if not getattr(args, "semantic", False):
        return kw_ranked

    _, embed_url, embed_model, embed_key = _resolve_embed_config(args)
    # Load stored embeddings keyed by (db_path_str, component_id).
    vecs: dict[tuple[str, int], array.array] = {}
    for db in db_paths:
        db_str = str(Path(db))
        loaded = load_embeddings(Path(db), model=embed_model)
        for cid, (_, arr) in loaded.items():
            vecs[(db_str, cid)] = arr

    if not vecs:
        print(f"[Stage 3] Warning: No embeddings found for model '{embed_model}'. "
              f"Run `stage3_explorer.py embed` first. Falling back to keyword search.")
        return kw_ranked

    q_vec = _unpack_vector(_pack_vector(_fetch_embeddings([query], embed_model, embed_key, embed_url)[0]))
    pool = [
        i for i in action_filtered
        if (not only_profiled or i["profiled"])
        and (include_tests or not _is_test_file(i["file_path"]))
    ]

    vec_scored: list[tuple[float, dict]] = []
    for item in pool:
        v = vecs.get((item["db_path"], item["id"]))
        if v is not None and len(v) == len(q_vec):
            vec_scored.append((_dot(q_vec, v), item))
    vec_scored.sort(key=lambda x: x[0], reverse=True)

    if not vec_scored:
        return kw_ranked

    min_sim = getattr(args, "min_sim", 0.38)
    max_drop = getattr(args, "max_drop", 0.15)
    top_sim = vec_scored[0][0]
    sim_by_key = {(c["db_path"], c["id"]): sim for sim, c in vec_scored}
    kw_matched_by_key = {(c["db_path"], c["id"]): matched for _, matched, c in kw_ranked}

    # Build RRF scores over top-60 vector + top-60 keyword candidates.
    rrf_k = 60.0
    rrf: dict[tuple[str, int], float] = defaultdict(float)
    item_by_key: dict[tuple[str, int], dict] = {}
    for r, (sim, c) in enumerate(vec_scored[:60], start=1):
        key = (c["db_path"], c["id"])
        item_by_key[key] = c
        rrf[key] += 1.0 / (rrf_k + r)
    for r, (_, _, c) in enumerate(kw_ranked[:60], start=1):
        key = (c["db_path"], c["id"])
        item_by_key[key] = c
        rrf[key] += 1.0 / (rrf_k + r)

    # Anti-bad-match guardrails: hard floor + relative drop-off from top hit.
    filtered: list[tuple[float, list[str], dict]] = []
    for key, rrf_score in sorted(rrf.items(), key=lambda x: x[1], reverse=True):
        sim = sim_by_key.get(key, -1.0)
        matched = kw_matched_by_key.get(key, [])
        # Keep only if cosine passes floor & drop-off, OR has >=2 exact keyword hits.
        passes_vec = sim >= min_sim and (top_sim - sim) <= max_drop
        passes_kw = len(matched) >= 2
        if not (passes_vec or passes_kw):
            continue
        tags = ([f"sim={sim:.2f}"] if sim >= 0 else []) + matched
        filtered.append((rrf_score, tags, item_by_key[key]))

    if getattr(args, "rerank", False) and filtered:
        base_url, llm_model, api_key = _resolve_llm_config(args)
        cands = [c for _, _, c in filtered[:15]]
        try:
            kept = _rerank_with_llm(query, cands, llm_model, api_key, base_url=base_url)
            return [(float(grade), [f"rerank={grade}/3", reason], c) for grade, reason, c in kept]
        except Exception as exc:
            print(f"[Stage 3] Rerank failed ({exc}); returning hybrid-filtered matches.")

    return filtered


def _resolve_llm_config(args: argparse.Namespace) -> tuple[str, str, str]:
    if args.provider == "ollama":
        ollama_host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        if not ollama_host.startswith("http"):
            ollama_host = "http://" + ollama_host
        base_url = args.base_url.strip() or f"{ollama_host}/v1/chat/completions"
        model = args.model.strip() or "nemotron-3-super"
        api_key = args.api_key.strip() or "ollama"
        return base_url, model, api_key
    base_url = args.base_url.strip() or OPENROUTER_URL
    model = args.model.strip() or DEFAULT_MODEL
    api_key = args.api_key.strip() or os.environ.get("OPENROUTER_API_KEY", "").strip() or DEFAULT_OPENROUTER_API_KEY
    return base_url, model, api_key


def _ask_openrouter_synthesis(query: str, candidates: list[dict], model: str, api_key: str, base_url: str = OPENROUTER_URL) -> str:
    compact = []
    for idx, c in enumerate(candidates, start=1):
        compact.append({
            "rank": idx,
            "repo": c["repo"],
            "id": c["id"],
            "qualified_name": c["qualified_name"],
            "file_path": f"{c['file_path']}:L{c['start_line']}-{c['end_line']}",
            "what_it_is": c["what_it_is"],
            "system_role": c["system_role"],
            "inputs": c["inputs"],
            "outputs": c["outputs"],
            "side_effects": c["side_effects"],
            "static_calls": c["static_calls"][:15],
        })

    prompt = (
        f"USER GOAL:\n{query}\n\n"
        f"CANDIDATE COMPONENTS FROM INDEXED REPOSITORIES:\n{json.dumps(compact, indent=2)}\n\n"
        "Using ONLY the candidate components above, explain:\n"
        "1. Which components are the best building blocks for the user's goal (cite repo, qualified_name, and file:lines).\n"
        "2. What each selected component gives you and what dependencies/side effects you must account for.\n"
        "3. Any clear gaps that the indexed components do NOT cover."
    )

    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": "You are a precise software architect. Cite only the provided candidate components.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"].strip()
    return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()


def cmd_search(args: argparse.Namespace) -> None:
    items = []
    for db in args.db_paths:
        items.extend(load_components(Path(db)))

    ranked = rank_components_hybrid(items, args.db_paths, args.query, args)
    top = ranked[: args.top_k]

    if not top:
        print(f"[GAP] No strong matching components found for: {args.query!r}")
        if not args.profiled_only:
            unprofiled = sum(1 for i in items if not i["profiled"])
            if unprofiled:
                print(f"Tip: {unprofiled} components in the DB(s) are not profiled by Stage 2 yet.")
        return

    print(f"[Stage 3] Query: {args.query!r} | Matches shown: {len(top)} / {len(ranked)}")
    print("-" * 80)
    for idx, (score, matched, c) in enumerate(top, start=1):
        status = "profiled" if c["profiled"] else "unprofiled"
        print(
            f"{idx}. [{c['repo']}] {c['qualified_name']} ({c['type']}, {status}) "
            f"| score={score:.2f} | matched={','.join(matched)}"
        )
        print(f"   Location: {c['file_path']}:L{c['start_line']}-{c['end_line']}")
        if c["what_it_is"]:
            print(f"   What it is: {c['what_it_is']}")
        if c["system_role"]:
            print(f"   Role: {c['system_role']}")
        if c["side_effects"]:
            print(f"   Side effects: {c['side_effects']}")
        if c["static_calls"]:
            print(f"   Calls: {', '.join(c['static_calls'][:10])}")
        print()

    if args.llm:
        base_url, model, api_key = _resolve_llm_config(args)
        print("=" * 80)
        print(f"[LLM Synthesis via {args.provider} ({model})]")
        try:
            answer = _ask_openrouter_synthesis(
                args.query, [c for _, _, c in top], model, api_key, base_url=base_url
            )
            print(answer)
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, TimeoutError) as exc:
            print(f"LLM synthesis failed: {exc}")


# ---------------------------------------------------------------------------
# 3. DEPENDENCY BUNDLER / CALL-GRAPH TRACER
# ---------------------------------------------------------------------------

def trace_dependencies(items: list[dict], target_query: str, depth: int = 2) -> dict:
    by_id = {c["id"]: c for c in items}
    by_name: dict[str, list[dict]] = defaultdict(list)
    for c in items:
        by_name[c["qualified_name"]].append(c)
        by_name[c["name"]].append(c)

    root = by_id.get(target_query)
    if root is None:
        matches = by_name.get(target_query, [])
        if not matches:
            matches = [c for c in items if target_query.lower() in c["qualified_name"].lower()]
        if not matches:
            raise SystemExit(f"Component not found: {target_query}")
        root = matches[0]

    # Ancestor chain (enclosing class/module/namespace).
    ancestors = []
    cur = root
    seen_ids = {root["id"]}
    while cur.get("parent_id") and cur["parent_id"] in by_id:
        parent = by_id[cur["parent_id"]]
        if parent["id"] in seen_ids:
            break
        seen_ids.add(parent["id"])
        ancestors.append(parent)
        cur = parent

    # BFS over static_calls that resolve to components in the same repo.
    same_repo_items = [c for c in items if c["repo"] == root["repo"]]
    repo_by_name: dict[str, list[dict]] = defaultdict(list)
    for c in same_repo_items:
        repo_by_name[c["qualified_name"]].append(c)
        repo_by_name[c["name"]].append(c)

    resolved_deps = []
    external_calls = set()
    visited = {root["id"]}
    frontier = [(root, 0)]

    while frontier:
        node, level = frontier.pop(0)
        if level >= depth:
            continue
        for call in node["static_calls"]:
            short = call.split(".")[-1]
            candidates = repo_by_name.get(call) or repo_by_name.get(short) or []
            if not candidates:
                external_calls.add(call)
                continue
            for dep in candidates:
                if dep["id"] not in visited:
                    visited.add(dep["id"])
                    resolved_deps.append((level + 1, dep))
                    frontier.append((dep, level + 1))

    return {
        "root": root,
        "ancestors": ancestors,
        "dependencies": resolved_deps,
        "external_calls": sorted(external_calls),
    }


def cmd_bundle(args: argparse.Namespace) -> None:
    items = load_components(Path(args.db_path))
    bundle = trace_dependencies(items, args.component, depth=args.depth)
    root = bundle["root"]

    print(f"[Stage 3] Dependency Bundle for: {root['qualified_name']} ({root['id']})")
    print(f"Location: {root['file_path']}:L{root['start_line']}-{root['end_line']}")
    if root["what_it_is"]:
        print(f"Summary:  {root['what_it_is']}")
    if root["side_effects"]:
        print(f"Effects:  {root['side_effects']}")

    if bundle["ancestors"]:
        print("\nEnclosing Parents:")
        for p in bundle["ancestors"]:
            print(f"  - {p['qualified_name']} ({p['type']}) @ {p['file_path']}:L{p['start_line']}-{p['end_line']}")

    print(f"\nResolved In-Repo Dependencies (depth <= {args.depth}):")
    if not bundle["dependencies"]:
        print("  (none resolved in repo)")
    else:
        for level, dep in bundle["dependencies"]:
            summary = f" — {dep['what_it_is']}" if dep["what_it_is"] else ""
            print(
                f"  [hop {level}] {dep['qualified_name']} @ "
                f"{dep['file_path']}:L{dep['start_line']}-{dep['end_line']}{summary}"
            )

    if bundle["external_calls"]:
        print("\nUnresolved / External / Built-in Calls:")
        print("  " + ", ".join(bundle["external_calls"]))


# ---------------------------------------------------------------------------
# 4. STEP-BY-STEP ENGLISH-TO-CODE PLANNER
# ---------------------------------------------------------------------------

def _decompose_goal_offline(goal: str) -> list[str]:
    parts = re.split(r"\b(?:and then|then|and|while|vs\.?|versus)\b|[,;]", goal, flags=re.IGNORECASE)
    steps = [p.strip(" .") for p in parts if len(_query_terms(p)) >= 1]
    return steps or [goal]


def _decompose_goal_llm(goal: str, model: str, api_key: str, base_url: str = OPENROUTER_URL) -> list[str]:
    prompt = (
        f"Break this engineering goal into 3 to 6 concrete, searchable software steps.\n"
        f"GOAL: {goal}\n\n"
        f'Return strictly valid JSON: {{"steps": ["step 1", "step 2", ...]}}'
    )
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return strictly valid JSON with a 'steps' list of strings."},
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw = re.sub(r"<think>.*?</think>", "", body["choices"][0]["message"]["content"], flags=re.DOTALL).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    data = json.loads(raw)
    steps = [str(s).strip() for s in data.get("steps", []) if str(s).strip()]
    return steps or _decompose_goal_offline(goal)


def cmd_plan(args: argparse.Namespace) -> None:
    items = []
    for db in args.db_paths:
        items.extend(load_components(Path(db)))

    if args.llm:
        base_url, model, api_key = _resolve_llm_config(args)
        try:
            steps = _decompose_goal_llm(args.goal, model, api_key, base_url=base_url)
        except Exception as exc:
            print(f"[Stage 3] LLM step breakdown failed ({exc}); falling back to offline split.")
            steps = _decompose_goal_offline(args.goal)
    else:
        steps = _decompose_goal_offline(args.goal)

    print(f"[Stage 3] Goal: {args.goal!r}")
    print(f"[Stage 3] Mapping {len(steps)} English step(s) across {len(args.db_paths)} repo DB(s):")
    print("=" * 80)

    for idx, step in enumerate(steps, start=1):
        print(f"\nStep {idx}: {step}")
        ranked = rank_components_hybrid(items, args.db_paths, step, args)
        top = ranked[: args.per_step]
        if not top:
            print("  [GAP] No matching component found in indexed repos — write this piece.")
            continue
        for rank, (score, matched, c) in enumerate(top, start=1):
            summary = c["what_it_is"] or "(unprofiled)"
            print(
                f"  {rank}. [{c['repo']}] {c['qualified_name']} "
                f"@ {c['file_path']}:L{c['start_line']}-{c['end_line']} "
                f"(score={score:.2f}, matched={','.join(matched)})"
            )
            print(f"     -> {summary}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 3: Map, Search across repos, Bundle dependencies, and Plan steps."
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_map = sub.add_parser("map", help="Generate SYSTEM_MAP.md or CODEBASE_MAP.html")
    p_map.add_argument("db_paths", nargs="+", help="One or more Stage 1/2 SQLite DBs")
    p_map.add_argument("-o", "--output", default="SYSTEM_MAP.md", help="Output .md or .html path")
    p_map.add_argument("--title", default="", help="Optional map title")
    p_map.set_defaults(func=cmd_map)

    p_embed = sub.add_parser("embed", help="Compute & store vector embeddings inside Stage 1/2 SQLite DBs")
    p_embed.add_argument("db_paths", nargs="+", help="One or more Stage 1/2 SQLite DBs")
    p_embed.add_argument("--provider", choices=["ollama", "openrouter"], default="ollama",
                         help="Embedding backend (default: ollama)")
    p_embed.add_argument("--base-url", default="", help="Custom /v1/embeddings URL")
    p_embed.add_argument("--model", default="", help="Embedding model (default: nomic-embed-text on Ollama)")
    p_embed.add_argument("--api-key", default="", help="API key (only required for OpenRouter)")
    p_embed.add_argument("--batch-size", type=int, default=32, help="Texts per embedding API request")
    p_embed.add_argument("--profiled-only", action="store_true", help="Only embed Stage 2 profiled items")
    p_embed.add_argument("--include-tests", action="store_true", help="Also embed test files")
    p_embed.set_defaults(func=cmd_embed)

    p_search = sub.add_parser("search", help="Search across one or more repo SQLite DBs")
    p_search.add_argument("query", help="Plain-English goal or capability to search for")
    p_search.add_argument("--dbs", dest="db_paths", nargs="+", required=True, help="SQLite DB paths")
    p_search.add_argument("--top-k", type=int, default=8, help="Number of results to show")
    p_search.add_argument("--profiled-only", action="store_true", help="Only search Stage 2 profiled items")
    p_search.add_argument("--include-tests", action="store_true", help="Include test/mock files (excluded by default)")
    p_search.add_argument("--require-effect", default="",
                          help="Comma-separated AST effect categories required (e.g. network,file_io)")
    p_search.add_argument("--exclude-effect", default="",
                          help="Comma-separated AST effect categories to block (e.g. file_io,subprocess)")
    p_search.add_argument("--pure-only", action="store_true",
                          help="Only keep components verified as truly pure (no local/transitive side effects)")
    p_search.add_argument("--ast-pattern", default="",
                          help="Structural ast-grep pattern the real code must match (ignores comments)")
    p_search.add_argument("--semantic", action="store_true", help="Use hybrid vector + keyword search")
    p_search.add_argument("--embed-provider", choices=["ollama", "openrouter"], default="ollama",
                          help="Embedding backend for --semantic (default: ollama)")
    p_search.add_argument("--embed-base-url", default="", help="Custom /v1/embeddings URL")
    p_search.add_argument("--embed-model", default="", help="Embedding model ID")
    p_search.add_argument("--min-sim", type=float, default=0.38,
                          help="Minimum cosine similarity floor to block bad matches (default: 0.38)")
    p_search.add_argument("--max-drop", type=float, default=0.15,
                          help="Max similarity drop below the top hit before cutting off (default: 0.15)")
    p_search.add_argument("--rerank", action="store_true",
                          help="Strict LLM 0-3 relevance gate on top candidates (drops < 2)")
    p_search.add_argument("--llm", action="store_true", help="Synthesize top matches via LLM")
    p_search.add_argument("--provider", choices=["openrouter", "ollama"], default="openrouter", help="LLM backend")
    p_search.add_argument("--base-url", default="", help="Custom OpenAI-compatible chat/completions URL")
    p_search.add_argument("--model", default="", help="Model ID for --llm / --rerank")
    p_search.add_argument("--api-key", default="", help="Optional API key override")
    p_search.set_defaults(func=cmd_search)

    p_bundle = sub.add_parser("bundle", help="Trace parents and in-repo call dependencies")
    p_bundle.add_argument("db_path", help="SQLite DB path")
    p_bundle.add_argument("component", help="Component ID, qualified_name, or substring")
    p_bundle.add_argument("--depth", type=int, default=2, help="Call-graph hop depth (default: 2)")
    p_bundle.set_defaults(func=cmd_bundle)

    p_plan = sub.add_parser("plan", help="Break an English goal into steps and match each to code")
    p_plan.add_argument("goal", help="Plain-English goal")
    p_plan.add_argument("--dbs", dest="db_paths", nargs="+", required=True, help="SQLite DB paths")
    p_plan.add_argument("--per-step", type=int, default=3, help="Max code matches per step")
    p_plan.add_argument("--profiled-only", action="store_true", help="Only search Stage 2 profiled items")
    p_plan.add_argument("--include-tests", action="store_true", help="Include test/mock files (excluded by default)")
    p_plan.add_argument("--require-effect", default="",
                        help="Comma-separated AST effect categories required (e.g. network,file_io)")
    p_plan.add_argument("--exclude-effect", default="",
                        help="Comma-separated AST effect categories to block (e.g. file_io,subprocess)")
    p_plan.add_argument("--pure-only", action="store_true",
                        help="Only keep components verified as truly pure (no local/transitive side effects)")
    p_plan.add_argument("--ast-pattern", default="",
                        help="Structural ast-grep pattern the real code must match (ignores comments)")
    p_plan.add_argument("--semantic", action="store_true", help="Use hybrid vector + keyword search")
    p_plan.add_argument("--embed-provider", choices=["ollama", "openrouter"], default="ollama",
                          help="Embedding backend for --semantic (default: ollama)")
    p_plan.add_argument("--embed-base-url", default="", help="Custom /v1/embeddings URL")
    p_plan.add_argument("--embed-model", default="", help="Embedding model ID")
    p_plan.add_argument("--min-sim", type=float, default=0.38,
                          help="Minimum cosine similarity floor to block bad matches (default: 0.38)")
    p_plan.add_argument("--max-drop", type=float, default=0.15,
                          help="Max similarity drop below the top hit before cutting off (default: 0.15)")
    p_plan.add_argument("--rerank", action="store_true",
                          help="Strict LLM 0-3 relevance gate on top candidates (drops < 2)")
    p_plan.add_argument("--llm", action="store_true", help="Use LLM to break down the goal into steps")
    p_plan.add_argument("--provider", choices=["openrouter", "ollama"], default="openrouter", help="LLM backend")
    p_plan.add_argument("--base-url", default="", help="Custom OpenAI-compatible chat/completions URL")
    p_plan.add_argument("--model", default="", help="Model ID for --llm / --rerank")
    p_plan.add_argument("--api-key", default="", help="Optional API key override")
    p_plan.set_defaults(func=cmd_plan)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

