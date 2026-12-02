"""Stage 3: Cross-repo Map Generator, Capability Searcher, and Dependency Bundler.

Reads one or more Stage 1 + Stage 2 SQLite inventories and provides three commands:
  1. map    - Generate a Markdown (SYSTEM_MAP.md) or interactive HTML (CODEBASE_MAP.html) map.
  2. search - Search across one or more repo SQLite DBs for functions/classes matching a goal
              (local ranked search, with optional --llm OpenRouter synthesis).
  3. bundle - Trace a component's parent and static call dependencies so you know what to bring
              along when reusing it.
"""

import argparse
import html
import json
import math
import os
import re
import sqlite3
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
            rows = conn.execute(
                """
                SELECT
                    c.id, c.name, c.qualified_name, c.scope, c.parent_id, c.parent_link,
                    c.type, c.language, c.file_path, c.start_line, c.end_line,
                    c.sha256, c.tainted, c.raw_code,
                    p.what_it_is, p.system_role, p.inputs_json, p.outputs_json,
                    p.behavior_steps_json, p.static_calls_json, p.side_effects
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
                    NULL AS static_calls_json, NULL AS side_effects
                FROM components c
                ORDER BY c.file_path, c.start_line
                """
            ).fetchall()
    finally:
        conn.close()

    repo = _repo_label(db_path)
    items = []
    for r in rows:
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


def _score_component(item: dict, terms: list[str], idf: dict[str, float]) -> tuple[float, list[str]]:
    fields = {
        "name": (f"{item['qualified_name']} {item['file_path']}", 2.5),
        "summary": (f"{item['what_it_is']} {item['system_role']}", 2.2),
        "io": (" ".join(item["inputs"] + item["outputs"]), 1.5),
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


def rank_components(items: list[dict], query: str, only_profiled: bool = False) -> list[tuple[float, list[str], dict]]:
    pool = [i for i in items if not only_profiled or i["profiled"]]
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
            " ".join(item["inputs"] + item["outputs"]),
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

    ranked = rank_components(items, args.query, only_profiled=args.profiled_only)
    top = ranked[: args.top_k]

    if not top:
        print(f"No matching components found for: {args.query!r}")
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
        ranked = rank_components(items, step, only_profiled=args.profiled_only)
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

    p_search = sub.add_parser("search", help="Search across one or more repo SQLite DBs")
    p_search.add_argument("query", help="Plain-English goal or capability to search for")
    p_search.add_argument("--dbs", dest="db_paths", nargs="+", required=True, help="SQLite DB paths")
    p_search.add_argument("--top-k", type=int, default=8, help="Number of results to show")
    p_search.add_argument("--profiled-only", action="store_true", help="Only search Stage 2 profiled items")
    p_search.add_argument("--llm", action="store_true", help="Synthesize top matches via LLM")
    p_search.add_argument("--provider", choices=["openrouter", "ollama"], default="openrouter", help="LLM backend")
    p_search.add_argument("--base-url", default="", help="Custom OpenAI-compatible chat/completions URL")
    p_search.add_argument("--model", default="", help="Model ID for --llm")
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
    p_plan.add_argument("--llm", action="store_true", help="Use LLM to break down the goal into steps")
    p_plan.add_argument("--provider", choices=["openrouter", "ollama"], default="openrouter", help="LLM backend")
    p_plan.add_argument("--base-url", default="", help="Custom OpenAI-compatible chat/completions URL")
    p_plan.add_argument("--model", default="", help="Model ID for --llm")
    p_plan.add_argument("--api-key", default="", help="Optional API key override")
    p_plan.set_defaults(func=cmd_plan)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

