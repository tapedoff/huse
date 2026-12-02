# huse — 3-Stage Cross-Repo Code-to-English Pipeline

A 3-stage pipeline that turns any repository (Python, C, C++, Rust, Shell) into a verified, searchable plain-English catalog of reusable building blocks.

## Files

- `stage1_scanner.py` — Scans a repository with `tree-sitter`, cross-checks with `ast`/`ctags`, and saves every function/class with exact line numbers, byte offsets, and `sha256` hashes into a `.sqlite` database.
- `stage2_verified_profiler.py` — Translates each component step-by-step into plain English via OpenRouter (`nvidia/nemotron-3-ultra-550b-a55b:free`), with a deterministic checker that rejects fake `pure` claims, missing parameters, invented symbols, uncovered logic lines, and fake return claims, plus transitive side-effect propagation.
- `stage3_explorer.py` — Explores one or more `.sqlite` repo databases (`map`, `search`, `plan`, `bundle`).

## Setup

```bash
pip install tree-sitter-language-pack
# Optional (only needed if using --effect-rules in Stage 2):
pip install ast-grep-py
```

## Quick Start

### 1. Stage 1 — Scan a repository
```bash
python3 stage1_scanner.py /path/to/your-repo -o inventory.sqlite
```

### 2. Stage 2 — Profile & verify components
Preview deterministic facts first (no API calls):
```bash
python3 stage2_verified_profiler.py inventory.sqlite --show-facts 3
```

Profile the whole database (re-profiles any older unverified cards too):
```bash
python3 stage2_verified_profiler.py inventory.sqlite --redo-unverified --limit 0 --delay 1.5
```

### 3. Stage 3 — Map, search, plan, and bundle across repos
- **Generate an interactive HTML map or Markdown map**:
  ```bash
  python3 stage3_explorer.py map inventory.sqlite -o CODEBASE_MAP.html
  python3 stage3_explorer.py map inventory.sqlite -o SYSTEM_MAP.md
  ```
- **Break a plain-English goal into steps and match each step to code**:
  ```bash
  python3 stage3_explorer.py plan \
    "make robot sense what differs in simulator and current sensor feel in real world" \
    --dbs inventory.sqlite /path/to/other_repo.sqlite --llm
  ```
- **Search across multiple repo DBs**:
  ```bash
  python3 stage3_explorer.py search "sensor comparison" --dbs inventory.sqlite --llm
  ```
- **Trace dependencies before borrowing a function**:
  ```bash
  python3 stage3_explorer.py bundle inventory.sqlite <function_name> --depth 2
  ```
# huse
