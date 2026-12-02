# huse — 3-Stage Cross-Repo Code-to-English Pipeline

A 3-stage pipeline that turns any repository (Python, C, C++, Rust, Shell) into a verified, searchable plain-English catalog of reusable building blocks.

## Files

- `stage1_scanner.py` — Scans a repository with `tree-sitter`, cross-checks with `ast`/`ctags`, and saves every function/class with exact line numbers, byte offsets, and `sha256` hashes into a `.sqlite` database.
- `stage2_verified_profiler.py` — Translates each component step-by-step into plain English via **Ollama** (`--provider ollama`, default `nemotron-3-super`) or **OpenRouter** (`--provider openrouter`), with a deterministic checker that rejects fake `pure` claims, missing parameters, invented symbols, uncovered logic lines, and fake return claims, plus transitive side-effect propagation.
- `stage3_explorer.py` — Explores one or more `.sqlite` repo databases (`map`, `search`, `plan`, `bundle`).

## Setup

```bash
pip install tree-sitter-language-pack
# Optional (only needed if using --effect-rules in Stage 2):
pip install ast-grep-py
```

## Quick Start on Google Colab A100 + Ollama

```bash
# 1. Install Ollama and start server in background
curl -fsSL https://ollama.com/install.sh | sh
ollama serve > /tmp/ollama.log 2>&1 &
sleep 3

# 2. Pull Nemotron from Ollama (use nemotron-3-nano if VRAM is tight on 40GB A100)
ollama pull nemotron-3-super

# 3. Clone huse and install parser
git clone https://github.com/tapedoff/huse.git
cd huse
pip install -q tree-sitter-language-pack

# 4. Run Stage 1 + Stage 2 on a repo (no API key needed, --delay 0)
git clone --depth 1 <REPO_URL> repos/my_repo
python3 stage1_scanner.py repos/my_repo -o inventories/my_repo.sqlite
python3 stage2_verified_profiler.py inventories/my_repo.sqlite \
  --provider ollama --model nemotron-3-super --limit 0 --delay 0

# 5. Run Stage 3 across one or more repo DBs
python3 stage3_explorer.py plan \
  "make robot sense what differs in simulator and current sensor feel in real world" \
  --dbs inventories/my_repo.sqlite --llm --provider ollama --model nemotron-3-super
```

## Quick Start with OpenRouter

```bash
export OPENROUTER_API_KEY="your-key-here"
python3 stage1_scanner.py /path/to/your-repo -o inventory.sqlite
python3 stage2_verified_profiler.py inventory.sqlite --limit 0 --delay 1.5
python3 stage3_explorer.py map inventory.sqlite -o CODEBASE_MAP.html
```
