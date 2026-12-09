"""Tests for the 12h-safe Kaggle work: deadline stop, failure-skip table, smart resume.

Runs fully offline: the LLM call, tree-sitter analysis and card verifier are mocked,
and every test works on a temporary COPY of the real Inventories/*.sqlite files.

    python3 -m pytest tests/ -v
"""
import contextlib
import hashlib
import io
import json
import shutil
import sqlite3
import sys
import time
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stage2_verified_profiler as s2  # noqa: E402

MODEL = "qwen2.5-coder:14b"
REAL_SLEEP = time.sleep


# ---------------------------------------------------------------------------
# Helpers (self-contained SQLite fixtures — no external Inventories/ required)
# ---------------------------------------------------------------------------

def _make_db(path: Path, total: int, profiled: int, prefix: str = "pkg/") -> Path:
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE components (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            qualified_name TEXT NOT NULL,
            scope TEXT,
            parent_id TEXT,
            parent_link TEXT,
            type TEXT NOT NULL,
            language TEXT NOT NULL,
            file_path TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            start_byte INTEGER NOT NULL,
            end_byte INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            tainted INTEGER NOT NULL,
            raw_code TEXT
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE component_profiles (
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
            created_at INTEGER NOT NULL,
            verifier_version TEXT,
            verification_json TEXT,
            local_effects_json TEXT,
            transitive_effects_json TEXT
        );
        """
    )
    for i in range(total):
        cid = f"comp_{i:04d}"
        fp = f"{prefix}mod_{i // 10}.py"
        qn = f"fn_{i}"
        sha_val = f"sha_{i:04d}"
        conn.execute(
            "INSERT INTO components (id, name, qualified_name, type, language, file_path, "
            "start_line, end_line, start_byte, end_byte, sha256, tainted, raw_code) "
            "VALUES (?, ?, ?, 'function_definition', 'python', ?, 1, 2, 0, 20, ?, 0, ?)",
            (cid, qn, qn, fp, sha_val, f"def {qn}():\n    return {i}\n"),
        )
        if i < profiled:
            conn.execute(
                "INSERT INTO component_profiles VALUES (?, ?, ?, ?, 'fn', 'role', '[]', '[]', '[]', '[]', "
                "'pure', 'ollama', ?, 1700000000, ?, '{}', '[]', NULL)",
                (cid, sha_val, fp, qn, MODEL, s2.VERIFIER_VERSION),
            )
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def lifehd(tmp_path):
    return _make_db(tmp_path / "LifeHD.sqlite", total=165, profiled=142, prefix="lifehd/")


def connect(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


class Args:
    def __init__(self, **kw):
        self.redo_unverified = False
        self.retry_failed = False
        self.path_prefix = ""
        self.order = "file"
        self.limit = 0
        self.__dict__.update(kw)


def fake_facts(*_a, **_k):
    return {"prompt_line_count": 10, "call_names": [], "effects": [], "effect_categories": [],
            "start_line": 1, "end_line": 2}


CLEAN_CARD = {"what_it_is": "x", "system_role": "y", "inputs": [], "outputs": ["Returns None"],
              "behavior_steps": [{"step": "s", "start_line": 1, "end_line": 2}], "side_effects": "pure"}


@contextlib.contextmanager
def mocked_pipeline(llm=None, facts=fake_facts, verify=None):
    """Patch everything that needs tree-sitter or a live Ollama server."""
    llm = llm or (lambda *a, **k: {"ok": True})
    verify = verify or (lambda *a, **k: (dict(CLEAN_CARD), {}))
    with mock.patch.object(s2, "get_parser", lambda lang: object()), \
         mock.patch.object(s2, "analyze_component", side_effect=facts), \
         mock.patch.object(s2, "build_prompt", return_value="PROMPT"), \
         mock.patch.object(s2, "verify_card", side_effect=verify), \
         mock.patch.object(s2, "call_openrouter_json", side_effect=llm) as llm_mock, \
         mock.patch.object(s2.time, "sleep", lambda *_: None):
        yield llm_mock


def run_main(db, *extra):
    argv = ["stage2_verified_profiler.py", str(db), "--provider", "ollama", "--model", MODEL,
            "--limit", "0", "--delay", "0", *extra]
    out = io.StringIO()
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
        s2.main()
    return out.getvalue()


def counts(db):
    conn = connect(db)
    s2.init_profile_tables(conn)
    p = conn.execute("SELECT COUNT(*) FROM component_profiles").fetchone()[0]
    f = conn.execute("SELECT COUNT(*) FROM component_failures").fetchone()[0]
    t = conn.execute("SELECT COUNT(transitive_effects_json) FROM component_profiles").fetchone()[0]
    conn.close()
    return p, f, t


# ---------------------------------------------------------------------------
# 1. Schema / migration
# ---------------------------------------------------------------------------

def test_init_profile_tables_is_idempotent_on_old_db(lifehd):
    conn = connect(lifehd)
    for _ in range(3):
        s2.init_profile_tables(conn)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(component_failures)")}
    assert cols == {"component_id", "sha256", "verifier_version", "model", "reason", "updated_at"}
    assert conn.execute("SELECT COUNT(*) FROM component_profiles").fetchone()[0] == 142
    conn.close()


# ---------------------------------------------------------------------------
# 2. Failure-skip logic in load_pending
# ---------------------------------------------------------------------------

def test_failure_skip_rules(lifehd):
    conn = connect(lifehd)
    s2.init_profile_tables(conn)
    pending = s2.load_pending(conn, Args(), active_model=MODEL)
    assert len(pending) == 23
    a, b, c = (dict(r) for r in pending[:3])

    s2.save_failure(conn, a, MODEL, "checker: missing param")       # model-specific
    s2.save_failure(conn, b, "other-model", "parse failure: boom")  # universal
    s2.save_failure(conn, c, MODEL, "too large: 900 > 500")

    ids = lambda **kw: {r["id"] for r in s2.load_pending(conn, Args(**kw.pop("args", {})), **kw)}
    same = ids(active_model=MODEL)
    assert a["id"] not in same and b["id"] not in same and c["id"] not in same
    assert len(same) == 20

    other = ids(active_model="different-model")
    assert a["id"] in other and c["id"] in other   # new model gets another chance
    assert b["id"] not in other                     # parse failures skipped for every model

    assert len(ids(active_model=MODEL, args={"retry_failed": True})) == 23

    # Code changed (different sha256) -> failure no longer applies.
    conn.execute("UPDATE components SET sha256 = 'changed' WHERE id = ?", (a["id"],))
    assert a["id"] in ids(active_model=MODEL)
    conn.close()


def test_path_prefix_and_limit_still_work(tmp_path):
    db = _make_db(tmp_path / "rats.sqlite", total=50, profiled=10, prefix="rats/")
    conn = connect(db)
    conn.execute(
        "INSERT INTO components (id, name, qualified_name, type, language, file_path, "
        "start_line, end_line, start_byte, end_byte, sha256, tainted, raw_code) "
        "VALUES ('other_1', 'other', 'other', 'function_definition', 'python', 'other/x.py', 1, 2, 0, 10, 's1', 0, 'def other(): pass')"
    )
    conn.commit()
    s2.init_profile_tables(conn)
    rows = s2.load_pending(conn, Args(path_prefix="rats/"), active_model=MODEL)
    assert len(rows) == 40
    assert all(r["file_path"].startswith("rats/") for r in rows)
    assert len(s2.load_pending(conn, Args(path_prefix="rats/", limit=7), active_model=MODEL)) == 7
    conn.close()


def test_save_profile_clears_failure(lifehd):
    conn = connect(lifehd)
    s2.init_profile_tables(conn)
    meta = dict(s2.load_pending(conn, Args(), active_model=MODEL)[0])
    s2.save_failure(conn, meta, MODEL, "checker: x")
    s2.save_profile(conn, meta, CLEAN_CARD, [], [], {}, MODEL, provider="ollama")
    assert conn.execute("SELECT COUNT(*) FROM component_failures").fetchone()[0] == 0
    conn.close()


# ---------------------------------------------------------------------------
# 3. main(): deadline behaviour
# ---------------------------------------------------------------------------

def test_expired_deadline_makes_no_llm_calls_but_propagates(lifehd):
    with mocked_pipeline() as llm:
        out = run_main(lifehd, "--deadline-epoch", str(time.time() - 1))
    assert llm.call_count == 0
    assert "Time budget reached cleanly" in out and "23 pending" in out
    p, f, t = counts(lifehd)
    assert (p, f, t) == (142, 0, 142)


def test_deadline_stops_mid_run_and_keeps_progress(lifehd):
    def slow_llm(*_a, **_k):
        REAL_SLEEP(0.25)
        return {}
    with mocked_pipeline(llm=slow_llm) as llm:
        t0 = time.time()
        out = run_main(lifehd, "--deadline-epoch", str(time.time() + 0.9))
        elapsed = time.time() - t0
    assert elapsed < 3.0, "run did not stop near the deadline"
    assert 1 <= llm.call_count < 23
    p, f, t = counts(lifehd)
    assert p == 142 + llm.call_count and f == 0 and t == p
    assert "Time budget reached cleanly" in out

    # Resume picks up exactly where it left off and finishes the rest.
    with mocked_pipeline() as llm2:
        run_main(lifehd)
    assert llm2.call_count == 23 - (p - 142)
    assert counts(lifehd)[0] == 165


def test_max_minutes_and_deadline_take_the_earliest(lifehd):
    with mocked_pipeline() as llm:
        out = run_main(lifehd, "--max-minutes", "600", "--deadline-epoch", str(time.time() - 1))
    assert llm.call_count == 0 and "Time budget reached" in out


def test_request_timeout_is_capped_by_deadline(lifehd):
    seen = []
    def llm(*_a, timeout=None, **_k):
        seen.append(timeout)
        return {}
    with mocked_pipeline(llm=llm):
        run_main(lifehd, "--deadline-epoch", str(time.time() + 60), "--limit", "1")
    assert seen and 20.0 <= seen[0] <= 60.0

    seen.clear()
    with mocked_pipeline(llm=llm):
        run_main(lifehd, "--limit", "1")
    assert seen == [300.0]


def test_no_deadline_runs_everything(lifehd):
    with mocked_pipeline() as llm:
        out = run_main(lifehd)
    assert llm.call_count == 23
    assert "Time budget" not in out
    assert counts(lifehd)[0] == 165


# ---------------------------------------------------------------------------
# 4. main(): which failures are remembered
# ---------------------------------------------------------------------------

def test_checker_rejection_is_remembered_and_skipped_next_run(lifehd):
    def always_reject(*_a, **_k):
        raise s2.CardRejected(["missing parameter `x`"])
    with mocked_pipeline(verify=always_reject) as llm:
        run_main(lifehd, "--max-attempts", "2")
    assert llm.call_count == 23 * 2
    assert counts(lifehd)[:2] == (142, 23)

    with mocked_pipeline() as llm2:
        out = run_main(lifehd)
    assert llm2.call_count == 0 and "Pending: 0" in out

    with mocked_pipeline() as llm3:
        run_main(lifehd, "--retry-failed")
    assert llm3.call_count == 23
    assert counts(lifehd)[:2] == (165, 0)


def test_network_errors_are_not_remembered(lifehd):
    def down(*_a, **_k):
        raise urllib.error.URLError("connection refused")
    with mocked_pipeline(llm=down):
        run_main(lifehd, "--max-attempts", "2")
    assert counts(lifehd)[:2] == (142, 0)


def test_too_large_is_remembered(lifehd):
    big = lambda *a, **k: {**fake_facts(), "prompt_line_count": 9999}
    with mocked_pipeline(facts=big) as llm:
        run_main(lifehd, "--max-prompt-lines", "500")
    assert llm.call_count == 0
    assert counts(lifehd)[:2] == (142, 23)


def test_parse_failure_is_remembered_for_all_models(lifehd):
    def boom(*_a, **_k):
        raise RuntimeError("bad parse")
    with mocked_pipeline(facts=boom):
        run_main(lifehd)
    conn = connect(lifehd)
    assert len(s2.load_pending(conn, Args(), active_model="some-other-model")) == 0
    conn.close()


# ---------------------------------------------------------------------------
# 5. Kaggle notebook cells
# ---------------------------------------------------------------------------

NB = json.loads((ROOT / "huse_kaggle.ipynb").read_text())
CODE_CELLS = ["".join(c["source"]) for c in NB["cells"] if c["cell_type"] == "code"]


def _strip_shell(src: str) -> str:
    return "\n".join((" " * (len(l) - len(l.lstrip())) + "pass") if l.lstrip().startswith("!") else l
                     for l in src.splitlines())


def test_all_notebook_cells_compile():
    assert len(CODE_CELLS) == 6
    for i, src in enumerate(CODE_CELLS):
        compile(_strip_shell(src), f"cell_{i + 1}", "exec")


def test_cell1_picks_most_progressed_db(tmp_path):
    inp, save = tmp_path / "input", tmp_path / "working"
    (inp / "old_version").mkdir(parents=True)
    (inp / "uploaded").mkdir(parents=True)
    save.mkdir()
    old = _make_db(inp / "old_version" / "pyhdc.sqlite", total=192, profiled=80, prefix="pyhdc/")
    _make_db(inp / "uploaded" / "pyhdc.sqlite", total=192, profiled=167, prefix="pyhdc/")
    shutil.copy2(old, save / "pyhdc.sqlite")

    src = (_strip_shell(CODE_CELLS[0])
           .replace("/kaggle/input", str(inp))
           .replace("/kaggle/working/huse_inventories", str(save))
           .replace("/tmp/huse_notebook_start.txt", str(tmp_path / "start.txt")))
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, "cell1", "exec"), {})
    conn = sqlite3.connect(save / "pyhdc.sqlite")
    assert conn.execute("SELECT COUNT(*) FROM component_profiles").fetchone()[0] == 167
    conn.close()
    assert float((tmp_path / "start.txt").read_text()) <= time.time()


def test_cell4_skips_done_repos_and_launches_unfinished(tmp_path):
    _make_db(tmp_path / "pyhdc.sqlite", total=192, profiled=167, prefix="pyhdc/")      # 87% -> skip
    _make_db(tmp_path / "LifeHD.sqlite", total=165, profiled=50, prefix="lifehd/")    # 30% -> run

    launched = []
    class FakeProc:
        def __init__(self, cmd, *a, **k): launched.append(cmd)
        def wait(self): return 0
    src = CODE_CELLS[3].replace("/kaggle/working/huse_inventories", str(tmp_path))
    out = io.StringIO()
    with mock.patch("subprocess.Popen", FakeProc), contextlib.redirect_stdout(out):
        exec(compile(src, "cell4", "exec"), {})
    assert len(launched) == 1 and str(tmp_path / "LifeHD.sqlite") in launched[0]
    assert "[SKIP Wave 1] pyhdc" in out.getvalue()


def test_cell5_passes_deadline_10h30_after_notebook_start(tmp_path):
    start = time.time() - 3600  # pretend notebook started 1h ago
    (tmp_path / "start.txt").write_text(str(start))
    for n in ("LifeHD", "pyhdc", "rats", "ENPIRE"):
        (tmp_path / f"{n}.sqlite").write_bytes(b"")  # only opened for the summary
    launched = []
    class FakeProc:
        def __init__(self, cmd, *a, **k): launched.append(cmd)
        def wait(self): return 0
    src = (CODE_CELLS[4].replace("/tmp/huse_notebook_start.txt", str(tmp_path / "start.txt"))
           .replace("/kaggle/working/huse_inventories", str(tmp_path)))
    src = src.split('print("\\n--- Inventory Progress After Wave 2 ---"')[0]  # skip summary on empty DBs
    with mock.patch("subprocess.Popen", FakeProc), contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, "cell5", "exec"), {})
    assert len(launched) == 2
    for cmd in launched:
        dl = float(cmd[cmd.index("--deadline-epoch") + 1])
        assert abs(dl - (start + 10.5 * 3600)) < 1
        assert cmd[cmd.index("--limit") + 1] == "0"
    assert "rats/" in launched[0] and "enpire/" in launched[1]


# ---------------------------------------------------------------------------
# 6. Stage 3: embed (TEXT IDs + broken-table migration), semantic plan, map
# ---------------------------------------------------------------------------

def test_stage3_embed_migrates_broken_integer_pk_and_embeds_text_ids(lifehd, tmp_path):
    import stage3_explorer as s3

    # Simulate the exact broken table left behind on Kaggle by the old INTEGER PRIMARY KEY schema.
    conn = sqlite3.connect(lifehd)
    conn.execute(
        "CREATE TABLE component_embeddings ("
        "component_id INTEGER PRIMARY KEY, model TEXT NOT NULL, text_hash TEXT NOT NULL, "
        "dim INTEGER NOT NULL, vector BLOB NOT NULL, updated_at INTEGER NOT NULL)"
    )
    conn.commit()
    conn.close()

    fake_embed = lambda texts, *a, **k: [[0.5, 0.5, 0.5, 0.5] for _ in texts]
    with mock.patch.object(s3, "_fetch_embeddings", side_effect=fake_embed), \
         mock.patch.object(
             sys, "argv",
             ["stage3_explorer.py", "embed", str(lifehd), "--provider", "ollama",
              "--model", "nomic-embed-text", "--profiled-only"],
         ), \
         contextlib.redirect_stdout(io.StringIO()):
        s3.main()

    loaded = s3.load_embeddings(lifehd, model="nomic-embed-text")
    assert len(loaded) == 142
    assert all(isinstance(cid, str) for cid in loaded)

    # Second run should be a 0-work no-op.
    out = io.StringIO()
    with mock.patch.object(s3, "_fetch_embeddings", side_effect=AssertionError("should not re-embed")), \
         mock.patch.object(
             sys, "argv",
             ["stage3_explorer.py", "embed", str(lifehd), "--provider", "ollama",
              "--model", "nomic-embed-text", "--profiled-only"],
         ), \
         contextlib.redirect_stdout(out):
        s3.main()
    assert "0 to embed (142 already up-to-date)" in out.getvalue()

    # Semantic search + map should both succeed on the embedded DB.
    map_html = tmp_path / "map.html"
    with mock.patch.object(s3, "_fetch_embeddings", side_effect=fake_embed), \
         mock.patch.object(
             sys, "argv",
             ["stage3_explorer.py", "plan", "encode hypervector", "--dbs", str(lifehd),
              "--semantic", "--embed-provider", "ollama", "--embed-model", "nomic-embed-text"],
         ), \
         contextlib.redirect_stdout(io.StringIO()):
        s3.main()

    with mock.patch.object(sys, "argv", ["stage3_explorer.py", "map", str(lifehd), "-o", str(map_html)]), \
         contextlib.redirect_stdout(io.StringIO()):
        s3.main()
    assert map_html.is_file() and map_html.stat().st_size > 1000


# ---------------------------------------------------------------------------
# 7. Watchdog (--stall-cmd) & checker false-rejection fixes
# ---------------------------------------------------------------------------

def test_stall_cmd_fires_after_consecutive_timeouts(lifehd):
    calls = {"n": 0}
    def flaky(*_a, **_k):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise TimeoutError("timed out")
        return {}
    ran_cmds = []
    with mocked_pipeline(llm=flaky), \
         mock.patch.object(s2.subprocess, "run", side_effect=lambda cmd, **kw: ran_cmds.append(cmd)):
        out = run_main(lifehd, "--limit", "1", "--request-timeout", "150",
                       "--stall-threshold", "2", "--stall-cmd", "restart-gpu-1")
    assert ran_cmds == ["restart-gpu-1"]
    assert "[watchdog] 2 consecutive timeouts" in out
    assert counts(lifehd)[0] == 143


def test_verify_card_disjoint_repeats_and_off_by_one_snap():
    base_facts = {
        "start_line": 10, "end_line": 25,
        "anchors": {11: ["branch"], 12: ["return"], 18: ["branch"], 19: ["return"], 20: ["return"]},
        "params": ["x"], "returns_value": True, "is_generator": False,
        "effects": [], "effect_categories": [],
        "code_words": {"x", "value"},
        "parse_error_regions": [],
    }
    card = {
        "what_it_is": "Helper function that checks x.",
        "system_role": "Validates x before processing.",
        "inputs": [{"name": "x", "description": "Input value to check."}],
        "outputs": ["Returns the validated result."],
        "behavior_steps": [
            {"step": "Return early when x fails validation.", "start_line": 11, "end_line": 12},
            # Same text on disjoint lines, and ends at 19 (1 line short of anchor L20 -> snaps to 20).
            {"step": "Return early when x fails validation.", "start_line": 18, "end_line": 19},
        ],
        "side_effects": "pure",
    }
    clean, _ = s2.verify_card(card, base_facts, "check_x", "mod.py", max_anchor_lines_per_step=12)
    assert clean["behavior_steps"][1]["end_line"] == 20

    # Overlapping duplicate text is still rejected.
    overlap = {**card, "behavior_steps": [
        {"step": "Return early when x fails validation.", "start_line": 11, "end_line": 18},
        {"step": "Return early when x fails validation.", "start_line": 18, "end_line": 20},
    ]}
    with pytest.raises(s2.CardRejected, match="overlapping lines"):
        s2.verify_card(overlap, base_facts, "check_x", "mod.py", max_anchor_lines_per_step=12)

    # A 3-line missing gap is NOT silently snapped — still rejected.
    big_gap_facts = {**base_facts, "anchors": {**base_facts["anchors"], 23: ["branch"]}}
    with pytest.raises(s2.CardRejected, match="L23"):
        s2.verify_card(card, big_gap_facts, "check_x", "mod.py", max_anchor_lines_per_step=12)



