"""Tests for the fresh-item generator. Run: python -m pytest test_fresh_items.py -p no:cacheprovider"""
import json
from collections import Counter

import pytest

import make_fresh_items as mfi
from reward import CORRECT, grade, run_sql


@pytest.fixture(scope="module")
def items_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("fresh")
    (out / "dbs").mkdir()
    import random
    rng = random.Random(1000)
    items = []
    for i in range(12):
        dom = mfi.DOMAINS[i % len(mfi.DOMAINS)]
        db = out / "dbs" / f"d{i}.sqlite"
        names = mfi.make_db(db, dom, rng)
        for kind, q, gold, tie in mfi.candidate_questions(dom, names, rng):
            items.append((db, kind, q, gold, tie))
    return items


def test_every_template_gold_runs(items_dir):
    # a broken template (bad column, bad join) would make gold fail to run
    for db, kind, q, gold, tie in items_dir:
        assert run_sql(str(db), gold) is not None, (kind, gold)


def test_gold_is_graded_correct(items_dir):
    db, kind, q, gold, tie = items_dir[0]
    assert grade(str(db), f"```sql\n{gold}\n```", gold) == CORRECT


def test_has_at_least_20_question_kinds(items_dir):
    assert len({kind for _, kind, *_ in items_dir}) >= 20


def test_three_tables_per_database(items_dir):
    db = items_dir[0][0]
    assert len(run_sql(str(db), "SELECT name FROM sqlite_master WHERE type='table'")) == 3


def test_some_parents_have_no_children(items_dir):
    for db, kind, q, gold, tie in items_dir:
        if kind == "no_children":
            assert run_sql(str(db), gold)[0][0] >= 3


def test_tie_check_rejects_equal_top_two(tmp_path):
    import sqlite3
    db = tmp_path / "t.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (v INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?)", [(5,), (5,), (1,)])
    conn.commit()
    conn.close()
    assert not mfi.has_single_answer(str(db), "SELECT v FROM t ORDER BY v DESC LIMIT 2")
    assert mfi.has_single_answer(str(db), "SELECT v FROM t ORDER BY v LIMIT 2")
    assert mfi.has_single_answer(str(db), None)


def test_same_seed_same_items_and_kinds_are_tagged(tmp_path, monkeypatch):
    import sys
    outs = []
    for name in ("a", "b"):
        monkeypatch.setattr(sys, "argv", ["x", "--seed", "7", "--n-dbs", "6", "--per-db", "8", "--out", str(tmp_path / name)])
        mfi.main()
        outs.append((tmp_path / name / "items.jsonl").read_text())
    assert outs[0] == outs[1]
    rows = [json.loads(line) for line in outs[0].splitlines()]
    assert all("kind" in r for r in rows)
    assert len(Counter(r["kind"] for r in rows)) >= 10
