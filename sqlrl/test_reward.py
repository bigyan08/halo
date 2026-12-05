"""Tests for the reward. Run: python -m pytest sqlrl/test_reward.py -p no:cacheprovider"""
import sqlite3

import pytest

from fuzz import make_fuzzed_copies
from reward import CORRECT, ERROR, NO_SQL, WRONG, extract_sql, grade, result_key, sql_reward


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "t.sqlite")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (id INTEGER, v INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?, ?)", [(1, 10), (2, 20), (3, 30)])
    conn.commit()
    conn.close()
    return path


def reply(sql):
    return f"```sql\n{sql}\n```"


def test_correct_wrong_error_nosql(db):
    gold = "SELECT COUNT(*) FROM t"
    assert grade(db, reply(gold), gold) == CORRECT
    assert grade(db, reply("SELECT COUNT(*) FROM t WHERE v > 10"), gold) == WRONG
    assert grade(db, reply("SELECT nope FROM t"), gold) == ERROR
    assert grade(db, "", gold) == NO_SQL


def test_constant_without_table_is_error(db):
    assert grade(db, reply("SELECT 3"), "SELECT COUNT(*) FROM t") == ERROR


def test_from_inside_string_does_not_fake_a_table(db):
    assert grade(db, reply("SELECT 3 AS 'from t'"), "SELECT COUNT(*) FROM t") == ERROR


def test_int_and_float_are_equal(db):
    assert grade(db, reply("SELECT 20.0 FROM t WHERE id = 2"), "SELECT v FROM t WHERE id = 2") == CORRECT


def test_unordered_gold_ignores_row_order_ordered_gold_does_not(db):
    assert grade(db, reply("SELECT id FROM t ORDER BY id DESC"), "SELECT id FROM t") == CORRECT
    assert grade(db, reply("SELECT id FROM t ORDER BY id DESC"), "SELECT id FROM t ORDER BY id") == WRONG


def test_writes_and_attach_fail(db):
    assert grade(db, reply("DELETE FROM t"), "SELECT COUNT(*) FROM t") == ERROR
    assert grade(db, reply("ATTACH DATABASE ':memory:' AS x"), "SELECT COUNT(*) FROM t") == ERROR


def test_unclosed_think_is_dropped():
    assert extract_sql("<think>maybe ```sql SELECT 1``` hmm") == ""
    assert extract_sql("<think>x</think>```sql\nSELECT 2;\n```") == "SELECT 2"


def test_reward_values(db):
    gold = "SELECT COUNT(*) FROM t"
    assert sql_reward(db, reply(gold), gold) == 1.0
    assert sql_reward(db, reply("SELECT 7 FROM t LIMIT 1"), gold) == 0.1
    assert sql_reward(db, reply("SELECT 3"), gold) == 0.0


def test_result_key_equal_for_same_answer(db):
    assert result_key(db, "SELECT v FROM t WHERE id = 2") == result_key(db, "SELECT 20.0 FROM t WHERE id = 2")
    assert result_key(db, "SELECT v FROM t WHERE id = 2") != result_key(db, "SELECT v FROM t WHERE id = 3")
    assert result_key(db, "SELECT nope FROM t") is None
    assert result_key(db, "SELECT id FROM t ORDER BY id") != result_key(db, "SELECT id FROM t ORDER BY id DESC")


def test_lucky_constant_loses_full_credit_on_fuzzed_copies(tmp_path):
    path = str(tmp_path / "big.sqlite")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (id INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(40)])
    conn.commit()
    conn.close()
    fuzz = make_fuzzed_copies(path, tmp_path / "fuzz")
    gold = "SELECT COUNT(*) FROM t"
    lucky, honest = reply("SELECT 40 FROM t LIMIT 1"), reply(gold)
    assert grade(path, lucky, gold) == CORRECT  # the real data cannot tell them apart
    assert sql_reward(path, lucky, gold) == 1.0
    assert sql_reward(path, lucky, gold, fuzz_paths=fuzz) == 0.1
    assert sql_reward(path, honest, gold, fuzz_paths=fuzz) == 1.0
    assert sql_reward(path, reply("SELECT nope FROM t"), gold, fuzz_paths=fuzz) == 0.0


def test_fuzzed_copies_drop_rows_and_leave_the_original(tmp_path):
    path = str(tmp_path / "big.sqlite")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (id INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(200)])
    conn.commit()
    conn.close()
    counts = [sqlite3.connect(p).execute("SELECT COUNT(*) FROM t").fetchone()[0]
              for p in make_fuzzed_copies(path, tmp_path / "fuzz")]
    assert 60 < counts[0] < 140 and counts[0] < counts[1] < 200  # about 50% and 75% kept
    assert sqlite3.connect(path).execute("SELECT COUNT(*) FROM t").fetchone()[0] == 200


def test_rambling_reply_gets_no_reward_even_when_the_last_query_is_right(db):
    gold = "SELECT COUNT(*) FROM t"
    two_blocks = reply("SELECT 1") + "\nWait, that is wrong.\n" + reply(gold)
    long_reply = "Let me think. " * 60 + reply(gold)
    assert grade(db, two_blocks, gold) == CORRECT  # grading alone still accepts it
    assert sql_reward(db, reply(gold), gold) == 1.0
    assert sql_reward(db, two_blocks, gold) == 0.0
    assert sql_reward(db, long_reply, gold) == 0.0
