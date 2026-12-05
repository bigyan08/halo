"""Execution-based reward for text-to-SQL. Runs on CPU, no GPU needed."""
import os
import re
import sqlite3
import time

CORRECT, WRONG, ERROR, NO_SQL = "correct", "wrong", "error", "no_sql"
PARTIAL_CREDIT = 0.1  # reward for a query that runs but gives the wrong answer
RAMBLE_CHARS = 600  # clean SFT answers: 99% are under 310 characters
SQL_TIMEOUT = float(os.environ.get("SQLRL_SQL_TIMEOUT", "5"))  # seconds per query; BIRD evals set a longer one


def run_sql(db_path, query, timeout=SQL_TIMEOUT, max_rows=10000, tables_read=None):
    """Run one query read-only. Returns a list of rows, or None if it fails or times out.
    If tables_read is a set, the names of the tables the query reads are added to it."""
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")  # some Spider dbs hold bad bytes

    def authorize(action, arg1, arg2, db_name, source):
        if action == sqlite3.SQLITE_ATTACH:  # no reading other database files
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and tables_read is not None:
            tables_read.add(arg1)
        return sqlite3.SQLITE_OK

    conn.set_authorizer(authorize)
    start = time.time()
    # SQLite calls this every 10000 steps; returning 1 aborts the query.
    conn.set_progress_handler(lambda: int(time.time() - start > timeout), 10000)
    try:
        return conn.execute(query).fetchmany(max_rows)
    except Exception:
        return None
    finally:
        conn.close()


def extract_sql(text):
    """Pull the SQL query out of a model reply."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.DOTALL)  # drop thinking, even if cut off
    fenced = re.findall(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    sql = fenced[-1] if fenced else text
    return sql.strip().rstrip(";").strip()


def _norm_value(v):
    # 1 and 1.0 are the same answer; bool is an int in sqlite anyway
    return round(float(v), 6) if isinstance(v, (int, float)) else v


def _norm_rows(rows, ordered):
    rows = [tuple(_norm_value(v) for v in r) for r in rows]
    return rows if ordered else sorted(rows, key=repr)


def result_key(db_path, sql):
    """A comparable form of what a query returns (same rules as grade), or None if it fails.
    Two queries with equal keys give the same answer."""
    rows = run_sql(db_path, sql)
    if rows is None:
        return None
    return repr(_norm_rows(rows, "order by" in sql.lower()))


def usable_gold(db_path, gold_sql):
    """Gold query must run and give a non-trivial answer (not empty, not just 0 or NULL).
    Otherwise a model could score by returning an empty result or a literal 0."""
    rows = run_sql(db_path, gold_sql)
    if not rows:
        return False
    return rows not in ([(0,)], [(None,)])


def grade(db_path, reply, gold_sql):
    """Return one label: correct / wrong / error / no_sql."""
    pred_sql = extract_sql(reply)
    if not pred_sql:
        return NO_SQL
    tables_read = set()
    pred_rows = run_sql(db_path, pred_sql, tables_read=tables_read)
    if pred_rows is None:
        return ERROR
    if not tables_read:
        return ERROR  # reads no table: a constant like "SELECT 3" could match a count by luck
    gold_rows = run_sql(db_path, gold_sql)
    if gold_rows is None:
        raise ValueError(f"gold query failed: {gold_sql}")
    ordered = "order by" in gold_sql.lower()  # only care about row order if gold sorts
    if _norm_rows(pred_rows, ordered) == _norm_rows(gold_rows, ordered):
        return CORRECT
    return WRONG


def grade_robust(db_path, fuzz_paths, reply, gold_sql):
    """grade(), but a correct answer must also match the gold answer on every row-deleted copy (sqlrl/fuzz.py).
    One that only matches on the real data was lucky, so it counts as wrong."""
    label = grade(db_path, reply, gold_sql)
    if label == CORRECT and any(grade(f, reply, gold_sql) != CORRECT for f in fuzz_paths):
        return WRONG
    return label


def is_rambling(reply):
    """A long reply or more than one code block: the model thinking out loud in the answer (GRPO round 1 did this)."""
    return len(reply) > RAMBLE_CHARS or reply.count("```") > 2


def reward_from_label(label, partial_credit=PARTIAL_CREDIT):
    if label == CORRECT:
        return 1.0
    if label == WRONG:
        return partial_credit
    return 0.0


def sql_reward(db_path, reply, gold_sql, partial_credit=PARTIAL_CREDIT, fuzz_paths=()):
    """The number GRPO trains on. Set partial_credit=0 for the binary version. With fuzz_paths, lucky matches
    on the real data get no full credit (see grade_robust)."""
    reward = reward_from_label(grade_robust(db_path, fuzz_paths, reply, gold_sql), partial_credit)
    return 0.0 if is_rambling(reply) else reward
