"""Row-deleted copies of a SQLite database. A query that only matches the gold answer by luck on the real data
(a constant, a lucky LIMIT) stops matching once rows are missing; a query that means the same thing keeps matching."""
import shutil
import sqlite3
from pathlib import Path

KEEP_PERCENT = (50, 75)  # one copy per entry, keeping about this share of each table's rows


def make_fuzzed_copies(db_path, out_dir):
    """Returns the paths of the copies, written under out_dir (kept if they already exist)."""
    db_path, out_dir = Path(db_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, keep in enumerate(KEEP_PERCENT):
        path = out_dir / f"{db_path.stem}_fuzz{i}.sqlite"
        if not path.exists():
            shutil.copy(db_path, path)
            conn = sqlite3.connect(path)
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            for table in tables:
                # deterministic: a row stays or goes by a hash of its rowid
                conn.execute(f'DELETE FROM "{table}" WHERE (rowid * 2654435761 + {i}) % 100 >= {keep}')
            conn.commit()
            conn.close()
        paths.append(str(path))
    return paths


DUPLICATE_EVERY = 4
EDIT_COPIES = ("duplicate", "reverse")


def _rewrite_tables(db_path, out_path, select_sql):
    """Copy the database and replace each table by select_sql(table) (constraints and indexes are dropped)."""
    shutil.copy(db_path, out_path)
    conn = sqlite3.connect(out_path)
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    for table in tables:
        conn.execute(f'CREATE TABLE "{table}__new" AS {select_sql(table)}')
        conn.execute(f'DROP TABLE "{table}"')
        conn.execute(f'ALTER TABLE "{table}__new" RENAME TO "{table}"')
    conn.commit()
    conn.close()


def make_edit_copy(db_path, out_dir, edit):
    """One copy of the database under out_dir (kept if it exists): "duplicate" adds an exact second copy of every
    fourth row of each table, "reverse" rewrites each table in reverse rowid order."""
    assert edit in EDIT_COPIES, edit
    db_path, out_dir = Path(db_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{db_path.stem}_{edit}.sqlite"
    if not path.exists():
        if edit == "duplicate":
            select = lambda t: f'SELECT * FROM "{t}" UNION ALL SELECT * FROM "{t}" WHERE rowid % {DUPLICATE_EVERY} = 0'  # noqa: E731
        else:
            select = lambda t: f'SELECT * FROM "{t}" ORDER BY rowid DESC'  # noqa: E731
        _rewrite_tables(db_path, path, select)
    return str(path)
