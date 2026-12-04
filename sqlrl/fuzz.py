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
