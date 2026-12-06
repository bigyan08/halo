"""Builds the prompt. Training and eval must use the exact same one."""
import sqlite3

SYSTEM = "You are a SQLite expert. Reply with a single SQL query in a ```sql code block and nothing else."


def schema_text(db_path):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    rows = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL").fetchall()
    conn.close()
    return "\n".join(r[0] + ";" for r in rows)


def build_messages(db_path, question, note=""):
    user = f"Database schema:\n{schema_text(db_path)}\n\nQuestion: {question}"
    if note:
        user += f"\n\n{note}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
