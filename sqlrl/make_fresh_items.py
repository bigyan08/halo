"""Make fresh text-to-SQL items: new small databases + questions + gold SQL, all from a seed.
No GPU and no API needed. A different seed gives different items.

  python make_fresh_items.py --seed 1000 --n-dbs 20 --per-db 10 --out data/fresh_s1000
"""
import argparse
import json
import random
import sqlite3
from pathlib import Path

from reward import run_sql, usable_gold

FIRST_NAMES = ["Asha", "Bruno", "Carla", "Dev", "Elena", "Farid", "Grace", "Hiro", "Ines", "Jon",
               "Kavi", "Lena", "Mateo", "Nina", "Omar", "Priya", "Quinn", "Rosa", "Sam", "Tara",
               "Uma", "Victor", "Wen", "Yara", "Zane"]

# Each domain = a parent table and a child table that points to it.
DOMAINS = [
    dict(parent="customers", pcat="city", pcat_vals=["Paris", "Lima", "Oslo", "Cairo", "Seoul"], pnum="age",
         child="orders", fk="customer_id", cnum="amount", ccat="status", ccat_vals=["paid", "pending", "refunded"]),
    dict(parent="students", pcat="major", pcat_vals=["physics", "history", "biology", "law", "music"], pnum="age",
         child="enrollments", fk="student_id", cnum="credits", ccat="term", ccat_vals=["fall", "spring", "summer"]),
    dict(parent="employees", pcat="dept", pcat_vals=["sales", "legal", "ops", "design"], pnum="age",
         child="shifts", fk="employee_id", cnum="hours", ccat="day", ccat_vals=["mon", "tue", "wed", "thu"]),
    dict(parent="authors", pcat="country", pcat_vals=["Chile", "Japan", "Kenya", "Spain", "Ghana"], pnum="age",
         child="books", fk="author_id", cnum="pages", ccat="genre", ccat_vals=["novel", "poetry", "essay"]),
    dict(parent="drivers", pcat="region", pcat_vals=["north", "south", "east", "west"], pnum="age",
         child="trips", fk="driver_id", cnum="distance", ccat="kind", ccat_vals=["standard", "shared", "premium"]),
    dict(parent="members", pcat="branch", pcat_vals=["central", "harbor", "uptown", "campus"], pnum="age",
         child="loans", fk="member_id", cnum="fee", ccat="media", ccat_vals=["book", "dvd", "game"]),
]


def make_db(path, dom, rng, n_parents=12):
    """Build one small SQLite db with random data. Returns the parent names."""
    p, c = dom["parent"], dom["child"]
    names = rng.sample(FIRST_NAMES, n_parents)  # unique names
    ages = rng.sample(range(18, 80), n_parents)  # unique ages, so "top 3" has no ties
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(f"CREATE TABLE {p} (id INTEGER PRIMARY KEY, name TEXT, {dom['pcat']} TEXT, {dom['pnum']} INTEGER)")
    conn.execute(f"CREATE TABLE {c} (id INTEGER PRIMARY KEY, {dom['fk']} INTEGER REFERENCES {p}(id), "
                 f"{dom['cnum']} INTEGER, {dom['ccat']} TEXT)")
    for i in range(n_parents):
        conn.execute(f"INSERT INTO {p} VALUES (?, ?, ?, ?)", (i + 1, names[i], rng.choice(dom["pcat_vals"]), ages[i]))
    for j in range(rng.randint(25, 45)):
        conn.execute(f"INSERT INTO {c} VALUES (?, ?, ?, ?)",
                     (j + 1, rng.randint(1, n_parents), rng.randint(5, 500), rng.choice(dom["ccat_vals"])))
    conn.commit()
    conn.close()
    return names


def candidate_questions(dom, names, rng):
    """One random instance of each question type: (question, gold_sql)."""
    p, c, fk = dom["parent"], dom["child"], dom["fk"]
    pcat, pnum, cnum, ccat = dom["pcat"], dom["pnum"], dom["cnum"], dom["ccat"]
    cat, ccat_val = rng.choice(dom["pcat_vals"]), rng.choice(dom["ccat_vals"])
    name, k, n, t = rng.choice(names), rng.choice([2, 3, 5]), rng.choice([1, 2, 3]), rng.choice([100, 200, 300])
    return [
        (f"How many {p} have {pcat} equal to {cat}?",
         f"SELECT COUNT(*) FROM {p} WHERE {pcat} = '{cat}'"),
        (f"What is the average {pnum} of {p} with {pcat} {cat}?",
         f"SELECT AVG({pnum}) FROM {p} WHERE {pcat} = '{cat}'"),
        (f"What is the largest {cnum} among {c} with {ccat} {ccat_val}?",
         f"SELECT MAX({cnum}) FROM {c} WHERE {ccat} = '{ccat_val}'"),
        (f"What is the total {cnum} across all {c} of the {p} named {name}?",
         f"SELECT SUM({c}.{cnum}) FROM {c} JOIN {p} ON {c}.{fk} = {p}.id WHERE {p}.name = '{name}'"),
        (f"For each {pcat}, how many {p} are there?",
         f"SELECT {pcat}, COUNT(*) FROM {p} GROUP BY {pcat}"),
        (f"List the names of the {k} {p} with the highest {pnum}.",
         f"SELECT name FROM {p} ORDER BY {pnum} DESC LIMIT {k}"),
        (f"Which {p} have more than {n} {c}? List their names.",
         f"SELECT {p}.name FROM {p} JOIN {c} ON {c}.{fk} = {p}.id GROUP BY {p}.id HAVING COUNT(*) > {n}"),
        (f"How many {c} have {ccat} {ccat_val} and {cnum} above {t}?",
         f"SELECT COUNT(*) FROM {c} WHERE {ccat} = '{ccat_val}' AND {cnum} > {t}"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-dbs", type=int, default=20)
    ap.add_argument("--per-db", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "dbs").mkdir(parents=True, exist_ok=True)

    items = []
    for i in range(args.n_dbs):
        dom = DOMAINS[i % len(DOMAINS)]
        db_id = f"s{args.seed}_db{i}"
        db_file = out / "dbs" / f"{db_id}.sqlite"
        names = make_db(db_file, dom, rng)

        seen = set()
        for _ in range(200):  # keep drawing until we have enough good, distinct questions
            if len(seen) >= args.per_db:
                break
            question, gold_sql = rng.choice(candidate_questions(dom, names, rng))
            if question in seen or not usable_gold(db_file, gold_sql):
                continue
            seen.add(question)
            items.append({"id": f"{db_id}_q{len(seen)}", "db_path": f"dbs/{db_id}.sqlite",
                          "question": question, "gold_sql": gold_sql})

    (out / "items.jsonl").write_text("\n".join(json.dumps(it) for it in items) + "\n")
    print(f"wrote {len(items)} items over {args.n_dbs} databases to {out}")


if __name__ == "__main__":
    main()
