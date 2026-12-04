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

# Each domain = three tables in a chain: parent <- child <- grand (each row points to one above it).
DOMAINS = [
    dict(parent="customers", pcat="city", pcat_vals=["Paris", "Lima", "Oslo", "Cairo", "Seoul"], pnum="age",
         child="orders", fk="customer_id", cnum="amount", ccat="status", ccat_vals=["paid", "pending", "refunded"],
         grand="order_items", gfk="order_id", gnum="quantity", gcat="product", gcat_vals=["pen", "lamp", "desk", "mug"]),
    dict(parent="students", pcat="major", pcat_vals=["physics", "history", "biology", "law", "music"], pnum="age",
         child="enrollments", fk="student_id", cnum="credits", ccat="term", ccat_vals=["fall", "spring", "summer"],
         grand="grades", gfk="enrollment_id", gnum="score", gcat="kind", gcat_vals=["exam", "essay", "lab"]),
    dict(parent="employees", pcat="dept", pcat_vals=["sales", "legal", "ops", "design"], pnum="age",
         child="shifts", fk="employee_id", cnum="hours", ccat="day", ccat_vals=["mon", "tue", "wed", "thu"],
         grand="tasks", gfk="shift_id", gnum="minutes", gcat="priority", gcat_vals=["low", "medium", "high"]),
    dict(parent="authors", pcat="country", pcat_vals=["Chile", "Japan", "Kenya", "Spain", "Ghana"], pnum="age",
         child="books", fk="author_id", cnum="pages", ccat="genre", ccat_vals=["novel", "poetry", "essay"],
         grand="reviews", gfk="book_id", gnum="rating", gcat="site", gcat_vals=["web", "print", "radio"]),
    dict(parent="drivers", pcat="region", pcat_vals=["north", "south", "east", "west"], pnum="age",
         child="trips", fk="driver_id", cnum="distance", ccat="kind", ccat_vals=["standard", "shared", "premium"],
         grand="stops", gfk="trip_id", gnum="wait", gcat="zone", gcat_vals=["a", "b", "c"]),
    dict(parent="members", pcat="branch", pcat_vals=["central", "harbor", "uptown", "campus"], pnum="age",
         child="loans", fk="member_id", cnum="fee", ccat="media", ccat_vals=["book", "dvd", "game"],
         grand="renewals", gfk="loan_id", gnum="days", gcat="channel", gcat_vals=["desk", "phone", "online"]),
]


def make_db(path, dom, rng, n_parents=12):
    """Build one small SQLite db with random data. Returns the parent names.
    At least three parents get no child rows, so "has no ..." questions have an answer."""
    p, c, g = dom["parent"], dom["child"], dom["grand"]
    names = rng.sample(FIRST_NAMES, n_parents)  # unique names
    ages = rng.sample(range(18, 80), n_parents)  # unique ages, so "top 3" has no ties
    active_parents = rng.sample(range(1, n_parents + 1), n_parents - 3)
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(f"CREATE TABLE {p} (id INTEGER PRIMARY KEY, name TEXT, {dom['pcat']} TEXT, {dom['pnum']} INTEGER)")
    conn.execute(f"CREATE TABLE {c} (id INTEGER PRIMARY KEY, {dom['fk']} INTEGER REFERENCES {p}(id), "
                 f"{dom['cnum']} INTEGER, {dom['ccat']} TEXT)")
    conn.execute(f"CREATE TABLE {g} (id INTEGER PRIMARY KEY, {dom['gfk']} INTEGER REFERENCES {c}(id), "
                 f"{dom['gnum']} INTEGER, {dom['gcat']} TEXT)")
    for i in range(n_parents):
        conn.execute(f"INSERT INTO {p} VALUES (?, ?, ?, ?)", (i + 1, names[i], rng.choice(dom["pcat_vals"]), ages[i]))
    n_children = rng.randint(25, 45)
    for j in range(n_children):
        conn.execute(f"INSERT INTO {c} VALUES (?, ?, ?, ?)",
                     (j + 1, rng.choice(active_parents), rng.randint(5, 500), rng.choice(dom["ccat_vals"])))
    for k in range(rng.randint(40, 70)):
        conn.execute(f"INSERT INTO {g} VALUES (?, ?, ?, ?)",
                     (k + 1, rng.randint(1, n_children), rng.randint(1, 100), rng.choice(dom["gcat_vals"])))
    conn.commit()
    conn.close()
    return names


def candidate_questions(dom, names, rng):
    """One random instance of each question type: (kind, question, gold_sql, tie_sql or None).
    tie_sql lists the top two sort values; if they are equal the question has no single answer."""
    p, c, g, fk, gfk = dom["parent"], dom["child"], dom["grand"], dom["fk"], dom["gfk"]
    pcat, pnum, cnum, ccat = dom["pcat"], dom["pnum"], dom["cnum"], dom["ccat"]
    gnum, gcat = dom["gnum"], dom["gcat"]
    cat, ccat_val, gcat_val = rng.choice(dom["pcat_vals"]), rng.choice(dom["ccat_vals"]), rng.choice(dom["gcat_vals"])
    other_val = rng.choice([v for v in dom["ccat_vals"] if v != ccat_val])
    name, k, n, t = rng.choice(names), rng.choice([2, 3, 5]), rng.choice([1, 2, 3]), rng.choice([100, 200, 300])
    total_t, lo, width = rng.choice([500, 1000, 1500]), rng.choice([50, 100, 200]), rng.choice([100, 150, 200])
    one = c[:-1]  # every child table name is a plural noun
    pc = f"{p} JOIN {c} ON {c}.{fk} = {p}.id"  # parent joined to child
    cg = f"{g} JOIN {c} ON {g}.{gfk} = {c}.id JOIN {p} ON {c}.{fk} = {p}.id"  # grand joined up to parent
    with_val = lambda v: f"SELECT {p}.name FROM {pc} WHERE {c}.{ccat} = '{v}'"
    return [
        ("count_where", f"How many {p} have {pcat} equal to {cat}?",
         f"SELECT COUNT(*) FROM {p} WHERE {pcat} = '{cat}'", None),
        ("avg_where", f"What is the average {pnum} of {p} with {pcat} {cat}?",
         f"SELECT AVG({pnum}) FROM {p} WHERE {pcat} = '{cat}'", None),
        ("max_where", f"What is the largest {cnum} among {c} with {ccat} {ccat_val}?",
         f"SELECT MAX({cnum}) FROM {c} WHERE {ccat} = '{ccat_val}'", None),
        ("sum_join", f"What is the total {cnum} across all {c} of the {p} named {name}?",
         f"SELECT SUM({c}.{cnum}) FROM {pc} WHERE {p}.name = '{name}'", None),
        ("group_count", f"For each {pcat}, how many {p} are there?",
         f"SELECT {pcat}, COUNT(*) FROM {p} GROUP BY {pcat}", None),
        ("topk_names", f"List the names of the {k} {p} with the highest {pnum}.",
         f"SELECT name FROM {p} ORDER BY {pnum} DESC LIMIT {k}", None),
        ("having_count", f"Which {p} have more than {n} {c}? List their names.",
         f"SELECT {p}.name FROM {pc} GROUP BY {p}.id HAVING COUNT(*) > {n}", None),
        ("count_two_conditions", f"How many {c} have {ccat} {ccat_val} and {cnum} above {t}?",
         f"SELECT COUNT(*) FROM {c} WHERE {ccat} = '{ccat_val}' AND {cnum} > {t}", None),
        ("join3_sum", f"What is the total {gnum} of all {g} that belong to {c} of {p} with {pcat} {cat}?",
         f"SELECT SUM({g}.{gnum}) FROM {cg} WHERE {p}.{pcat} = '{cat}'", None),
        ("no_children", f"How many {p} have no {c} at all?",
         f"SELECT COUNT(*) FROM {p} WHERE id NOT IN (SELECT {fk} FROM {c})", None),
        ("above_average", f"List the names of {p} whose {pnum} is above the average {pnum} of all {p}.",
         f"SELECT name FROM {p} WHERE {pnum} > (SELECT AVG({pnum}) FROM {p})", None),
        ("top_total", f"Which of the {p} has the highest total {cnum} across their {c}? Give the name.",
         f"SELECT {p}.name FROM {pc} GROUP BY {p}.id ORDER BY SUM({c}.{cnum}) DESC LIMIT 1",
         f"SELECT SUM({c}.{cnum}) AS s FROM {pc} GROUP BY {p}.id ORDER BY s DESC LIMIT 2"),
        ("distinct_count", f"How many different {pcat} values appear among {p} that have at least one {one}?",
         f"SELECT COUNT(DISTINCT {p}.{pcat}) FROM {pc}", None),
        ("avg_per_group", f"For each {pcat}, what is the average {cnum} of the {c} of {p} in that {pcat}?",
         f"SELECT {p}.{pcat}, AVG({c}.{cnum}) FROM {pc} GROUP BY {p}.{pcat}", None),
        ("except", f"List the names of {p} that have at least one {one} with {ccat} {ccat_val} but none with {ccat} {other_val}.",
         f"{with_val(ccat_val)} EXCEPT {with_val(other_val)}", None),
        ("intersect", f"List the names of {p} that have at least one {one} with {ccat} {ccat_val} and at least one with {ccat} {other_val}.",
         f"{with_val(ccat_val)} INTERSECT {with_val(other_val)}", None),
        ("group_having_sum", f"Which {pcat} values have a total {cnum} above {total_t} across the {c} of their {p}? List only the {pcat} values.",
         f"SELECT {p}.{pcat} FROM {pc} GROUP BY {p}.{pcat} HAVING SUM({c}.{cnum}) > {total_t}", None),
        ("above_average_child", f"How many {c} have a {cnum} above the average {cnum} of all {c}?",
         f"SELECT COUNT(*) FROM {c} WHERE {cnum} > (SELECT AVG({cnum}) FROM {c})", None),
        ("max_per_group", f"For each {ccat}, what is the largest {cnum}?",
         f"SELECT {ccat}, MAX({cnum}) FROM {c} GROUP BY {ccat}", None),
        ("owner_of_max", f"Which of the {p} owns the {c} with the highest {cnum}? Give the name.",
         f"SELECT {p}.name FROM {pc} ORDER BY {c}.{cnum} DESC LIMIT 1",
         f"SELECT {cnum} FROM {c} ORDER BY {cnum} DESC LIMIT 2"),
        ("grand_join_count", f"How many {g} with {gcat} {gcat_val} belong to {c} with {ccat} {ccat_val}?",
         f"SELECT COUNT(*) FROM {g} JOIN {c} ON {g}.{gfk} = {c}.id WHERE {g}.{gcat} = '{gcat_val}' AND {c}.{ccat} = '{ccat_val}'",
         None),
        ("between", f"How many {c} have a {cnum} between {lo} and {lo + width}?",
         f"SELECT COUNT(*) FROM {c} WHERE {cnum} BETWEEN {lo} AND {lo + width}", None),
    ]


def has_single_answer(db_file, tie_sql):
    """False if the top two sort values are equal, since the question would then have several answers."""
    if tie_sql is None:
        return True
    rows = run_sql(db_file, tie_sql)
    return not (rows and len(rows) == 2 and rows[0][0] == rows[1][0])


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
            kind, question, gold_sql, tie_sql = rng.choice(candidate_questions(dom, names, rng))
            if question in seen or not usable_gold(db_file, gold_sql) or not has_single_answer(db_file, tie_sql):
                continue
            seen.add(question)
            items.append({"id": f"{db_id}_q{len(seen)}", "db_path": f"dbs/{db_id}.sqlite", "kind": kind,
                          "question": question, "gold_sql": gold_sql})

    (out / "items.jsonl").write_text("\n".join(json.dumps(it) for it in items) + "\n")
    print(f"wrote {len(items)} items over {args.n_dbs} databases to {out}")


if __name__ == "__main__":
    main()
