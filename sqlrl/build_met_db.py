"""Turn the Met Museum Open Access CSV (CC0) into a small normalised SQLite database.

  python sqlrl/build_met_db.py --csv MetObjects.csv --out met_open_access.sqlite [--n-objects 30000] [--seed 7]
Tables: departments, classifications, artists, objects, object_artists, object_tags.
A fixed-seed random sample of objects keeps the file small; every artist and tag of a sampled object is kept.
"""
import argparse
import csv
import random
import sqlite3
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)

SCHEMA = """
CREATE TABLE departments (department_id INTEGER PRIMARY KEY, name TEXT UNIQUE);
CREATE TABLE classifications (classification_id INTEGER PRIMARY KEY, name TEXT UNIQUE);
CREATE TABLE artists (artist_id INTEGER PRIMARY KEY, display_name TEXT, display_bio TEXT, nationality TEXT,
  begin_year INTEGER, end_year INTEGER, gender TEXT, wikidata_url TEXT);
CREATE TABLE objects (object_id INTEGER PRIMARY KEY, object_number TEXT, title TEXT, object_name TEXT,
  department_id INTEGER REFERENCES departments(department_id),
  classification_id INTEGER REFERENCES classifications(classification_id),
  accession_year INTEGER, object_date TEXT, begin_year INTEGER, end_year INTEGER, medium TEXT, dimensions TEXT,
  credit_line TEXT, culture TEXT, period TEXT, country TEXT, city TEXT,
  is_highlight INTEGER, is_public_domain INTEGER, gallery_number TEXT);
CREATE TABLE object_artists (object_id INTEGER REFERENCES objects(object_id), artist_id INTEGER REFERENCES artists(artist_id),
  role TEXT, PRIMARY KEY (object_id, artist_id, role));
CREATE TABLE object_tags (object_id INTEGER REFERENCES objects(object_id), tag TEXT, PRIMARY KEY (object_id, tag));
"""


def to_int(text):
    try:
        return int(float(text))
    except (ValueError, OverflowError):
        return None


def to_year(text):
    year = to_int(text)
    return year if year is not None and -10000 < year < 3000 else None


def split(text):
    return [part.strip() for part in text.split("|")] if text else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-objects", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if to_int(r["Object ID"]) is not None]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.n_objects]

    out = Path(args.out)
    out.unlink(missing_ok=True)
    db = sqlite3.connect(out)
    db.executescript(SCHEMA)
    departments, classifications, artists = {}, {}, {}
    for r in rows:
        dept, cls = r["Department"].strip(), r["Classification"].strip()
        if dept and dept not in departments:
            departments[dept] = len(departments) + 1
            db.execute("INSERT INTO departments VALUES (?, ?)", (departments[dept], dept))
        if cls and cls not in classifications:
            classifications[cls] = len(classifications) + 1
            db.execute("INSERT INTO classifications VALUES (?, ?)", (classifications[cls], cls))
        object_id = int(r["Object ID"])
        db.execute("INSERT INTO objects VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            object_id, r["Object Number"], r["Title"], r["Object Name"], departments.get(dept), classifications.get(cls),
            to_int(r["AccessionYear"][:4]), r["Object Date"], to_year(r["Object Begin Date"]), to_year(r["Object End Date"]),
            r["Medium"], r["Dimensions"], r["Credit Line"], r["Culture"], r["Period"], r["Country"], r["City"],
            int(r["Is Highlight"] == "True"), int(r["Is Public Domain"] == "True"), r["Gallery Number"]))
        # artist fields are parallel pipe-separated lists
        ids = split(r["Constituent ID"])
        fields = {k: split(r[k]) for k in ("Artist Role", "Artist Display Name", "Artist Display Bio", "Artist Nationality",
                                           "Artist Begin Date", "Artist End Date", "Artist Gender", "Artist Wikidata URL")}
        pick = lambda key, i: fields[key][i] if i < len(fields[key]) else ""
        for i, cid in enumerate(ids):
            artist_id = to_int(cid)
            if artist_id is None or not 0 < artist_id < 2**31:
                continue
            if artist_id not in artists:
                artists[artist_id] = True
                db.execute("INSERT INTO artists VALUES (?,?,?,?,?,?,?,?)", (
                    artist_id, pick("Artist Display Name", i), pick("Artist Display Bio", i), pick("Artist Nationality", i),
                    to_year(pick("Artist Begin Date", i)), to_year(pick("Artist End Date", i)), pick("Artist Gender", i),
                    pick("Artist Wikidata URL", i)))
            db.execute("INSERT OR IGNORE INTO object_artists VALUES (?,?,?)", (object_id, artist_id, pick("Artist Role", i)))
        for tag in dict.fromkeys(split(r["Tags"])):
            db.execute("INSERT OR IGNORE INTO object_tags VALUES (?,?)", (object_id, tag))
    db.commit()
    for table in ("departments", "classifications", "artists", "objects", "object_artists", "object_tags"):
        print(table, db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    db.execute("VACUUM")
    db.close()
    print(f"{out} {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
