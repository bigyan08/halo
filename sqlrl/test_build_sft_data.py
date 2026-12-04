"""Tests for the SFT assembly rules. Run: python -m pytest test_build_sft_data.py -p no:cacheprovider"""
from build_sft_data import filter_rows, words


def row(q, sql="SELECT 1 FROM t", db="d1", source="synthetic"):
    return {"question": q, "gold_sql": sql, "db_path": db, "source": source}


def run(rows, eval_questions):
    return filter_rows(rows, {words(q) for q in eval_questions}, {q.strip().lower() for q in eval_questions})


def test_exact_and_near_eval_questions_are_removed():
    kept, removed = run([row("How many singers do we have?"), row("How many singers do we have"),
                         row("List the names of all stadiums in Texas.")],
                        ["How many singers do we have?"])
    assert [r["question"] for r in kept] == ["List the names of all stadiums in Texas."]
    assert removed["exact_eval"] == 1 and removed["near_eval"] == 1


def test_different_question_is_kept():
    kept, removed = run([row("What is the average age of students per major?")], ["How many singers do we have?"])
    assert len(kept) == 1 and sum(removed.values()) == 0


def test_same_words_on_same_database_are_removed_any_source():
    rows = [row("Show names of singers older than 30", "SELECT name FROM s WHERE age > 30", source="spider_train"),
            row("Of singers older than 30 show names", "SELECT name FROM s WHERE age > 30 ", source="spider_train"),
            row("Show names of singers older than 30", "SELECT name FROM s WHERE age > 30", db="d2")]  # other db: kept
    kept, removed = run(rows, [])
    assert len(kept) == 2 and removed["repeat_in_train"] == 1


def test_synthetic_repeating_known_sql_is_removed_but_spider_paraphrase_is_kept():
    rows = [row("Show names of singers older than 30", "SELECT name FROM s WHERE age > 30", source="spider_train"),
            row("Which singers are over thirty? Names only.", "select name from s where age > 30;", source="spider_train"),
            row("List singer names for age above 30", "SELECT name FROM s WHERE age > 30", source="synthetic")]
    kept, removed = run(rows, [])
    assert [r["source"] for r in kept] == ["spider_train", "spider_train"] and removed["repeat_in_train"] == 1
