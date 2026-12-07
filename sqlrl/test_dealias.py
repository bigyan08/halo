from dealias_sql import dealias


def test_join_aliases_become_table_names():
    sql = "SELECT T1.name FROM singer AS T1 JOIN concert AS T2 ON T1.id = T2.singer_id WHERE T2.year > 2000"
    assert dealias(sql) == "SELECT singer.name FROM singer JOIN concert ON singer.id = concert.singer_id WHERE concert.year > 2000"


def test_self_join_is_left_alone():
    sql = "SELECT T1.name FROM people AS T1 JOIN people AS T2 ON T1.boss = T2.id"
    assert dealias(sql) == sql


def test_alias_reused_for_two_tables_is_left_alone():
    sql = "SELECT T1.a FROM x AS T1 WHERE T1.b IN (SELECT T1.b FROM y AS T1)"
    assert dealias(sql) == sql


def test_query_without_alias_is_unchanged():
    sql = "SELECT name FROM singer WHERE age > 3"
    assert dealias(sql) == sql
