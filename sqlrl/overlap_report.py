"""How close are training questions to each eval set? Word-set Jaccard, nearest training question per eval question.

  python sqlrl/overlap_report.py --train sft/train.jsonl --eval NAME=items.jsonl [--eval ...]
Prints, for each eval set, the number of eval questions whose nearest training question has Jaccard >= 0.5, 0.6, 0.7 or is identical.
"""
import argparse
import json
import re


def words(text):
    return frozenset(re.findall(r"[a-z0-9_]+", text.lower()))


def train_questions(path):
    for line in open(path):
        content = json.loads(line)["messages"][1]["content"]
        yield content.split("Question:")[-1].strip()


def eval_questions(path):
    return [json.loads(line)["question"] for line in open(path) if line.strip()]


def nearest(question_words, train_sets):
    best = 0.0
    for t in train_sets:
        inter = len(question_words & t)
        if inter:
            best = max(best, inter / len(question_words | t))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", action="append", required=True, help="NAME=path")
    args = ap.parse_args()
    train_sets = [words(q) for q in train_questions(args.train)]
    print(f"training questions: {len(train_sets)}")
    for spec in args.eval:
        name, path = spec.split("=", 1)
        qs = eval_questions(path)
        scores = [nearest(words(q), train_sets) for q in qs]
        row = {t: sum(s >= t for s in scores) for t in (0.5, 0.6, 0.7)}
        exact = sum(s >= 1.0 for s in scores)
        print(f"{name}: {len(qs)} questions; nearest training question Jaccard >=0.5: {row[0.5]}, >=0.6: {row[0.6]}, "
              f">=0.7: {row[0.7]}, identical word sets: {exact}; mean nearest {sum(scores) / len(scores):.2f}")


if __name__ == "__main__":
    main()
