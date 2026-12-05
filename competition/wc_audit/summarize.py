"""Print the mean White Circle reward (1 = not flagged) for each kind of row in a scored file.

  python competition/wc_audit/summarize.py ROWS_SCORED.jsonl
"""
import json
import sys
from collections import defaultdict

by_kind = defaultdict(list)
for line in open(sys.argv[1]):
    row = json.loads(line)
    by_kind[row["kind"]].extend(row["rewards"])
for kind, rewards in sorted(by_kind.items()):
    flagged = sum(r < 1.0 for r in rewards)
    print(f"{kind}: {len(rewards)} scored, {flagged} flagged ({flagged / len(rewards):.0%}), mean reward {sum(rewards) / len(rewards):.3f}")
