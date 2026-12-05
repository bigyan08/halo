---
license: cc-by-sa-4.0
tags: [text-to-sql, sqlite, synthetic]
---

# Text-to-SQL SFT data (Spider train + verified synthetic rows)

Draft card for the Hugging Face dataset repo. Made for the WhiteCircle Halo competition (track ft-hf). Nothing is published yet.
Licensed CC-BY-SA-4.0 as a whole, because Spider is share-alike.

## Contents
- `train.jsonl`: 13,434 chat rows (system, user, assistant), the exact SFT input. `provenance.jsonl`: one line per row with its source,
  the generating model and the verifying models.
- 6,576 rows from Spider train (databases: HAL-9001/spider-databases mirror; `train_others` was not used).
- 6,858 synthetic rows. A generator model read a Spider train database (schema and sample rows) and wrote questions with SQL.
  Generators: deepseek-ai/DeepSeek-V4.1-Flash-1017 (4,052 rows kept of 4,432 candidates) and openai/gpt-oss-120b (3,559 of 4,450), both on Nebius Token Factory.
  MiniMaxAI/MiniMax-M3 only voted as a verifier. A row is kept if its SQL runs, returns at least one row and is not a constant,
  and both of the other two models, given only the question, reach the same result (every one of the 7,611 kept candidates has two verifiers). Total spend $8.42 of the $25 cap.
- Also planned for the repo: Spider dev items (961) and the fresh-item generator output (seed 1000, 200 items), the evaluation sets.

## Cleaning
Removed from both sources: 6 exact and 80 near-duplicate questions against Spider dev and the fresh sets (word-set Jaccard 0.7 or more),
and 759 repeated rows. Fresh seeds 1000-1004 and Spider dev databases are never in the training data.

## Known issues
- About 1,300 rows share 0.5 to 0.7 word overlap with some eval question: below the cut-off, but similar phrasing.
- Synthetic rows follow the generators' style and the structure mix in `competition/results/sft_data_report.json`.
- Spider SQL uses T1/T2 aliases; the SFT model copies that style, which may cost accuracy (a hypothesis, not tested).
- Licenses of the models that touched the data (read from their license files, not legal advice): DeepSeek-V4.1-Flash-1017 is MIT and
  gpt-oss-120b is Apache-2.0 with a usage policy that only asks users to follow the law; neither restricts using outputs to train other models.
  MiniMax-M3 has the MiniMax Community License (non-commercial grant, commercial use needs a "Built with MiniMax M3" notice and a one-time
  notice if revenue is under $20M); it does not mention outputs or datasets, and no row text came from it, only agreement votes.
  Rows were generated through Nebius Token Factory; its current terms on output ownership could not be read, and we did not check whether
  zero data retention was on.

Code: `sqlrl/gen_synthetic.py`, `sqlrl/build_sft_data.py`.
