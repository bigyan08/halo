---
license: apache-2.0
base_model: Qwen/Qwen3-4B
tags: [text-to-sql, sqlite, lora, grpo, halo]
---

# Qwen3-4B text-to-SQL (SFT + offline GRPO)

Made for the WhiteCircle Halo competition (track ft-hf) and trained with Halo 1.3.0. This repo holds the merged checkpoint (bf16).
Training data: Bigyan08/sqlrl-sft-data. Eval data: Bigyan08/sqlrl-spider-dev-eval. Code and logs: the `sqlrl/` and `competition/` folders of the submission repo.

## What it does
Given a SQLite schema and a question, it replies with one SQL query in a ```sql block. Use it with thinking off
(`enable_thinking: false`) and this system prompt: "You are a SQLite expert. Reply with a single SQL query in a ```sql code block and nothing else."
The user turn is `Database schema:\n<CREATE TABLE statements>\n\nQuestion: <question>`. The same prompt was used for training and evaluation (`sqlrl/prompts.py`).

## How it was trained
1. LoRA SFT (rank 32, alpha 64, all linear layers, lr 5e-5 cosine, 2 epochs, seed 42) on 13,434 rows, see the data card. 200 steps, 901 s on 1x H100.
2. Offline GRPO round 1: 1,882 mixed groups of 8 answers sampled from the SFT model, LoRA rank 32, lr 2e-5, KL 0.05. It stopped at step 666 of 941
   (time cap); the adapter from step 640 was merged.
3. Rejection-sampling SFT: 3,441 rows of the GRPO model's own answers that were correct (also on the row-deleted copies), had one code block and were short;
   up to 2 rows for each prompt where it had rambled. LoRA rank 32, lr 2e-5, 2 epochs, 54 steps. This adapter was merged to give the released checkpoint.
The GRPO reward: 1.0 if the query runs and returns the gold rows on the real database and on two copies with 25% and 50% of the rows deleted,
   0.1 if it runs but is wrong, 0 otherwise.

## Results (Spider dev, 961 questions, 3 seeds, temperature 0.6)
| Model | Spider dev | Fresh items | Avg tokens |
|---|---|---|---|
| Qwen3-4B | 0.651 | 0.938 | 31.8 |
| SFT | 0.688 | 0.933 | 34.6 |
| SFT + GRPO | 0.738 | 0.990 | 111.3 |
| SFT + GRPO + rejection-sampling SFT (this model, merged checkpoint) | 0.752 | 0.992 | 53.4 |

Robust accuracy (also right on two copies of each database with 25% and 50% of rows deleted; our own check): base 0.621, this model 0.739.

General check against base Qwen3-4B (greedy, no SQL prompt): IFEval 0.743 vs 0.793 (a five-point drop), MMLU sample 0.613 vs 0.625, GSM8K 0.908 vs 0.916, tool use 0.900 vs 0.880. Only the IFEval drop is clearly beyond sample noise.

Rebuilding the model from the released data with `competition/reproduce.sh` (one H100, 103 minutes) gave 0.751 on Spider dev.

## Known problems
- 3.4% of answers (10.4% before the last step) ramble after the query ("Wait, ...") and rewrite it; those are right 27% of the time.
- The grader reads the last code block; this is how the eval scores it.
- Tested on Spider dev and on generated databases. No claims beyond that.
- The model follows the Qwen3-4B license. Training data is CC-BY-SA-4.0 (Spider is share-alike).
