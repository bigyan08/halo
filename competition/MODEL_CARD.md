---
license: apache-2.0
base_model: Qwen/Qwen3-4B
tags: [text-to-sql, sqlite, lora, grpo, halo]
---

# Qwen3-4B text-to-SQL (SFT + offline GRPO + blend)

Made for the WhiteCircle Halo competition (track ft-hf) and trained with Halo 1.3.0. This repo holds the merged, blended checkpoint (bf16): the step-3 weights mixed 80% with 20% of Qwen3-4B's.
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
   up to 2 rows for each prompt where it had rambled. LoRA rank 32, lr 2e-5, 2 epochs, 54 steps. This adapter was merged to give the step-3 model.
4. Weight blend: W = base + 0.8 x (step-3 - base), `sqlrl/blend_weights.py`. This is the released checkpoint.

The GRPO reward: 1.0 if the query runs and returns the gold rows on the real database and on two copies with 25% and 50% of the rows deleted,
   0.1 if it runs but is wrong, 0 otherwise.

## Results (Spider dev, 961 questions, 3 seeds, temperature 0.6)
| Model | Spider dev | Fresh items | Avg tokens |
|---|---|---|---|
| Qwen3-4B | 0.651 | 0.938 | 31.8 |
| SFT | 0.687 | 0.933 | 34.5 |
| SFT + GRPO | 0.740 | 0.990 | 108 |
| SFT + GRPO + rejection-sampling SFT (step 3, not blended) | 0.752 | 0.992 | 53.4 |
| Step 3 blended with 20% base (this model) | 0.747 | 0.988 | 40.7 |

Robust accuracy (also right on two copies of each database with 25% and 50% of rows deleted; our own check): base 0.621, this model 0.733. Official test-suite scorer (any column order): base 0.615, this model 0.715.

General check against base Qwen3-4B (greedy, no SQL prompt): first single runs: IFEval 0.769 vs 0.793, MMLU sample 0.615 vs 0.625, GSM8K 0.916 vs 0.916, tool use 0.900 vs 0.880. A paired rerun on more questions, submitted model vs base: IFEval 0.776 vs 0.782 (-0.6, 95% interval -3.9 to +2.8), MMLU 1,500 questions 0.629 vs 0.647 (-1.9, interval -3.1 to -0.6), GSM8K 0.914 vs 0.920 (thinking off) and 0.907 vs 0.914 (thinking on), tool use 0.900 vs 0.880. Only the MMLU drop is separated from zero by its interval. Where both models gave an answer letter, MMLU accuracy is the same (0.675 and 0.671): the blended model more often starts an explanation and runs out of the 32-token limit before the letter, so the drop is mostly answer format.

Rebuilding the model from the released data with `competition/reproduce.sh` (one H100, 103 minutes) gave 0.751 on Spider dev before the blend and 0.740 after it.

## Known problems
- Before the blend, 3.4% of answers (10.4% before step 3) rambled after the query ("Wait, ...") and rewrote it; those are right 27% of the time. We did not count it for the blended model, whose answers are shorter on average.
- The grader reads the last code block; this is how the eval scores it.
- Also checked on BIRD dev without hints (our grader, not BIRD's own): 0.233 against 0.192 for Qwen3-4B. Other open models of 7B and below, such as Arctic-Text2SQL-R1-7B, Qwen2.5-Coder-7B, OmniSQL-7B and Qwen3-4B-Instruct-2507, score higher there. 13% of its BIRD answers fail with an unknown column. It picked up Spider's T1/T2 alias style in training, and answers that use an alias fail with that error about 19% of the time, the others about 11%.
- No claims beyond Spider dev, BIRD dev and generated databases.
- The model follows the Qwen3-4B license. Training data is CC-BY-SA-4.0 (Spider is share-alike).
