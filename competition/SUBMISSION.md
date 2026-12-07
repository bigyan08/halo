# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius
- Team lead: @bigyan08
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Qwen3-4B (thinking off) to write SQLite queries from a schema and a question. Step 1 is LoRA SFT with Halo
on 13,434 rows: 6,576 Spider train rows and 6,858 synthetic rows written by DeepSeek-V4.1-Flash and gpt-oss-120b on Nebius, each kept only if
other models reached the same answer by execution. Step 2 is offline GRPO (`grpo/offline`) on 8 sampled answers per prompt with an execution
reward. Step 3 is a short rejection-sampling SFT on the model's own correct, single-block answers, which removes most of the rambling GRPO introduced. Step 4 mixes the weights 80% tuned and 20% base (`sqlrl/blend_weights.py`), which gives back part of the instruction following that training cost. The reward had a loophole, answers that match by luck, found by re-running answers on copies of each database with rows deleted
(2.2% of correct answers); the reward now needs a match on the copies as well. Code is in `sqlrl/`, recipes in `competition/configs/`.

## Result

Execution accuracy on Spider dev (961 questions), Qwen3-4B thinking off, 1x H100, vLLM 0.32.0, temperature 0.6, eval seeds 0 1 2, training seed 42:

| Model | Spider dev | Fresh items (200) | Avg tokens (Spider dev) |
|---|---|---|---|
| Qwen3-4B | 0.651 | 0.938 | 31.8 |
| + SFT | 0.687 | 0.933 (no gain) | 34.5 |
| + SFT + GRPO round 1 | 0.740 | 0.990 | 108 |
| + rejection-sampling SFT (not blended) | 0.752 | 0.992 | 53.4 |
| + blend a = 0.8 (**submitted**, one merged checkpoint) | 0.747 | 0.988 | 40.7 |

Accuracy that must also hold on two copies of each database with rows deleted (our own check, partly used in the GRPO reward): base 0.621, submitted 0.733.

## How to reproduce

```bash
MODEL=Bigyan08/qwen3-4b-sql-halo EVAL_REPO=Bigyan08/sqlrl-spider-dev-eval bash competition/run_eval.sh   # 3 seeds on Spider dev, about 3 minutes on one H100
```

Training and evaluation ran on Modal (1x H100). The exact commands, in order, are in `competition/LOG.md`. SFT took 901 s; rebuilding the unblended model end to end with `competition/reproduce.sh` took 6,159 s (103 min). A second full rebuild on Dec 7, with the data downloaded from the Hugging Face dataset repo and the blend stage included, took 6,158 s and scored 0.752 (unblended) and 0.743 (blend) on Spider dev, against 0.752 and 0.747 for the submitted models.

## What it builds on

- Spider (Yu et al., 2018, CC-BY-SA-4.0), databases via the Hugging Face mirror HAL-9001/spider-databases
- Qwen/Qwen3-4B (Qwen team, Apache-2.0), the base model

## Limits

- 3.4% of the unblended model's answers ramble past the SQL (over 150 tokens, 10.4% before step 3) and are mostly wrong; not counted for the blend, whose answers average 41 tokens (base 32). MMLU is about 2 points below base (0.629 vs 0.647 on 1,500 questions, paired 95% interval -3.1 to -0.6); IFEval, GSM8K and tool use show no drop the paired intervals separate from zero (IFEval -0.6, interval -3.9 to +2.8; an earlier single run read -2.4).
- SFT alone gave no gain on fresh items; GRPO did. The fresh generator is small (22 templates).
- GRPO prompts came from the SFT training set. A second GRPO round with a zero reward for rambling was worse and is not used. The step-3 accuracy gain over GRPO alone is small (+1.2 points).
- Not verified: the current output terms of the Nebius-hosted generator models (the license files of the three models were read).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @bigyan08, 2026-12-04
