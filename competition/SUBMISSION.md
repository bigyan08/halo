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
reward. The reward had a loophole, answers that match by luck, found by re-running answers on copies of each database with rows deleted
(2.2% of correct answers); the reward now needs a match on the copies as well. Code is in `sqlrl/`, recipes in `competition/configs/`.

## Result

Execution accuracy on Spider dev (961 questions), Qwen3-4B thinking off, 1x H100, vLLM 0.32.0, temperature 0.6, eval seeds 0 1 2, training seed 42:

| Model | Spider dev | Fresh items (200) | Avg tokens (Spider dev) |
|---|---|---|---|
| Qwen3-4B | 0.649 | 0.938 | 31.7 |
| + SFT | 0.688 | 0.933 (no gain) | 34.6 |
| + SFT + GRPO round 1 (final) | 0.745 | 0.990 | 120.9 |

The final model was measured as the SFT-merged model plus the GRPO adapter served together; a clean eval of one merged checkpoint is still to do.

## How to reproduce

```bash
# not final yet: run.command in submission.yaml is empty until the data and model are on Hugging Face
```

Training and evaluation ran on Modal (1x H100). The exact commands, in order, are in `competition/LOG.md`. SFT took 901 s, GRPO round 1 about 1 hour.

## What it builds on

- Spider (Yu et al., 2018, CC-BY-SA-4.0), databases via the Hugging Face mirror HAL-9001/spider-databases
- Qwen/Qwen3-4B (Qwen team, Apache-2.0), the base model

## Limits

- About 12% of final answers ramble past the SQL (over 150 tokens) and are mostly wrong; average answer length went from 32 to 121 tokens.
- SFT alone gave no gain on fresh items; GRPO did. The fresh generator is small (22 templates).
- GRPO prompts came from the SFT training set. A second GRPO round with a length rule was worse and is not used.
- Not verified yet: source and license of the demo database, output terms of the generator models, a clean eval of the merged final checkpoint.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @bigyan08, 2026-12-04
