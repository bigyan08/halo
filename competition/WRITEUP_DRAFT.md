# Fine-tuning Qwen3-4B for text-to-SQL with SFT and offline GRPO, and the reward loophole we found

Team lead: @bigyan08 (solo). Track: ft-hf (Qwen/Qwen3-4B). Best-use tracks entered: Modal, Nebius. Trained with Halo 1.3.0 for the WhiteCircle Halo Competition.

DRAFT. Placeholders in [brackets] are filled when the model, datasets and post are public. Every number below is in `competition/results/` or `competition/LOG.md`.

## What we did

We trained Qwen3-4B (thinking off) to answer a question about a SQLite database with one SQL query. Three LoRA steps (rank 32) and a weight blend:

1. SFT on 13,434 rows: 6,576 from Spider train and 6,858 synthetic rows.
2. Offline GRPO with a reward that runs the query and compares results.
3. A short rejection-sampling SFT on the GRPO model's own correct answers, to remove a side effect of step 2.
4. A weight blend: the submitted model is 80% of the step-3 weights and 20% of the base model's, which gives back some instruction following (see "Did it break anything else?"). We call the step-3 model without the blend "final".

Result on Spider dev (961 questions, 3 sampling seeds, temperature 0.6, one H100, same vLLM image and settings for every model):

| Model | Spider dev | Fresh items (200) | Avg tokens | Copy-checked accuracy |
|---|---|---|---|---|
| Qwen3-4B | 0.651 | 0.938 | 31.8 | 0.621 |
| + SFT | 0.687 | 0.933 | 34.5 | 0.665 |
| + SFT + GRPO | 0.740 | 0.990 | 108 | 0.729 |
| + rejection-sampling SFT (final, not blended) | 0.752 | 0.992 | 53.4 | 0.739 |
| + blend, a = 0.8 (**submitted**) | **0.747** | **0.988** | 40.7 | **0.733** |

Base to submitted model: +9.6 points on Spider dev, 95% interval +7.3 to +12.0 (paired bootstrap over questions). Base to final (not blended): +10.1, interval +7.6 to +12.6. The blend against final is -0.5, interval -1.4 to +0.4, so we cannot tell it from no change. Earlier runs of the same models gave 0.649, 0.688 and 0.738; the three-seed spread is about 0.01.

Greedy decoding gives nearly the same picture, and it is the setting most published numbers use. The three seeds agree within 0.2 points. Spider dev is 0.660 for base and 0.746 for the submitted model, a gain of 8.6 points with a 95% interval of +6.0 to +11.3. Fresh items are 0.932 and 0.997, and the official test-suite scorer gives 0.618 and 0.721. Sampling at 0.6 therefore neither inflates nor hides the gain. These are the numbers to hold beside published greedy results, with the caveats of 961 against 1,034 questions and our grader's column-order rule.

"Fresh items" are 200 questions on new small databases made by our own generator from a seed that was never used for training. "Copy-checked accuracy" counts an answer only if it is also right on two copies of each database with 50% and 25% of the rows deleted (explained below).

## Data

Spider train (6,576 rows after cleaning) plus 6,858 synthetic rows. For the synthetic rows, DeepSeek-V4.1-Flash-1017 or gpt-oss-120b read a Spider train database with sample rows and wrote new questions with SQL. A row was kept only if the SQL ran, returned rows that were not a constant, and both other models (including MiniMax-M3 as a pure verifier) reached the same result when given only the question. 8,882 candidates, 8,566 valid, 7,611 kept, 6,858 after cleaning. Every row records its generator and verifiers. Cost: $8.42 on Nebius Token Factory.

Cleaning removed 6 exact and 80 near-duplicate questions against Spider dev and the fresh sets (word-set Jaccard 0.7 or more) and 759 repeats. About 1,300 rows still share 0.5 to 0.7 word overlap with some eval question. Spider dev databases and the fresh seeds are never in the training data.

The whole set is released under CC-BY-SA-4.0, because Spider is share-alike. https://huggingface.co/datasets/Bigyan08/sqlrl-sft-data

Does the synthetic data matter? Two Spider-only SFT runs with the same recipe and seed. With 2 epochs (106 steps, half the compute of the full run) it scored 0.654 on Spider dev and 0.890 on fresh items. With 3.8 epochs (202 steps, the same steps as the full run) it scored 0.705 on Spider dev and 0.855 on fresh items. The full SFT (Spider plus synthetic rows, 200 steps) scored 0.687 and 0.933; base is 0.652 and 0.940. So at equal steps the synthetic rows do not help on Spider dev: Spider-only is 1.8 points better there, which is what training on Spider's own style would give. They help on the fresh items (0.933 against 0.855), where Spider-only SFT is worse than the base model. Our first reading, that the synthetic rows carry the Spider gain, came from the compute-confounded run and was wrong. We did not run the GRPO and rejection-sampling steps on the Spider-only model, so we do not know whether the final +10 points needs the synthetic rows.

## The reward and the loophole

The GRPO reward is 1.0 if the query runs read-only and returns the same rows as the gold query, 0.1 if it runs but returns something else, 0 otherwise. We sampled 8 answers for each of 4,000 prompts from the SFT model and audited the "correct" ones by re-running them on copies of each database with rows deleted.

545 of 24,618 correct answers (2.2%, in 243 of the 4,000 groups) stopped matching on a copy. They were right by luck. The clearest case drops a join the gold query needs (`SELECT Hometown FROM people ...` without joining `gymnast`), which works only because every person in that database is a gymnast. Others swap UNION for OR. Some are `LIMIT 1` queries that depend on tie order, which may be harmless; we did not separate those.

The old reward gave full credit to these, so training would have taught the model that skipping a join is fine. The fix: an answer gets 1.0 only if it also matches on both copies, otherwise 0.1. Tests for the fix are in `sqlrl/test_reward.py`.

Across models, the share of correct answers that were lucky fell from 4.6% for base to 3.3% after SFT, 1.4% after GRPO and 1.8% for the final model. Caveat: the copies we use to measure this are the same kind that set the reward, so the final number is partly in-sample. As an independent check we scored the same saved answers with the official test-suite scorer of Zhong et al. (2020), which runs each query on many generated copies of each database and accepts any column order: with three seeds on our 961 questions it gives 0.615 for base, 0.677 after SFT, 0.710 after GRPO, 0.725 for the final model and 0.715 for the submitted blend. That is +11.0 points from base to final and +10.0 to the submitted blend, so the gain does not depend on our own grader. The scorer's numbers are lower than our strict ones because its test databases catch more lucky answers; they are not comparable to numbers published on all 1,034 questions.

## Training

SFT: lr 5e-5 cosine, 2 epochs, packing at 4096, seed 42, 200 steps, 901 s on one H100.

GRPO (Halo `grpo/offline`, so no rollout server): 1,882 groups with mixed rewards, LoRA rank 32, lr 2e-5, KL 0.05, token-level `dapo` loss, z-normalised advantages. The schedule was 941 steps; the run hit our one-hour limit at step 666 and we used the step-640 adapter. That limit was our own mistake: we estimated about 117 steps because we counted groups, but the trainer makes one row per answer. It cost $3.95 instead of the $0.8 we expected.

GRPO side effect: about 10 to 12% of the model's answers started to ramble. They write a query, then "Wait, ...", and write another. The grader reads the last code block. These answers are right 27% of the time against 81% for short ones, and they cost tokens (108 per answer against 32 for base). The gain came from the clean answers: on the 750 Spider dev questions where the GRPO model never rambled, accuracy rose from 0.794 (SFT) to 0.847.

Round 2 (a failed fix): we sampled again from the GRPO model and gave rambling answers a zero reward. Rambling fell only from 10.5% to 7.4% and accuracy fell from 0.740 to 0.724 (paired difference -1.6 points, 95% interval -2.8 to -0.3). Grading the first code block instead of the last would not have helped either: in the stored failures the first block was correct in 1 of 29 two-block cases.

Step 3 (what worked): rejection-sampling SFT on 3,441 rows, which are the GRPO model's own answers that were correct (also on the copies), had exactly one code block and were short, with up to two rows for each prompt where it had rambled. LoRA, lr 2e-5, 54 steps, 254 s. Rambling answers fell from 10.4% to 2.7% of answers and tokens per answer from 108 to 49. Accuracy rose by +1.2 points over the GRPO model (95% interval +0.2 to +2.2), a small gain. Errors fell (72 to 37) but wrong answers rose (182 to 214): many rambling errors became short wrong answers.

## Failure analysis

- Spider uses T1/T2 aliases in its gold SQL. The SFT model copies that style and sometimes puts a column on the wrong alias or invents a column. We think this limits SFT; that is a hypothesis, not tested.
- On our generated databases the weak kinds for the base model were INTERSECT, EXCEPT and group-by-having-sum questions.

Error audit of the final model over 2,883 answers: 117 are execution errors, made up of 66 missing columns or tables, 31 syntax or incomplete queries and 14 ambiguous columns, and 594 run but are wrong. We read a random 45 of the 594, with one reader and one pass, so treat the shares as rough: 6 differ only in column order, 8 use a wrong value literal (`'Cat'` for `'cat'`, `'Left'` for `'L'`), 10 are quirks or ambiguity in Spider's gold query ("greater than any country" with `min`, a case-sensitive `!=` on a lower-cased literal), 3 lack a DISTINCT, 2 are LIMIT-with-ties, and 16 (36%) are real model mistakes such as the wrong table, column or join.

Column order matters for the score. Our grader requires the columns in the gold order; the official test-suite scorer accepts any column order. Ignoring order, accuracy is 0.696 for base, 0.725 for SFT, 0.770 after GRPO and 0.786 for the final model, against 0.651, 0.687, 0.740 and 0.752 under our strict grader. We kept the strict one as the headline because it was fixed before we saw results. Base to final is +10.1 points strict and +9.0 with column order ignored, so a small part of the gain is learning Spider's column-order habit.

## Did it break anything else?

General check, greedy decoding, no SQL prompt (samples: IFEval 541 prompts, MMLU 400, GSM8K 250, BFCL simple 100):

| | Qwen3-4B | Final (not blended) | Submitted (a = 0.8) |
|---|---|---|---|
| IFEval (strict) | 0.793 | 0.743 | 0.769 |
| MMLU sample | 0.625 | 0.613 | 0.615 |
| GSM8K, thinking off | 0.916 | 0.908 | 0.916 |
| GSM8K, thinking on | 0.900 | 0.872 | 0.896 |
| Tool use (BFCL simple, simplified checker) | 0.880 | 0.900 | 0.900 |

These were single runs. Instruction following looked five points lower for the unblended final model and 2.4 points lower for the submitted blend (0.793 to 0.769; IFEval has 541 prompts, standard error about 1.8 points). No SQL appeared in other tasks.

We then ran base and the submitted blend again on the same prompts, with more MMLU (1,500) and GSM8K (1,000) questions, and compared them prompt by prompt. The table gives blend minus base with 95% bootstrap intervals over prompts:

| | Base | Submitted | Difference |
|---|---|---|---|
| IFEval (strict, 541) | 0.782 | 0.776 | -0.6 [-3.9, +2.8] |
| MMLU (1,500) | 0.647 | 0.629 | -1.9 [-3.1, -0.6] |
| GSM8K, thinking off (1,000) | 0.920 | 0.914 | -0.6 [-2.0, +0.8] |
| GSM8K, thinking on (1,000) | 0.914 | 0.907 | -0.7 [-2.6, +1.1] |
| Tool use (BFCL simple, 100) | 0.880 | 0.900 | +2.0 [-3.0, +7.0] |

The IFEval drop did not repeat: base itself scored 0.793 in the first run and 0.782 in the second, so one run moves by about a point on its own. The one drop the interval separates from zero is MMLU, about two points. The blend's MMLU answers are also shorter (8 tokens against 14), so part of the gap may be answer format and not knowledge; we did not look into it.

With thinking on, SFT teaches the model to skip the thinking block: on the first 200 Spider dev questions (one seed) base used 954 tokens per answer at 0.610 accuracy and the SFT model 42 tokens at 0.610. We measured this on the SFT model only, not on the final model.

Can mixing the weights back toward the base model recover the instruction-following loss we saw in the first runs? We blended W(a) = base + a x (final - base) for four values of a and ran the same checks. The rule for picking one was written before any result: Spider dev within 1.0 point of the final model and fresh items at 0.98 or more, then the best IFEval, and only if it beat the final model's IFEval by 2.0 points.

| a | Spider dev | Fresh | IFEval | MMLU | GSM8K (think off) | GSM8K (think on) | BFCL |
|---|---|---|---|---|---|---|---|
| 1.0 (final) | 0.752 | 0.992 | 0.743 | 0.613 | 0.908 | 0.872 | 0.900 |
| 0.9 | 0.747 | 0.987 | 0.754 | 0.615 | 0.904 | 0.868 | 0.900 |
| 0.8 | 0.747 | 0.988 | 0.769 | 0.615 | 0.916 | 0.896 | 0.900 |
| 0.7 | 0.738 | 0.977 | 0.784 | 0.632 | 0.908 | 0.892 | 0.890 |
| 0.5 | 0.704 | 0.982 | 0.795 | 0.632 | 0.908 | 0.928 | 0.860 |
| Base | 0.651 | 0.938 | 0.793 | 0.625 | 0.916 | 0.900 | 0.880 |

The rule picks a = 0.8 (IFEval +2.6 over the final model), and that is the model we submit. What we give up: 0.5 points on Spider dev (not distinguishable from zero) and 1.0 point on the official test-suite scorer (0.725 to 0.715). What we get is small too: IFEval has 541 prompts, so +2.6 is about 1.4 standard errors, and GSM8K with thinking on recovers from 0.872 to 0.896. Each step toward the base model gives back about 1.5 points of IFEval, and at a = 0.7 and below the Spider score falls faster. The blend is one extra step in `competition/reproduce.sh` (`sqlrl/blend_weights.py`), and rebuilding it from the released data gave 0.740 on Spider dev (below).

## What the extra database copies catch

Checking an answer on other copies of the database is not new. Zhong et al. (2020) built the Spider test suites that way for evaluation, and Rai et al. (arXiv 2611.34363) put such a check inside the RL reward of a small model, on synthetic retail databases. We did not find an audit of how many wrong answers a given copy edit catches on real Spider queries, so we measured that.

We changed each of the 961 Spider dev gold queries in small ways (a DISTINCT added, `>` turned into `>=`, a JOIN turned into a LEFT JOIN, and so on) and kept the 1,252 changed queries that still gave the gold answer on the real database. The official test-suite databases, which add rows, call 432 of those wrong and 820 equivalent. For each kind of copy, we counted how many wrong ones it catches and how many equivalent ones it wrongly rejects (95% intervals from a bootstrap over questions):

| Copy | Catches wrong queries | Wrongly rejects equivalent ones |
|---|---|---|
| Rows deleted (our GRPO reward) | 6.0% [3.9, 8.3] | 5.9% [4.3, 7.5] |
| Rows duplicated (every fourth row twice) | 35.0% [30.4, 39.6] | 4.4% [3.0, 5.8] |
| Table order reversed | 1.4% [0.4, 2.6] | 0.2% |
| Deleted and duplicated together | 40.0% [35.5, 44.9] | 10.2% [8.2, 12.3] |

Duplicating rows catches about six times as many near-misses as deleting them, at no higher rate of wrong rejections. Most of that is the DISTINCT change, which makes up 271 of the 432 wrong queries, so the overall number leans on one kind of mistake. A JOIN turned into a LEFT JOIN is the other way round: deletion catches 18% of those and duplication 3%. Boundary mistakes (`>` against `>=`) are caught by neither (3 to 5%), because they need a row at the boundary value, which only the test suite's generated databases have. The mutations are our own single edits and the test suite is not perfect truth. Deleting rows exposes luck that depends on the exact rows, such as a constant answer or a lucky LIMIT. It is a partial guard and not an equivalence check, and the official test-suite scorer is the number to trust for correctness. The code is `sqlrl/fuzz_recall.py` and `sqlrl/fuzz_edit_recall.py`.

Does a stronger reward change the model? We rescored the same 4,000 groups of 8 sampled answers with the duplicate copy added: 1,081 answers (4.5% of those that had full credit before) lost it. We ran offline GRPO again with the same config and seed, changing only the rewards, and compared the step-640 checkpoint with the shipped round-1 model. Accuracy did not move beyond noise: Spider dev 0.733 against 0.740 (paired interval -1.9 to +0.5), official test-suite scorer 0.717 against 0.710 (per-seed means only, seed spread up to two points). The lucky share did move: among correct answers, 3.7% fail the duplicate copy against 5.3% for the shipped model (`sqlrl/lucky_share.py`; the three seeds share questions, so that interval is wider than the counts suggest). So at this scale the stronger reward cut the lucky answers by about a third and left accuracy where it was. It is one run with one seed, at round 1 only, and the submitted model is the original.

## How it compares with other models

We ran ten other open models and three hosted ones on the same prompt, the same graders and the same GPU as our own model. "Ours" below is the submitted, fine-tuned model; "Qwen3-4B (base)" is the same model before any training. Every difference is against the fine-tuned model (95% bootstrap interval over questions). Spider dev is the benchmark we trained for, and BIRD is not. Models answer with thinking off, at most 1,024 tokens, temperature 0.6 and three seeds, except the hosted ones (one seed, 4,096 tokens, as served).

| Model | Params | Spider dev (strict) | Difference | Test-suite scorer | BIRD, no hint | Tokens per answer |
|---|---|---|---|---|---|---|
| Arctic-Text2SQL-R1-7B | 7.6B | 0.760 | +1.3 [-0.9, +3.5] | 0.762 | 0.326 | 420 |
| **Ours (fine-tuned Qwen3-4B)** | 4.0B | **0.747** | | **0.715** | **0.233** | **41** |
| Qwen2.5-Coder-7B-Instruct | 7.6B | 0.740 | -0.7 [-2.8, +1.4] | 0.726 | 0.296 | 33 |
| OmniSQL-7B | 7.6B | 0.732 | -1.5 [-3.7, +0.7] | 0.700 | 0.285 | 415 |
| Qwen3-4B-Instruct-2507 | 4.0B | 0.708 | -4.0 [-6.4, -1.5] | 0.675 | 0.254 | 38 |
| flash-sqlite, run with our prompt | 2.2B | 0.702 | -4.5 [-6.7, -2.3] | 0.694 | 0.245 | 423 |
| Qwen3-4B (base) | 4.0B | 0.651 | -9.6 [-12.0, -7.3] | 0.615 | 0.192 | 32 |
| Qwen3-8B | 8.2B | 0.643 | -10.4 [-13.0, -7.8] | 0.627 | 0.220 | 37 |
| Qwen2.5-Coder-3B-Instruct | 3.1B | 0.643 | -10.4 [-12.6, -8.2] | 0.624 | 0.218 | 36 |
| Qwen3-1.7B | 1.7B | 0.539 | -20.8 | 0.514 | 0.137 | 44 |
| SmolLM3-3B | 3.1B | 0.506 | -24.1 | 0.484 | 0.110 | 42 |
| Phi-4-mini-instruct | 3.8B | 0.498 | -24.9 | 0.484 | 0.133 | 44 |
| DeepSeek-V4.1-Flash (hosted, one seed) | | 0.749 | +0.2 [-2.5, +2.8] | 0.697 | not run | 225 |
| Qwen3.8-27B (hosted, one seed) | 27B | 0.745 | -0.2 [-2.8, +2.2] | 0.707 | not run | 590 |
| gpt-oss-120b (hosted, one seed) | 117B | 0.699 | -4.8 [-7.6, -2.0] | 0.638 | not run | 156 |

On Spider dev the fine-tuned model is ahead of every general-purpose model of up to 8B parameters by 4 to 21 points. It is not separated from the three 7B SQL models or from the two hosted models that wrote part of its training data, since all those intervals include zero. It is behind in two places. On the official test-suite scorer, which accepts any column order and checks many generated databases, Arctic-R1-7B at 0.762 and Qwen2.5-Coder-7B at 0.726 are ahead of it. On BIRD with no hint four models beat it: Arctic by 9.4 points, Coder-7B by 6.3, OmniSQL by 5.2 and Qwen3-4B-Instruct-2507 by 2.1. That last one is a 4B model nobody trained for SQL, so a different starting point would have helped on BIRD. The fine-tuned model answers in about 41 tokens where Arctic, OmniSQL and flash-sqlite use 415 to 700, so it is about ten times cheaper to decode.

What to keep in mind: our strict grader is a few points kinder to a model trained on Spider's style than the test-suite scorer is, so the test-suite column is the fairer one. The specialist models ran with our prompt and not their own (none failed to produce SQL, so we think the handicap is small, but we did not test it). The hosted models ran one seed with a larger token limit. The comparison covers the models we chose, and parameter counts come from the Hub. The numbers are in `competition/results/cross_model_comparison.json`, and the table is made by `sqlrl/compare_models.py`.

## BIRD dev as a second benchmark

Spider is where we trained and mostly tested, so we also ran BIRD dev (the official dev set, 1,531 of its 1,534 questions after dropping three whose gold query returns nothing; 11 larger and messier databases). We use it for evaluation only and do not redistribute any BIRD file: the BIRD site says CC BY-SA 4.0 but the paper's datasheet says CC BY-NC 4.0, so we link to the official download. The protocol was written before the runs. The headline is the no-hint version, because our model was trained without hints; the version with BIRD's evidence hint is a second, labelled row. Same prompt as everywhere, temperature 0.6, 3 seeds, thinking off, up to 1,024 new tokens.

| | No hint (headline) | With hint |
|---|---|---|
| Qwen3-4B | 0.192 | 0.369 |
| Submitted model | 0.233 | 0.378 |
| Difference (paired, 95% interval) | +4.1 points (+2.5 to +5.7) | +0.9 points (-1.0 to +2.8) |

So the gain carries over to a second benchmark with no hints, but it is about half the gain on Spider, and with the hint we cannot tell the models apart. The absolute numbers are low and must not be set beside published BIRD results: our grader needs the gold column order, queries are limited to 30 seconds, the prompt carries no sample values, and published numbers use hints, greedy decoding and BIRD's own scorer. About 18 to 20% of answers from both models fail to run on these databases, against 4% on Spider dev, so much of the low score is execution errors on large schemas. We trained on none of BIRD's data. What those errors are is in the sections on what did not work and on the alias habit.

## A real database

To see the model on data it was never built around, we used the Metropolitan Museum of Art's Open Access collection metadata (CC0). We turned the one wide file into six tables (departments, classifications, artists, objects, object_artists, object_tags; a fixed-seed sample of 30,000 objects, 9 MB) and wrote 31 questions with gold SQL as a curator or visitor might ask them. The questions were committed before any model ran on them. The database, questions and licence text are in a separate dataset repo (Bigyan08/met-open-access-sql-test). We first tried to use a hockey draft database, dropped it because we could not find its source or licence, and checked KaggleDBQA, which did not clear (one of its eight source databases had a clear compatible licence, and it has one table).

Same prompt, no hints, temperature 0.6, 3 seeds, thinking off. Accuracy: base 0.677 (21 of 31 on every seed), final model without the blend 0.806, submitted model 0.817. The submitted model beats the base on 8 questions and loses on 2.

Thirty-one questions is too few to rank models: one question is 3.2 points, and the final model and the blend differ by under one question. What the answers show:
- Part of the gain is answer shape. For "which department holds the most objects" and "which department has the most highlight objects", the base model returns the name and also the count, which the grader counts as wrong; the tuned models return only the name. This is the same Spider habit as the column-order effect above, and it is a real convention (an application would usually want just the name), not a deeper understanding of the schema.
- All three models write `gender = 'female'` where the data holds `'Female'`, and all three sort missing years first in "earliest begin year". These are failures a tool that looks up a column's real values, or an execution-feedback loop, might fix; we did not test that.
- The tuned models fail two questions on which the base model succeeds: per-department highlight counts (a count column written before the name) and, for the unblended model, the list of Japanese artists tagged "Flowers" in two of three seeds.

## What did not work, and why

We wrote down each test before running it. These are the ones that failed, with what we know about the cause and what we only suspect.

**BIRD column errors.** On BIRD without hints, 13.3% of the submitted model's answers fail with "no such column". We first thought long column names with spaces and brackets were the cause, and three tests say they are a small part. A prompt line telling the model to quote names moved errors into wrong answers and lowered accuracy by about a point. Repairing each unknown name to the closest real column fixed 12 of 520 replies. Only 29 of the 203 error replies in the first seed are on questions whose correct query uses such a name. Training on 1,075 more rows whose questions all need a join changed nothing: errors went from 317 to 319 of 1,531, and BIRD accuracy from 0.187 to 0.184. What did explain them is in the next section.

**Rambling after GRPO.** After GRPO, 12% of answers start a query and then ramble ("Wait, the user asked ..."). Our first guess was that the reward favoured it, or that answers cut at 512 tokens were scored as bad. Neither holds. The 32,000 sampled answers the training used contain five rambling ones, and those scored low, so the behaviour appeared during training. A lower learning rate did not prevent it: 13.6% of answers ran over 150 tokens at step 640, against 10.4%. A larger KL weight cut that share to 6.8% for about a point of accuracy without removing it. A second GRPO round with a length rule was worse, at 0.724 against 0.740. What fixed it, partly, was the rejection-sampling stage, which trains on the model's own short correct answers and took long answers from 10.4% to 2.7%. Why it appears is still open. Our suspect is that pushing down wrong answers moves probability onto text the data never showed.

**A stronger reward.** Adding a duplicate-row database copy to the reward catches about six times as many near-miss answers in our recall test, 35% against 6%. Training with it gave no gain: 0.733 on Spider dev against 0.740, with a paired interval of -1.9 to +0.5. The new reward changed the score of only 418 of 4,000 groups, so a small effect is the likely reason, but one run cannot tell that from no effect.

**More teacher distillation.** Two stronger hosted models scored 0.755 and 0.795 on 200 Spider training questions, below the 0.85 bar we set and level with the models that wrote our rows. We saw no headroom and did not run it.

**Prompting tricks from a BIRD paper.** Repairing identifiers and a three-way execution vote on our saved replies moved BIRD by well under a point.

**A drop on MMLU.** It is an output-length effect, not lost knowledge, as the Limitations section explains.

## The T1/T2 alias habit

Reading a sample of 12 error replies on questions with plain column names, we found the model giving a real column to the wrong table or alias. One example is `T2.molecule_id` on a table that has no such column. It writes this in the T1/T2 style of Spider's training queries, on schemas with many tables. Spider rows use that style in 38% of cases, and our synthetic rows never do.

The counts line up. Base Qwen3-4B writes no T1/T2 aliases, and 9.7% of its BIRD answers fail with this error. After SFT, 59% of answers use aliases and the error share is 20.7%. Answers with an alias fail at 27%, and answers without one at 12%. The submitted model uses aliases in 33% of answers and has 13.3% such errors.

Aliases appear on join queries, which are harder anyway, so we tested the cause directly. We ran the same SFT recipe on the same rows, with the aliases rewritten to table names in 2,355 Spider training queries. Each rewrite was checked to return the same result on its database. Alias use fell from 58.8% to 0.3% of BIRD answers, and the errors from 20.7% to 13.2%. BIRD accuracy rose 1.1 points, with a paired interval of 0.0 to +2.1. Spider dev stayed at 0.687, and the test-suite score went from 0.677 to 0.685. That run used one seed and only the SFT stage. The errors did not fall to the base model's 9.7%, so aliases were most of the excess and not all of it.

We then ran the whole chain on the alias-free data, sampling the GRPO groups and rejection-sampling rows again from the alias-free models. The error share fell to 7.5% and alias use to zero. BIRD accuracy rose only 0.5 points, with an interval of -0.6 to +1.5, short of the 1.5 points we had set as the bar. Fresh items were higher at 0.998 against 0.988, and so was the test-suite score at 0.729 against 0.715. Spider dev strict was lower at 0.740 against 0.747, inside the interval. MMLU against base fell 4.1 points, against 1.9 for the submitted model, and we did not check why. So removing the alias habit removes most of the column errors, but on BIRD those answers still come out wrong for other reasons. Each stage used one seed, and the submitted model is unchanged.

## A stronger base, as a side experiment

Qwen3-4B-Instruct-2507, untrained, beats our model on BIRD without hints, 0.254 against 0.233. So we ran the same recipe on it: the same SFT rows, the same settings, and the same GRPO groups and rejection-sampling rows, sampled from the Qwen3-4B models and not resampled. We blended the result 0.8 with the untrained model. It is not the submitted model, and each stage ran once with one seed.

It scores 0.768 on Spider dev, 2.0 points above the submitted model with an interval of +0.3 to +3.7. On the test-suite scorer it scores 0.730 against 0.715, and on BIRD without hints 0.261, which is 2.9 points higher with an interval of +1.5 to +4.3. It is lower on our fresh items, at 0.945 against 0.988. The whole gap is one question kind of 22, and of the three failures of that kind we read, two skip the join and one is malformed. IFEval, MMLU, GSM8K and BFCL show no drop against the untrained Instruct model. We kept Qwen3-4B as the submitted model, because this result came after the submission was fixed and switching would mean rebuilding and rechecking everything.

## Limitations

- 3.4% of the unblended final model's answers still ramble, and they are mostly wrong. We did not count it for the submitted blend, whose answers are shorter on average (41 tokens against 53).
- SFT alone gave no gain on the fresh items; GRPO did. The fresh generator has 22 templates and its wording was fixed after we saw the base model's results.
- GRPO prompts came from the SFT training set, so the model had seen their gold SQL.
- 961 questions, not the standard 1,034: our grader drops dev questions whose gold answer is empty, 0 or NULL.
- On BIRD dev without hints the gain is +4.1 points from a low base (0.192 to 0.233), and zero within noise with hints.
- The submitted model scores about two points below base on MMLU (paired interval -3.1 to -0.6). Where both models gave an answer letter, accuracy is the same (0.675 and 0.671): the blend more often starts an explanation and runs out of the 32-token limit before the letter, so it follows the "letter only" instruction a little less well. An IFEval drop of 2.4 points in the first run did not repeat (second run -0.6, interval -3.9 to +2.8).
- One GRPO run, no repeat with another seed.
- Against other open models we lead the general-purpose ones on Spider dev but trail Arctic-Text2SQL-R1-7B on the test-suite scorer and four models on BIRD (see the comparison table); we did not rerun the specialists with their own prompts.

## Reproduce

`bash competition/reproduce.sh` on one H100 in the public Halo image rebuilds the model from the released data in four stages: SFT, offline GRPO, rejection-sampling SFT and the 0.8 weight blend, with a merge after each training stage. We ran the whole chain end to end on Modal twice. The second run, on Dec 7, downloaded the data from the Hugging Face dataset repo as a judge would, and took 6,158 s, about 103 minutes. The rebuilt unblended model scored 0.752 on Spider dev over three seeds, the same as the original, and 0.990 on fresh items. The rebuilt blend scored 0.743 on Spider dev against 0.747 for the submitted blend, and 0.990 on fresh items against 0.988. The first run, on Dec 5, covered the first three stages and gave 0.751 for the unblended model. Blending that gave 0.740, and the blend step reproduces the saved blend tensor for tensor. A first attempt at the second run was lost to a dropped connection and is in the log. The score command is `MODEL=<model> EVAL_REPO=Bigyan08/sqlrl-spider-dev-eval bash competition/run_eval.sh` in the vLLM image. It took 185 s from the Hub and scored the submitted model at 0.749 on Spider dev over three seeds. Code: `sqlrl/` and `competition/`. [repo link]

## Platforms used

- Modal: all training and evaluation, on H100. About $119 in all by our run-by-run estimates, not read from the dashboard, much of it side experiments and reruns. Every line is in `competition/COSTS.md`.
- Nebius Token Factory: writing and cross-checking the synthetic rows (DeepSeek-V4.1-Flash-1017, gpt-oss-120b, MiniMax-M3 as verifier), $8.42 for the rows we trained on. About $16.7 in all, with the generator pilots, a teacher check, three reference models in the comparison and a side test.
- Hugging Face: base model, Spider databases mirror, hosting of the model (huggingface.co/Bigyan08/qwen3-4b-sql-halo), the datasets (Bigyan08/sqlrl-sft-data, Bigyan08/sqlrl-spider-dev-eval, Bigyan08/met-open-access-sql-test) and this writeup.

## Third-party materials

Qwen3-4B (Apache-2.0); Spider (CC-BY-SA-4.0) with databases from the HAL-9001/spider-databases mirror; The Metropolitan Museum of Art Open Access data (CC0 1.0, https://github.com/metmuseum/openaccess); MiniMax-M3 under the MiniMax Community License, used only as a verifier (no row text came from it). We read the generator models' license files and found no restriction on using outputs as training data; we could not read Nebius's current terms.

## How we worked

The code, experiments and this draft were made with Claude Code (claude-sonnet-5-5), with the team lead choosing the track and approving every paid run. Session logs: [trajectories link].
