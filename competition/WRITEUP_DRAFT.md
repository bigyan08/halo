# A text-to-SQL habit that SFT teaches and BIRD punishes: fine-tuning Qwen3-4B

Team lead: @bigyan08 (solo). Track: ft-hf (Qwen/Qwen3-4B). Best-use tracks: Modal, Nebius. Trained with Halo 1.3.0 for the White Circle Halo Competition.

I fine-tuned Qwen3-4B for text-to-SQL with SFT on Spider plus 6,858 synthetic rows, then offline GRPO, rejection-sampling SFT and a 0.8 weight blend. Spider dev goes from 0.651 to 0.747 and BIRD dev (no hints) from 0.192 to 0.233, so the gain is about half as large on BIRD. The cause I found: Spider's gold SQL uses `T1`/`T2` aliases, SFT teaches them, and on BIRD's larger schemas the model puts columns on the wrong alias. Alias use goes from 0% (base) to 59% (after SFT) and "no such column" errors from 9.7% to 20.7%. One training row, as it is and with aliases rewritten to table names (same result on the same database):

> **Question:** What is the average points of players from club with name "AIB".
> **Spider:** `SELECT avg(T2.Points) FROM club AS T1 JOIN player AS T2 ON T1.Club_ID = T2.Club_ID WHERE T1.name = "AIB"`
> **Rewritten:** `SELECT avg(player.Points) FROM club JOIN player ON club.Club_ID = player.Club_ID WHERE club.name = "AIB"`

Rewriting 2,355 Spider rows this way cut alias use to 0.3% and "no such column" errors to 13.2%, and BIRD rose 1.1 points (95% interval 0.0 to +2.1). The errors did not fall to the base model's 9.7%, so aliases are most of the excess, not all of it. I then reran the whole chain on alias-free data, sampling the GRPO groups and the rejection-sampling rows again from alias-free models. Errors fell to 7.5%, below the base model, but BIRD rose only 0.5 points (−0.6 to +1.5), short of the 1.5-point bar I had written down before the run. So removing the habit removes most of the column errors, but those answers still come out wrong for other reasons. I kept the original model as my submission. Every run used one seed.

| Model | Params (B) | Spider dev | Spider test-suite | BIRD dev |
|---|---|---|---|---|
| Arctic-Text2SQL-R1-7B | 7.6 | 0.760 | 0.762 | 0.326 |
| DeepSeek-V4.1-Flash (Nebius, seed 0) | - | 0.749 | 0.697 | - |
| **Mine (Qwen3-4B tuned)** | **4** | **0.747** | **0.715** | **0.233** |
| Qwen3.8-27B (Nebius, seed 0) | 27 | 0.745 | 0.707 | - |
| Qwen2.5-Coder-7B-Instruct | 7.6 | 0.740 | 0.726 | 0.296 |
| OmniSQL-7B | 7.6 | 0.732 | 0.700 | 0.285 |
| Qwen3-4B-Instruct-2507 | 4 | 0.708 | 0.675 | 0.254 |
| flash-sqlite (2B, our prompt) | 2.2 | 0.702 | 0.694 | 0.245 |
| gpt-oss-120b (Nebius, seed 0) | 117 | 0.699 | 0.638 | - |
| Qwen3-4B (my base) | 4 | 0.651 | 0.615 | 0.192 |
| Qwen3-8B | 8.2 | 0.643 | 0.627 | 0.220 |
| Qwen2.5-Coder-3B-Instruct | 3.1 | 0.643 | 0.624 | 0.218 |
| Qwen3-1.7B | 1.7 | 0.539 | 0.514 | 0.137 |
| SmolLM3-3B | 3.1 | 0.506 | 0.484 | 0.110 |
| Phi-4-mini-instruct | 3.8 | 0.498 | 0.484 | 0.133 |

Mine beats the base and every general model up to 8B on Spider dev, but is not separated from the 7B SQL models or the two large Nebius references. It trails Arctic on the test-suite scorer and four other models on BIRD. Same prompt and strict grader, thinking off, 3 seeds; the three Nebius references ran one seed on Spider dev only, and BIRD is without hints.

## The reward, and a loophole in it

The GRPO reward is 1.0 if a read-only query returns the gold rows, 0.1 if it runs but returns something else, 0 otherwise. I sampled 8 answers for each of 4,000 prompts and re-ran the correct ones on copies of each database with rows deleted. 545 of 24,618 correct answers (2.2%) stopped matching on a copy: they were right by luck, for example a dropped join that works only because every person in that database is a gymnast. Under the old reward, training would have taught that skipping a join is fine. Now an answer gets 1.0 only if it also matches on both copies. The official Spider test-suite scorer (Zhong et al., 2020) gives the same picture without my grader: 0.615 for base, 0.677 after SFT, 0.725 after the full chain.

## What did not work, and why

I wrote each test and its pass bar down before running it.

- **Extra join data.** If BIRD's column errors came from too few joins in training, 1,075 extra join-heavy rows should help. Errors went from 317 to 319 of 1,531 and BIRD from 0.187 to 0.184. The errors track alias use, not the number of joins seen.
- **Quoting column names.** A prompt line telling the model to quote names moved errors into wrong answers and lowered accuracy by about a point. Repairing unknown names to the nearest real column fixed 12 of 520 replies.
- **Rambling after GRPO.** About 12% of answers start a query and then ramble ("Wait, the user asked ..."). I guessed the reward favoured it, but the 32,000 training samples held five rambling answers, and they scored low. A lower learning rate did not help (13.6% of answers over 150 tokens, against 10.4%). A larger KL weight cut it to 6.8% for about a point of accuracy. Neither met my bar (at most 4% and at least 0.730 on Spider dev). Only the rejection-sampling stage, which trains on the model's own short correct answers, brought long answers from 10.4% to 2.7%. Why GRPO produces them is still open.
- **A stronger reward.** Adding a duplicate-row database copy catches about six times more near-miss answers, but training with it gave 0.733 on Spider dev against 0.740 (interval −1.9 to +0.5). It changed the score of only 418 of 4,000 groups, so a small effect is likely, but one run cannot tell that from none.
- **More teacher distillation.** Two stronger hosted models scored 0.755 and 0.795 on 200 Spider training questions, below my 0.85 bar and level with the models that wrote my rows, so I saw no headroom.
- **A drop on MMLU.** It comes from a 32-token output cutoff, not lost knowledge: on the 1,404 items where both models gave a letter, accuracy is 0.675 against 0.671.

A side experiment ran the same recipe on Qwen3-4B-Instruct-2507: 0.768 on Spider dev and 0.261 on BIRD, both above my model. I did not submit it because it finished after the submission was fixed.

## Limits

One seed per run. Spider dev and BIRD only, plus databases from my own generator. The comparison models were run with my prompt, not their own, and my BIRD numbers use my grader without hints, so they are not comparable to published BIRD results.

## Reproduce

`bash competition/reproduce.sh` on one H100 in the public Halo image rebuilds the model; my run from the Hub took 6,158 s and gave 0.743 on Spider dev after the blend (submitted: 0.747). The judges' check is `MODEL=Bigyan08/qwen3-4b-sql-halo EVAL_REPO=Bigyan08/sqlrl-spider-dev-eval bash competition/run_eval.sh`. Code: https://github.com/bigyan08/halo (branch `work`). Model: https://huggingface.co/Bigyan08/qwen3-4b-sql-halo. Data: https://huggingface.co/datasets/Bigyan08/sqlrl-sft-data. I worked with an AI coding assistant; the session logs are at https://huggingface.co/datasets/Bigyan08/halo-sql-trajectories.

## Platforms used

- Modal: all training and evaluation on H100, including the full rebuild above.
- Nebius Token Factory: DeepSeek-V4.1-Flash-1017 and gpt-oss-120b wrote the 6,858 synthetic rows; MiniMax-M3 voted as verifier. Three reference models in the comparison also ran there.
- Hugging Face: base model, Spider databases mirror, and hosting for the model, datasets and this writeup.

## Third-party materials

Qwen3-4B (Apache-2.0); Spider (CC-BY-SA-4.0) with databases from the HAL-9001/spider-databases mirror; BIRD dev (CC-BY-SA-4.0 per bird-bench.github.io; evaluation only); Arctic-Text2SQL-R1-7B and other comparison models (evaluation baselines only); MiniMax-M3 (MiniMax Community License; verifier only, no row text taken from it).
