# A text-to-SQL habit that SFT teaches and BIRD punishes: fine-tuning Qwen3-4B with SFT and offline GRPO

Team lead: @bigyan08 (solo). Track: ft-hf (Qwen/Qwen3-4B). Best-use tracks: Modal, Nebius. Trained with Halo 1.3.0 for the White Circle Halo Competition.

I fine-tuned Qwen3-4B for text-to-SQL on Spider train plus 6,858 synthetic rows, in four stages: SFT, offline GRPO on pre-sampled groups, rejection-sampling SFT, and a 0.8 weight blend with the stage before. On Spider dev the model goes from 0.651 to 0.747. On BIRD dev without hints it goes from 0.192 to 0.233, about half the relative gain. The model is still not ahead of the field: Arctic-Text2SQL-R1-7B scores 0.760 on Spider dev and 0.326 on BIRD, and four other models beat mine on BIRD. The finding I think is worth reading is why the BIRD gain is smaller. Spider's gold SQL uses `T1`/`T2` table aliases, SFT teaches them, and on BIRD's larger schemas the model puts columns on the wrong alias. Alias use goes from 0% for the base model to 59% after SFT, and "no such column" errors go from 9.7% to 20.7% of answers. Here is one training row, as it is and with the aliases rewritten to table names (the rewrite returns the same result on the same database):

> **Question:** What is the average points of players from club with name "AIB".
> **Spider gold:** `SELECT avg(T2.Points) FROM club AS T1 JOIN player AS T2 ON T1.Club_ID = T2.Club_ID WHERE T1.name = "AIB"`
> **Rewritten:** `SELECT avg(player.Points) FROM club JOIN player ON club.Club_ID = player.Club_ID WHERE club.name = "AIB"`

I rewrote 2,355 Spider rows this way and repeated SFT: alias use fell to 0.3% and the errors to 13.2%, with BIRD up 1.1 points (95% interval 0.0 to +2.1). Then I reran the whole chain on alias-free data, which cut the errors to 7.5%, below the base model, but BIRD rose only 0.5 points (interval −0.6 to +1.5), short of the 1.5-point bar I had set before running it. So the alias habit explains most of the column errors, and removing them does not make those answers right. I kept the original model as my submission, since the alias-free chain finished after the submission was fixed and did not clear its bar. Other things I tried and that did not work: 1,075 extra join-heavy synthetic rows changed nothing (317 vs 319 column errors), and two GRPO variants meant to stop long rambling answers (a higher learning rate, a larger KL weight) missed their targets, so the rejection-sampling stage stayed as the fix. Every run used one seed, so the intervals cover test-question noise only, not run-to-run variance.

## Results

Same prompt, same strict grader, thinking off, 3 sampling seeds; BIRD with no hints.

| Model | Spider dev | Spider test-suite | BIRD dev |
|---|---|---|---|
| Qwen3-4B base | 0.651 | 0.615 | 0.192 |
| **Mine** | **0.747** | **0.715** | **0.233** |
| Arctic-Text2SQL-R1-7B | 0.760 | 0.762 | 0.326 |

Mine beats the base model on both benchmarks but does not separate from 7B models on Spider dev, and trails Arctic on the test-suite scorer and BIRD.

## Reproduce

`bash competition/reproduce.sh` on one H100 in the public Halo image rebuilds the model from the released data. I ran it end to end from the Hub: 6,158 s, Spider dev 0.752 before the blend and 0.743 after (submitted: 0.747). The judges' check is `MODEL=Bigyan08/qwen3-4b-sql-halo EVAL_REPO=Bigyan08/sqlrl-spider-dev-eval bash competition/run_eval.sh`. Code: https://github.com/bigyan08/halo (branch `work`). Model: https://huggingface.co/Bigyan08/qwen3-4b-sql-halo. Data: https://huggingface.co/datasets/Bigyan08/sqlrl-sft-data. Session logs: [trajectories link].

## Platforms used

- Modal: all training and evaluation on H100, including the full chain above.
- Nebius Token Factory: DeepSeek-V4.1-Flash-1017 and gpt-oss-120b wrote the 6,858 synthetic rows, and MiniMax-M3 voted as a verifier on them. It also ran three reference models for the comparison.
- Hugging Face: base model, Spider databases mirror, and hosting of the model, datasets and this writeup.

## Third-party materials

Qwen3-4B (Apache-2.0); Spider (CC-BY-SA-4.0) with databases from the HAL-9001/spider-databases mirror; BIRD dev (used only for evaluation; [licence to confirm]); Arctic-Text2SQL-R1-7B and the other comparison models (used only as evaluation baselines); MiniMax-M3 under the MiniMax Community License, used only as a verifier, with no row text taken from it.
