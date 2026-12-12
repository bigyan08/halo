# A text-to-SQL habit that SFT teaches and BIRD punishes: fine-tuning Qwen3-4B

Team lead: @bigyan08 (solo). Track: ft-hf (Qwen/Qwen3-4B). Best-use tracks: Modal, Nebius. Trained with Halo 1.3.0 for the White Circle Halo Competition.

I fine-tuned Qwen3-4B for text-to-SQL with SFT on Spider plus 6,858 synthetic rows, then offline GRPO, rejection-sampling SFT and a 0.8 weight blend. Spider dev goes from 0.651 to 0.747 and BIRD dev (no hints) from 0.192 to 0.233, so the gain is about half as large on BIRD. The cause I found: Spider's gold SQL uses `T1`/`T2` aliases, SFT teaches them, and on BIRD's larger schemas the model puts columns on the wrong alias. Alias use goes from 0% (base) to 59% (after SFT) and "no such column" errors from 9.7% to 20.7%. One training row, as it is and with aliases rewritten to table names (same result on the same database):

> **Question:** What is the average points of players from club with name "AIB".
> **Spider:** `SELECT avg(T2.Points) FROM club AS T1 JOIN player AS T2 ON T1.Club_ID = T2.Club_ID WHERE T1.name = "AIB"`
> **Rewritten:** `SELECT avg(player.Points) FROM club JOIN player ON club.Club_ID = player.Club_ID WHERE club.name = "AIB"`

Rewriting 2,355 Spider rows cut alias use to 0.3% and errors to 13.2%, and BIRD rose 1.1 points (95% interval 0.0 to +2.1). Rerunning the whole chain on alias-free data cut errors to 7.5%, but BIRD rose only 0.5 points (−0.6 to +1.5), short of the 1.5-point bar I set beforehand, so I kept the original model. So aliases explain most of the column errors, and fixing them does not make those answers right. Other attempts that did nothing: 1,075 extra join-heavy rows, and two GRPO changes meant to stop long answers. Every run used one seed.

| | Spider dev | Spider test-suite | BIRD dev |
|---|---|---|---|
| Qwen3-4B base | 0.651 | 0.615 | 0.192 |
| **Mine** | **0.747** | **0.715** | **0.233** |
| Arctic-Text2SQL-R1-7B | 0.760 | 0.762 | 0.326 |

Mine beats the base on both benchmarks but trails Arctic, a 7B model, on the test-suite scorer and BIRD. Same prompt and strict grader, thinking off, 3 seeds.

## Reproduce

`bash competition/reproduce.sh` on one H100 in the public Halo image rebuilds the model; my run from the Hub took 6,158 s and gave 0.743 on Spider dev after the blend (submitted: 0.747). The judges' check is `MODEL=Bigyan08/qwen3-4b-sql-halo EVAL_REPO=Bigyan08/sqlrl-spider-dev-eval bash competition/run_eval.sh`. Code: https://github.com/bigyan08/halo (branch `work`). Model: https://huggingface.co/Bigyan08/qwen3-4b-sql-halo. Data: https://huggingface.co/datasets/Bigyan08/sqlrl-sft-data. I worked with an AI coding assistant; the session logs are at [trajectories link].

## Platforms used

- Modal: all training and evaluation on H100, including the full rebuild above.
- Nebius Token Factory: DeepSeek-V4.1-Flash-1017 and gpt-oss-120b wrote the 6,858 synthetic rows; MiniMax-M3 voted as verifier. Three reference models in the comparison also ran there.
- Hugging Face: base model, Spider databases mirror, and hosting for the model, datasets and this writeup.

## Third-party materials

Qwen3-4B (Apache-2.0); Spider (CC-BY-SA-4.0) with databases from the HAL-9001/spider-databases mirror; BIRD dev (CC-BY-SA-4.0 per bird-bench.github.io; evaluation only); Arctic-Text2SQL-R1-7B and other comparison models (evaluation baselines only); MiniMax-M3 (MiniMax Community License; verifier only, no row text taken from it).
