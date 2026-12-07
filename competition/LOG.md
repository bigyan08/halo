# Log

What ran, command, seed, result, next step.

## 2026-12-04
- Setup checks pass; acknowledgment, track ft-hf and model Qwen/Qwen3-4B recorded.
- `modal run competition/modal_check.py` (H100): nvidia-smi and `halo --help` work in `halo:hopper` (run by the user).
- Copied sqlrl/ in and reviewed it. Fixes: eval raises on API failure instead of scoring an empty reply; unclosed
  `<think>` is dropped; table-read check uses the SQLite authorizer instead of a `from` regex; 1 and 1.0 compare
  equal; lenient text decoding; ATTACH denied. 8 tests in `sqlrl/test_reward.py` pass.
- `python sqlrl/run_eval.py --items <fresh_s1000>/items.jsonl --model __gold__` gives 1.000, `__bad__` gives 0.000.
  `make_fresh_items.py --seed 1000` is deterministic (identical items.jsonl on two runs).
- Known limit: `SELECT 3 FROM t LIMIT 1` still counts as reading a table. Plan: run queries on fuzzed DB copies in GRPO.
- Phase 1 (GPU path) PASSED. Command: `MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal_smoke_sft.py`
  (1x H100, image `halo:hopper-1.3.0`, Qwen3-4B-Instruct-2507 LoRA r=64, 2000 UltraChat rows, 10 steps, batch 4 x accum 4,
  packed 4096). Steady step time about 3.5 s (8.8 s first step), whole training 40 s, loss 1.77 -> 1.59. Not a result,
  plumbing only. First try failed in seconds: whitehalo looked for docker; fixed with `HALO_IN_CONTAINER=1` in the image env.
- Modal client runs from a scratch venv (`pip install modal`); login comes from `~/.modal.toml`.
- Next: Phase 2, baseline. Prep Spider dev, fresh items, score base Qwen3-4B. Needs the Spider files (user must download them).
- Spider: official Yale `spider_data.zip` via the HF re-host `HAL-9001/spider-databases` (Google Drive refused gdown);
  SHA256 matches the one the repo publishes (00636695...b121b). Stored outside the repo in `~/Desktop/halo-comp/data/spider`.
  `python sqlrl/prep_spider.py --spider-dir ../data/spider/spider_data --split dev --out ../data/sqlrl/spider_dev`
  keeps 961 of 1034 dev items (gold runs and is non-trivial). Dev (20 dbs) and train_spider (140 dbs) share no database.
- Phase 2 baseline NOT run yet. `qwen/qwen3-4b` is not on OpenRouter any more (only qwen3-14b, 30b-a3b and similar), so the
  base model cannot be scored there. Wrote `competition/modal_eval.py` (vLLM on 1x H100, serves the model, runs run_eval.py on
  Spider dev + fresh_s1000, 3 seeds, thinking off). Fresh items made: `make_fresh_items.py --seed 1000 --n-dbs 20 --per-db 10`
  (200 items). Waiting for the user's OK to spend about $1-2 of Modal credit on it.
- Modal doc gap: the vLLM image has `python3` but no `python`, and Modal fails with "unable to determine the version of
  Python"; fixed by `ln -sf /usr/bin/python3 /usr/local/bin/python` in the image build.
- Phase 2 baseline DONE. Command: `MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label base`
  (vLLM 0.32.0 image, 1x H100, thinking off, temperature 0.6, max_tokens 1024, seeds 0 1 2; results in competition/results/).
  First launch failed at startup (path computed at import time inside the container); fixed with `modal.is_local()`.
  - Spider dev (961 items): accuracy 0.649 +/- 0.005 (seeds 0.657, 0.646, 0.645), avg 31.7 completion tokens;
    last seed: 620 correct, 295 wrong, 46 error. About 35 points of headroom.
  - fresh_s1000 (200 items): accuracy 1.000 on all three seeds, avg 21.6 tokens. NO headroom: the generator is too easy
    (8 templates, 2 tables). It cannot show a gain, so it must get harder before it counts as the fresh-item check.
- Next: harden make_fresh_items.py (more question types and tables), then Phase 3 data.
- Fresh generator hardened (`sqlrl/make_fresh_items.py`, tests in `sqlrl/test_fresh_items.py`, 15 sqlrl tests pass): 3 tables per
  database, 22 question kinds (nested, NOT IN, EXCEPT, INTERSECT, HAVING SUM, above-average, top-by-total), a tie check, a `kind`
  tag on each item. Seed 1000 items regenerated; the easy v1 set and its result are kept as `*_v1_easy`.
- Fresh re-baseline, first pass: 0.922 (3 seeds). `group_having_sum` failed 33 of 33 because the question did not say
  "list only the values" and the model added the total column, which strict column matching marks wrong. Reworded that question
  (and the "a enrollments" grammar in except/intersect). Gold SQL did not change; 29 of 200 question texts did. This was
  an ambiguity fix found after seeing base results; disclose it in the writeup.
- Fresh baseline, final items: `modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label base --sets fresh_s1000`
  (same vLLM image, H100, thinking off, temperature 0.6, seeds 0 1 2): accuracy 0.938 +/- 0.006 (0.945, 0.940, 0.930), avg 25.1 tokens.
  Weak kinds: intersect 17/39 wrong, group_having_sum 16/33, except 4/15 (failure counts over 3 seeds, first 50 failures kept per seed).
  Only about 6 points of headroom on fresh items, so a gain there will be small; Spider dev (0.649) is the main eval.
- Next: Phase 3, training data (needs the user's choice of generator model and budget on OpenRouter or Nebius).
- Spider train prepared: `prep_spider.py --split train_spider` keeps 6668 of 7000 (139 dbs, none shared with dev). 6 train questions
  equal a dev question word for word (generic ones like "How many singers do we have?") and must be removed from training.
  `train_others` (geo, scholar, academic, ...) keeps 0: its gold queries use lowercase values like "wyoming" while the data holds
  "Wyoming", so results come back empty or [(0,)]. Not used; say so in the data card.
- Generator pilot (Nebius Token Factory, key from .env): `python sqlrl/pilot_generators.py ... --n 200 --budget 2.0`, results in
  competition/results/pilot_generators.json. Accuracy vs Spider gold: MiniMax-M3 0.78, DeepSeek-V4.1-Flash 0.75, Qwen3.8-27B 0.75,
  gpt-oss-120b 0.675. Cost per 1000 rows: gpt-oss 0.17, MiniMax 0.37, DeepSeek 0.37, Qwen 1.57 USD. Total pilot spend 0.50 USD.
  Agreement filter (4 models): all 4 agree on 140/200 rows and 87% of those match gold; 3 agree 47 rows, 55% match; 2 agree 12 rows, 8%.
  So single-model SQL is only about 75% reliable and a multi-model agreement filter is needed for any synthetic row.
- Synthetic-row trial (`sqlrl/gen_synthetic.py`, results in competition/results/synth_trial.json): generator reads a Spider-train
  database (schema + 3 sample rows per table) and writes question + SQL pairs; kept only if SQL runs, answer is non-trivial, and
  at least 2 of the other models reach the same answer. 150 candidates, 145 valid, 132 kept (88%), cost 0.18 USD. Read a sample:
  kept rows are varied (joins, HAVING, nested, set ops, left joins); rejected rows were underspecified questions.
  First pass lost most MiniMax replies (reasoning used all 4000 tokens, empty content); max_tokens 8000 and failure counting fixed it.
  Added `--generators` (who writes rows) separate from `--models` (who verifies), so rows can be written only by models whose output
  terms are known (DeepSeek, gpt-oss) while MiniMax only votes. Smoke test: 40 candidates, 35 kept, 0.04 USD (about 1 USD per 1000 candidates).
- Added `reward.result_key` (public, tested) for comparing query answers.
- Full synthetic generation done (results/synth_full.json): 8882 candidates, 7611 kept, 8.42 USD, about 38 minutes. Rows written by
  DeepSeek-V4.1-Flash and gpt-oss-120b only; MiniMax-M3 votes as a verifier (its output terms are not checked yet).
- SFT dataset assembled: `python sqlrl/build_sft_data.py --spider-train .. --synthetic .. --dev-json spider_data/dev.json --fresh <seeds 1000-1004>`
  (results/sft_data_report.json). 13434 rows = 6576 Spider train + 6858 synthetic. Removed: 6 exact and 80 near (word Jaccard >= 0.7)
  matches to dev/fresh questions (2034 eval questions checked), 759 repeats in the training rows. Spider paraphrases of the same SQL are kept on
  purpose (a first rule removed 2800 of them). 1094 Spider rows and 206 synthetic rows sit at Jaccard 0.5-0.7 to some eval question
  (shared phrasing like "top 3 largest ...", different schema); keep that in the data card. train_others not used (gold broken by case).
- Data lives outside the repo in ~/Desktop/halo-comp/data/sqlrl/sft (train.jsonl chat messages, provenance.jsonl per row). Not published.
- Next: Phase 4 SFT. Check the Qwen3-4B chat template against `assistant_message_template` before the run.
- SFT v1 trained: `modal run competition/modal_train_sft.py` with `competition/configs/sft_qwen3_4b_sql.yaml` (Qwen3-4B, LoRA r=32 alpha=64,
  lr 5e-5 cosine, 2 epochs, 13434 rows, packed 4096, seed 42, 1x H100, Halo 1.3.0 image). 901 s training, 200 steps, train loss 3.9 -> 0.09,
  eval loss 0.164 (step 50) -> 0.112. Adapter: Volume halo-runs /checkpoints/sft-v1/checkpoint-200 (also 100, 150). Template check: Halo's
  stripped qwen3 templates omit the empty <think> block that the eval prompt has (thinking off), so the recipe pins `qwen3-native.jinja`
  (identical to the shipped template on 300/300 rows). Halo trains the whole assistant turn, incl. the 4 constant think tokens; a longer
  marker changed nothing (checked by token counts), so the plain role marker stays.
- SFT v1 eval, paired on one vLLM server (base and adapter side by side, same flags and sampling, thinking off, temperature 0.6, seeds 0 1 2):
  `modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label sft_v1 --lora /mnt/halo/checkpoints/sft-v1/checkpoint-200 --lora-rank 32`
  - Spider dev: base 0.650 +/- 0.005 (619 correct, 294 wrong, 48 error), SFT 0.688 +/- 0.012 (657 correct, 221 wrong, 83 error), avg tokens 31.8 -> 34.6.
  - fresh_s1000: base 0.940 +/- 0.007, SFT 0.933 +/- 0.021 (seeds 0.905, 0.940, 0.955): no gain, within noise.
  - Errors rose from 48 to 83 on Spider dev. Cause (looked at the replies): `no such column: T2.Name`, `pet_type` etc. The model copies Spider's
    T1/T2 alias style and sometimes puts a column on the wrong alias or invents a column name. Wrong answers fell 294 -> 221.
  - Results in competition/results/sft_v1_{base,sft}_{spider_dev,fresh_s1000}.json. The base number on this server (0.650) and on the
    first baseline server (0.649) agree.
- Not done yet: general-capability check before/after; GRPO (gate Dec 7); real-application database; failure analysis write-up.
- Read the participant guide (notes in competition/GUIDE_NOTES.md). Deadline conflict: the guide's newest pages say Dec 13, 11:59 PM PT
  (= Dec 14, 08:59 CET), older pages and the repo say Dec 10, 11:59 PM CET. Plan to Dec 10 until an organizer confirms.
  Other findings: partner_tracks decision (modal, nebius) needed; Spider is CC-BY-SA-4.0 vs the guide's Apache-2.0 for datasets;
  provider terms for generated data; trajectories must be scanned and attached; GitHub App on both repos.
- Decisions (user): deadline assumed Dec 10 CET; partner_tracks = modal, nebius (HuggingFace is not an allowed value, credited in
  writeup, generated_with, builds_on, hosting); dataset released under CC-BY-SA-4.0. Manifest updated (partner_tracks, recipe,
  dataset_code, generated_with, partner.used, builds_on); it keeps exactly the template's keys and types. builds_on lists Spider
  (with the HAL-9001 mirror) and Qwen3-4B; the user can correct it. Numbers (GPU hours, rows) still to add from final runs.

- Real-application database chosen: ice_hockey_draft.sqlite (NHL draft prospects, 4 tables: PlayerInfo 2,171 rows, SeasonStatus 5,485,
  height_info, weight_info), from HF dataset gtysssp/Real-World-SQL-Bench-Databases (repo card says Apache-2.0; the file seems to come from
  another text-to-SQL benchmark, so the original source and license still need checking before the writeup names it). Stored outside the
  repo in data/app/. Not a Spider database. EU_soccer was rejected because Spider's soccer_1 is the same data and 14 Spider train
  questions use it (deleted the download). Spider-only ablation SFT started on Modal (cap $4, expected about $1.5).
- Ablation (Spider-only SFT, same recipe, 6,576 rows, checkpoint-106; 3 seeds, thinking off, same server for base and adapter):
  command `modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label sft_spider_only --lora /mnt/halo/checkpoints/sft-spider-only/checkpoint-106 --lora-rank 32`
  train: `modal run competition/modal_train_sft.py --config sft_qwen3_4b_sql_spider_only.yaml` (498 s, seed 42).
  Spider dev: base 0.651, Spider-only 0.654, Spider+synthetic (v1) 0.688. Fresh: base 0.938, Spider-only 0.890, v1 0.933.
  Errors on Spider dev: base 43, Spider-only 108, v1 83. So the synthetic rows carry the gain; Spider-only SFT is no better than base and
  hurts the fresh set. Cost about $1.5 (est.). Results in competition/results/sft_spider_only_*.json.
- General-capability check, base vs SFT v1 (checkpoint-200), one vLLM server, no SQL prompt, temperature 0, seed 0, single run
  (the judges use 3 seeds; this is greedy). Command:
  `modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label sft_v1 --sets general --lora /mnt/halo/checkpoints/sft-v1/checkpoint-200 --lora-rank 32`
  (8.3 min run, about $0.6). Scorer: sqlrl/general_check.py; results competition/results/sft_v1_general_{base,sft}.json.
  | task | base | SFT v1 |  IFEval strict (541) 0.793 | 0.758;  MMLU sample (400) 0.625 | 0.613;  GSM8K off (250) 0.916 | 0.888;
  GSM8K thinking on (250) 0.900 | 0.880, avg tokens 1376 | 255;  tool use, simplified BFCL simple (100) 0.880 | 0.900.
  No SQL code blocks in any non-SQL reply. Caveats: MMLU used max_tokens 32 and 52/62 replies hit the cap (answer letter is parsed from
  the start, but base 0.625 is below Qwen3-4B's usual MMLU, so treat MMLU as relative only); IFEval caps at 1280 tokens (25/49 cut off);
  95% intervals are about +-2 to +-5 points, so every difference here is within or near noise. Not a clear drop, but IFEval -3.5 and
  GSM8K(off) -2.8 are consistent in sign and should be rechecked on the final model.
  Finding: with thinking ON the adapter mostly skips reasoning (255 vs 1376 tokens) and loses only 2 GSM8K points.
- GRPO docs read (free). Plan = offline GRPO, no rollout server: (1) merge SFT-v1 adapter into Qwen3-4B (merge_peft_adapters.py), (2) sample
  8 completions per training prompt from the merged model with vLLM, score with sqlrl/reward.py, write JSONL {prompt, completions, rewards}
  (groups with equal rewards carry no signal), (3) `halo launch grpo/offline` with LoRA, kl_beta about 0.05, (4) paired eval as before.
  Online/async GRPO needs a separate vLLM container beside the trainer, which a single Modal job does not give us; skipped. Gate Dec 7:
  a tiny end-to-end run (10 steps) must work, else submit SFT only. Reward-hack work (fuzzed DB copies) happens between rounds.
- GRPO debug phase (all on Modal; about $0.7 est.): (1) merge SFT-v1 into Qwen3-4B on CPU:
  `modal run "competition/modal_grpo_data.py::merge" --adapter /mnt/halo/checkpoints/sft-v1/checkpoint-200 --out /mnt/halo/models/sft-v1-merged`
  (2) sample 200 prompts (100 Spider train, 100 synthetic, from the SFT set via sqlrl/build_grpo_prompts.py) x 8 answers at T=1.0:
  `modal run "competition/modal_grpo_data.py::sample" --name debug --model /mnt/halo/models/sft-v1-merged --n 8`
  -> labels correct 1196 / wrong 282 / error 122, mean reward 0.765, 88 of 200 groups mixed (the rest all alike, dropped).
  (3) 10-step offline GRPO, LoRA r32, lr 1e-5, kl_beta 0.05, z_norm, dapo:
  `modal run competition/modal_train_sft.py --method grpo/offline --config grpo_qwen3_4b_sql.yaml --overrides "--max_steps=10 --output_dir=/mnt/halo/checkpoints/grpo-debug"`
  ran clean, saved checkpoint-10 (adapter). KL to SFT model about 1e-4..1e-3, grad norm 0.07..0.96. NOT a result. Notes: the script took
  the first 100 groups as a "test split" that overlaps training, so its eval numbers are not held out; the adapter's serving path
  (merged base + adapter in vLLM) is not tested yet. Plumbing works on Dec 4, ahead of the Dec 7 gate.
- GRPO round 1 sampling (4,000 prompts: 2,500 Spider train + 1,500 synthetic, from the SFT set; 8 answers each, T=1.0; 3.4 min on H100,
  about $0.3): 32,000 answers, correct 24,618 / wrong 5,045 / error 2,337, mean reward 0.785, 1,868 of 4,000 groups mixed.
  `modal run "competition/modal_grpo_data.py::sample" --name r1 --model /mnt/halo/models/sft-v1-merged --n 8`
- REWARD HACK FOUND (the one for the writeup): lucky matches. Audit with row-deleted database copies (sqlrl/fuzz.py keeps about 50% and
  75% of each table's rows; sqlrl/fuzz_audit.py): of 24,618 answers graded correct, 545 (2.2%, in 243 groups) stop matching the gold answer
  on a copy. Examples: dropping a join the gold answer needs (`SELECT Hometown FROM people GROUP BY ...` without joining gymnast, right
  because every person in that database is a gymnast), UNION vs OR, tie-dependent LIMIT 1 queries. Some may be harmless ties in the gold
  answer itself (not separated). Fix: reward 1.0 only if the answer also matches on both copies (reward.grade_robust, sql_reward(fuzz_paths=...)),
  otherwise the 0.1 partial credit. After the fix: mean reward 0.785 -> 0.770, mixed groups 1,868 -> 1,927. Evaluation still uses the
  plain grade() on the real databases, unchanged. Tests: sqlrl/test_reward.py (11 pass), incl. a constant-count luck test.
  `python3 sqlrl/fuzz_audit.py --items data/sqlrl/grpo/r1/items.jsonl --groups data/sqlrl/grpo/r1_out/groups.jsonl --fuzz-dir <dir> --out audit.json --rescored-out data/sqlrl/grpo/r1_out/groups_fuzzed.jsonl`
- GRPO round 1 training (`modal run competition/modal_train_sft.py --method grpo/offline --config grpo_qwen3_4b_sql.yaml`): MY STEP ESTIMATE WAS WRONG.
  The offline trainer expands each group into one row per completion: 1,882 kept groups x 8 = 15,056 rows, batch 4 x accum 4 = 16 rows/step,
  so 941 steps (not ~117), at about 5.3 s/step. The function hit its 3600 s timeout at step 666 (epoch 0.71, cosine LR not finished, about
  $3.95, over the ~$0.8 approved). Adapter checkpoints saved: /mnt/halo/checkpoints/grpo-r1/checkpoint-{560,600,640} (save_total_limit 3).
  Held-out eval_loss (45 mixed groups, a monitor only): 0.0084 at step 40, flat near -0.07 from about step 400. Mean negative-sample KL
  to the reference is high (0.6-1.4), so the policy moved a lot on wrong answers; real effect only known after the paired eval.
  Lesson: for the next round, count rows = groups x 8 before estimating, and cap max_steps.
- GRPO r1 paired eval (one vLLM server: merged SFT v1 as "base", + adapter checkpoint-640; thinking off, same sampling; serving path works):
  `modal run competition/modal_eval.py --model /mnt/halo/models/sft-v1-merged --label grpo_r1 --lora /mnt/halo/checkpoints/grpo-r1/checkpoint-640 --lora-rank 32`
  Spider dev: SFT v1 0.691 (matches the earlier 0.688) -> GRPO 0.744 (+5.3 points; original Qwen3-4B 0.651). Fresh s1000: 0.935 -> 0.987.
  Errors on Spider dev unchanged (86 -> 86); wrong 216 -> 174. SIDE EFFECT: average tokens per answer on Spider dev 34 -> 123.
  The longest failed replies (4,000+ characters) start a SQL block, then ramble "Wait, the user asked ..." and rewrite the query,
  although thinking is off. extract_sql takes the LAST fenced block, so a revised final answer is rewarded. Not yet measured: what share of
  answers do this and how much of the gain comes from them (results files keep per-item data only for failures).
  Caveat: one run, no seeds yet beyond the eval's own; general check on this adapter not run.
- GRPO r1 follow-up (run_eval.py now stores per_item = [id, label, tokens, fenced blocks]; label grpo_r1b; same command as before with --label grpo_r1b):
  Rerun reproduces: Spider dev 0.693 -> 0.745, fresh 0.938 -> 0.990 (3 seeds each, temp 0.6).
  Long answers: 12.1% of GRPO answers (350 of 2,883) exceed 150 tokens, 177 exceed 1,000 (likely the 1,024 cap); SFT v1 has 3 (0.1%).
  They are mostly WRONG: accuracy 0.277 on long answers vs 0.809 on short ones; 197 have 2+ code blocks (0.49 correct).
  So the gain does not come from the rambling: on the 750 items where GRPO never gives a long answer, accuracy goes 0.794 -> 0.847 (+5.3),
  and on the 211 items where it sometimes does, 0.333 -> 0.381. The rambling is a defect that costs accuracy (and tokens), not a hack that pays.
  Likely cause (not verified): sampling at max_completion_length 512 in round 1 cut some answers, the trainer saw them as bad; unclear why the
  policy drifted to it. Mean negative-sample KL of 0.6-1.4 fits a policy that moved far on wrong answers.
  General check, GRPO adapter vs SFT v1 (greedy): IFEval 0.738 vs 0.758, MMLU 0.605 vs 0.615, GSM8K off 0.904 vs 0.900, GSM8K on 0.868 vs 0.872,
  BFCL 0.900 vs 0.900. No SQL leakage. Cut-offs rise (IFEval 78 vs 45, MMLU 77 vs 48): the same rambling shows outside SQL.
- GRPO round 2 setup: reward now gives 0 to rambling answers (is_rambling: reply over 600 chars or 2+ code blocks; 12 tests pass).
  Merged r1 adapter: `modal run "competition/modal_grpo_data.py::merge" --adapter /mnt/halo/checkpoints/grpo-r1/checkpoint-640 --out /mnt/halo/models/grpo-r1-merged`
  Sampled 3,000 new prompts (seed 1, 2,000 Spider + 1,000 synthetic from the SFT set) x 8 from the r1 model: 24,000 answers, correct 18,818,
  wrong 2,174, error 2,921, no_sql 87; 3,153 (13%) are rambling; 237 lucky matches (1%); 1,303 mixed groups after rescoring, mean reward 0.762.
  `modal run "competition/modal_grpo_data.py::sample" --name r2 --model /mnt/halo/models/grpo-r1-merged --n 8`
  Training: competition/configs/grpo_qwen3_4b_sql_r2.yaml, 200 steps (about 18 min, about $1.2), timeout lowered to 2400 s.
- GRPO round 2 RESULT: worse, not kept. Trained 200 steps (1,336 s), adapter /mnt/halo/checkpoints/grpo-r2/checkpoint-{100,150,200}.
  `modal run competition/modal_eval.py --model /mnt/halo/models/grpo-r1-merged --label grpo_r2 --lora /mnt/halo/checkpoints/grpo-r2/checkpoint-200 --lora-rank 32`
  Spider dev (3 seeds): r1 model 0.740 -> r2 0.724 (SFT v1 0.693; Qwen3-4B 0.651). Fresh s1000: 0.988 -> 0.975.
  Rambling (answers over 150 tokens) 10.5% -> 7.4%, a small drop; accuracy of the clean answers also went down (0.796 -> 0.781).
  The length rule alone did not remove the behavior in 200 steps and the extra step cost accuracy. Decision: the submission candidate stays
  round 1 (checkpoint-640): 0.745 on Spider dev with 12% rambling answers, documented as a known limitation.
  Idea not tried: stop rambling at the source (a stop sequence / max_tokens cut in sampling, or SFT on short answers only), or a lower LR.
- Real application: `ice_hockey_draft` (NHL draft prospects: PlayerInfo 2,171 rows, SeasonStatus 5,485, height_info, weight_info). Source and license NOT
  verified: I believe it is a BIRD database (BIRD data is CC BY-SA 4.0 per its site) but web search did not confirm this database by name. Check
  before publishing. Whether Qwen3 saw it is unknown. 20 questions I wrote with gold SQL checked against the data (no tie-dependent answers):
  competition/app/ice_hockey_draft_questions.jsonl (database file stays outside the repo). 3 seeds, temp 0.6, thinking off.
  Commands: `modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label app_a --lora /mnt/halo/checkpoints/sft-v1/checkpoint-200 --lora-rank 32 --sets app --think-limit 200`
  and `... --model /mnt/halo/models/sft-v1-merged --label app_b --lora /mnt/halo/checkpoints/grpo-r1/checkpoint-640 --lora-rank 32 --sets app --think-limit 200`.
  Accuracy on the 20 questions: Qwen3-4B 0.433, SFT v1 0.500 (0.500 again on the second server), SFT+GRPO r1 0.617. About 2 questions per step: n is tiny.
  All three get the easy counts right (7 of 20 questions: 3/3 for all). Hard for all: "players who shoot right" (0/3 everywhere: guesses 'Right', the
  column holds 'R'), "never played a game" (0/3), "left-shooting players over 100 kg" (needs the weight_info join). Typical failure: height and
  weight are ids into height_info / weight_info, and the model compares the id column or uses `weight` as kilograms.
  GRPO answers on this set average 224 tokens (base 33, SFT 41): the rambling shows up on a new database too.
- Efficiency, thinking ON (first 200 Spider dev items, 1 seed, max 6,000 tokens, same server and SQL prompt):
  Qwen3-4B 0.610 at 954 tokens per answer; SFT v1 0.610 at 42 tokens (it skips the thinking block); SFT+GRPO r1 0.665 at 327 tokens.
  n=200, one seed: differences under about 3.5 points are noise, so the claim is "same accuracy at about 23x fewer tokens", not "better".
  Latency was not timed; tokens are the measure.
- GitHub App halo-competition checked by the user on Dec 5: installed with read/write on both bigyan08/halo and bigyan08/halo-private.
- Final merged checkpoint (/mnt/halo/models/grpo-r1-merged, served alone, no adapter; thinking off, temp 0.6, 3 seeds):
  `modal run competition/modal_eval.py --model /mnt/halo/models/grpo-r1-merged --label final_merged`
  Spider dev 0.738 +/- 0.006 (avg 111.3 tokens), fresh_s1000 0.990 +/- 0.008 (37.6 tokens). Runtime base+adapter gave 0.745 / 0.990:
  the merge costs 0.7 points, about one seed std. Manifest, SUBMISSION.md and model card now use the merged numbers (0.649 -> 0.738).
- Steps 1 and 2 of the literature-review plan (no GPU; notes in /home/bigyan/Desktop/halo-comp/research/, outside the repo). Script: sqlrl/analyze_results.py.
  Paired bootstrap over Spider dev items (seeds averaged per item, 10,000 resamples), `python sqlrl/analyze_results.py bootstrap A.json B.json`:
  SFT v1 -> GRPO r1 adapter +5.2 points, 95% CI [+3.7, +6.7]; SFT v1 -> final merged checkpoint +4.5 [+3.1, +6.0];
  r1 adapter -> merged -0.7 [-1.4, +0.1] (noise); GRPO r1 -> r2 -1.6 [-2.8, -0.3] (small but real: r2 is worse); fresh items SFT v1 -> GRPO r1 +5.2 [+2.8, +7.8].
  Ramble taxonomy (only stored failures, 150 per run; correct answers' replies were not saved): of 150 stored r1 failures, 66 ramble (all with
  wait/but/let-me text), 29 have 2+ blocks, 11 are cut off; the FIRST code block would be correct in only 1 of the 29 multi-block cases (r2: 2 of 46).
  So "grade the first block" is not a fix: the first attempt is mostly wrong too. (Does not cover correct rambling answers that it might break.)
  1,034 -> 961: sqlrl/prep_spider.py drops 73 dev questions whose gold answer is empty, 0 or NULL (usable_gold). State this in the writeup.
  Official test-suite eval: repo cloned (data/ts_eval/repo) but the distilled test-suite databases are only on Google Drive and Drive says "Quota exceeded"
  (gdown and direct download both failed on Dec 5). Retry later. Also needs all 961 replies per model, and results files keep replies only for failures:
  a rerun with replies saved is needed (about $0.4 per server, GPU).
- Replies-saved rerun (`--save-replies`; Spider dev only; files in data/sqlrl/results/rep_a_*.json (Qwen3-4B + SFT v1 adapter) and rep_b_spider_dev.json
  (merged final), too large for the repo): `modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label rep_a --lora /mnt/halo/checkpoints/sft-v1/checkpoint-200 --lora-rank 32 --sets spider_dev --save-replies`
  and `... --model /mnt/halo/models/grpo-r1-merged --label rep_b --sets spider_dev --save-replies`.
  Plain accuracy again: base 0.651, SFT v1 0.687, final 0.740 (earlier runs 0.649 / 0.688 / 0.738: reproduces).
  Robust accuracy = correct on the real database AND on both row-deleted copies (`python sqlrl/analyze_results.py robust FILE FUZZ_DIR`, 3 seeds):
  base 0.621, SFT v1 0.665, final 0.729. Share of correct answers that are only lucky: base 4.6%, SFT 3.3%, final 1.4%.
  Final minus base: +8.9 points plain, +10.8 robust. CAVEAT: these copies are our own check and the same kind of copies set the GRPO reward, so the final
  model was optimised against it (partly in-sample). The official test-suite databases (independent) are still to retry (Drive quota).
- Rejection-sampling SFT round on the merged GRPO-r1 model (no new sampling: reused the 3,000x8 r2 groups). sqlrl/build_rft_data.py keeps answers with
  reward 1.0 (robust on the fuzzed copies), one code block, under 600 chars: 3,441 rows (1,704 from the 1,174 prompts where the model rambled at least once,
  up to 2 rows each; 1,737 from other prompts, 1 each). `python sqlrl/build_rft_data.py --groups data/sqlrl/grpo/r2_fuzzed/groups.jsonl --out data/sqlrl/rft --seed 0`
  Config competition/configs/sft_qwen3_4b_sql_rft.yaml (LoRA r32, lr 2e-5, 2 epochs, seed 42): 54 steps, 254 s, eval_loss 0.063-0.066.
  `modal run competition/modal_train_sft.py --config sft_qwen3_4b_sql_rft.yaml`, then
  `modal run competition/modal_eval.py --model /mnt/halo/models/grpo-r1-merged --label rft_r1 --lora /mnt/halo/checkpoints/rft-r1/checkpoint-54 --lora-rank 32 --save-replies`
  RESULT (3 seeds, same server for both): Spider dev 0.743 (r1) -> 0.750; paired bootstrap +1.0 points, 95% CI [0.0, +2.0] (marginal);
  fresh 0.985 -> 0.988; avg tokens 108 -> 49; answers over 150 tokens 10.4% -> 2.7% (79 of 2,883); errors 72 -> 37, wrong 182 -> 214 (the ramble
  errors became short wrong answers). Robust accuracy (row-deleted copies) 0.729 -> 0.736, lucky share 1.4% -> 1.9%.
  Not yet: merged-checkpoint eval, general check, official test-suite check.
- FINAL MODEL (v2): /mnt/halo/models/final-v2-merged = Qwen3-4B + SFT + GRPO r1 (checkpoint-640) + rejection-sampling SFT (checkpoint-54), merged in turn.
  `modal run "competition/modal_grpo_data.py::merge" --adapter /mnt/halo/checkpoints/rft-r1/checkpoint-54 --out /mnt/halo/models/final-v2-merged`
  then `modal run competition/modal_eval.py --model /mnt/halo/models/final-v2-merged --label final_v2 --save-replies` and `... --label final_v2 --sets general`.
  Spider dev 0.752 +/- 0.008 (seeds 0.757, 0.759, 0.741; 53.4 tokens), fresh 0.992 +/- 0.008 (29.8 tokens). Paired bootstrap: base 0.651 -> 0.752 +10.1 [7.6, 12.6];
  SFT v1 -> final +6.5 [5.1, 7.9]; r1 merged -> final +1.2 [0.2, 2.2]. Robust accuracy 0.739 (base 0.621), lucky share 1.8%. Answers over 150 tokens 3.4% (99 of 2,883), right 27%.
  General check vs SFT v1: IFEval 0.743 vs 0.758, MMLU 0.613 vs 0.615, GSM8K off 0.908 vs 0.900, on 0.872 vs 0.872, BFCL 0.900 vs 0.900; IFEval cut-offs 57 (r1: 78, SFT: 45).
  Manifest, SUBMISSION.md and model card now describe the three-step recipe and these numbers. Efficiency with thinking ON was measured only on SFT v1 and GRPO r1, not on v2.
- License check of the generator models (license files read on Dec 5, not legal advice): DeepSeek-V4.1-Flash-1017 MIT, no output restriction;
  gpt-oss-120b Apache-2.0, usage policy only "comply with all applicable law"; MiniMax-M3 "MiniMax Community License": non-commercial grant, commercial use
  needs a visible "Built with MiniMax M3" and a one-time notice to MiniMax under $20M revenue, nothing about outputs or datasets (we used it only as a verifier;
  no rows came from it). Nebius Token Factory terms (current) could not be read; the archived Aug 2025 terms allow Nebius to use inputs and outputs to train
  speculative-decoding models unless zero data retention is on. We do not know if ZDR was on. Still open: origin and license of ice_hockey_draft (not found by name).
- Reproduce path written, NOT yet tested: competition/reproduce.sh (public Halo image, one H100): SFT -> merge -> offline GRPO -> merge -> rejection-sampling SFT -> merge,
  reading the released data (sft/train.jsonl, grpo/r1_fuzzed/groups.jsonl, rft/train.jsonl) from DATA_REPO (Hugging Face) or DATA_DIR; configs keep our /mnt/halo paths and the
  script rewrites them to $WORK. Faithful run: GRPO 941-step schedule with checkpoint-640 kept (--save_total_limit=40), about 85 min; whole chain about 2 h (retraining is exempt from the 30-min limit).
  Smoke test (2 steps per stage): `modal run competition/modal_reproduce_test.py` (about 12 min, about $0.8; asks first).
  Note: GRPO groups and rejection-sampling rows were sampled from OUR models, so a retrain sees slightly different models than the data was made with (offline data, accepted).
- Reproduce smoke test PASSED (`modal run competition/modal_reproduce_test.py`, public Halo hopper-1.3.0 image, 1x H100, MAX_STEPS=2, data from a local folder):
  all three stages trained, the three merges ran, the script printed "final model: /tmp/sqlrl_run/models/final-v2-merged". It checks the wiring only: the numbers are not
  reproduced, the full faithful run (941-step GRPO schedule) has not been run and its length (about 2 h) is an estimate. The Hugging Face download branch (DATA_REPO)
  is untested until the dataset repo exists. run.command in the manifest stays empty until then.
- Hockey demo on the final merged model (`modal run competition/modal_eval.py --model /mnt/halo/models/final-v2-merged --label app_final --sets app --save-replies`):
  0.550 (11 of 20, avg 66.7 tokens). Same 20 questions, thinking off, 3 seeds: base 0.433, SFT v1 0.500, GRPO r1 0.617, final 0.550. With 20 questions one question is 5 points:
  the final model is above base and SFT but below r1 by 1.3 questions, which is noise. Say that in the writeup, not "final is best here".
  Official test-suite databases: Drive still says "Quota exceeded" on Dec 5, second try.
- Writeup draft: competition/WRITEUP_DRAFT.md (placeholders in [brackets] for links, the hockey database license, the official test-suite check). General check vs BASE (not just SFT):
  IFEval 0.793 -> 0.743 (-5.0), MMLU 0.625 -> 0.613, GSM8K off 0.916 -> 0.908, on 0.900 -> 0.872, BFCL 0.880 -> 0.900; manifest notes and the draft now say instruction following dropped five points.
- Error audit of the final model (free, offline; `python sqlrl/analyze_results.py colorder FILE`; sample read by the assistant, not a human, 45 of 594 wrong answers, seed 1, so wide uncertainty):
  Execution errors (117 of 2,883): no such column/table 66, syntax/incomplete 31, ambiguous column 14, other 6.
  Wrong-but-runs, sample of 45: only the column order differs 6 (13%), value literal wrong (case 'Cat' vs 'cat', 'Left' vs 'L', 'Masters' vs 'Master', 'United States' vs a join) 8 (18%),
  gold quirk or ambiguous wording ("greater than any country": gold uses min, case-sensitive != on a lower-cased literal, count(*) vs count(distinct)) 10 (22%),
  missing DISTINCT 3 (7%), LIMIT 1 vs ties 2 (4%), genuine model errors (wrong table/column/join, invented value) 16 (36%).
  COLUMN ORDER: the official test-suite scorer (taoyds exec_eval.py) searches column permutations; our grade() does not. Accuracy with column order ignored (3 seeds):
  base 0.651 -> 0.696, SFT 0.687 -> 0.725, GRPO r1 0.740 -> 0.770, final 0.752 -> 0.786. Base to final: +10.1 strict, +9.0 with order ignored, so a small part of our gain is learning Spider's column-order habit.
  Decision: keep the strict grader as the headline (conservative, fixed before results), report the order-insensitive number next to it, and say why.
- PRE-REGISTERED RULE for the weight-interpolation sweep (written before any result): blend W(a) = base + a * (final - base) for a in {0.9, 0.8, 0.7, 0.5}; per model run Spider dev (3 seeds, strict),
  fresh_s1000 and the general check. Candidates = a with Spider dev >= 0.742 (within 1.0 point of a=1.0 at 0.752) and fresh >= 0.98. Among candidates take the highest IFEval; if none beats a=1.0's IFEval (0.743)
  by at least 2.0 points, keep a=1.0 and report the sweep as a negative result. Whatever is chosen is the submitted model.
- Weight-interpolation sweep, W(a) = base + a*(final - base), command `modal run competition/modal_blend.py` then `modal run competition/modal_eval.py --model /mnt/halo/models/blend-a<a> --label blend<a> [--save-replies | --sets general]`. Spider dev (3 seeds) / fresh / IFEval / MMLU / GSM8K off / GSM8K on / BFCL:
  a=1.0 (final) 0.752 / 0.992 / 0.743 / 0.613 / 0.908 / 0.872 / 0.900
  a=0.9 0.747 / 0.987 / 0.754 / 0.615 / 0.904 / 0.868 / 0.900
  a=0.8 0.747 / 0.988 / 0.769 / 0.615 / 0.916 / 0.896 / 0.900
  a=0.7 0.738 / 0.977 / 0.784 / 0.632 / 0.908 / 0.892 / 0.890
  a=0.5 0.704 / 0.982 / 0.795 / 0.632 / 0.908 / 0.928 / 0.860
  Base: 0.651 / 0.938 / 0.793 / 0.625 / 0.916 / 0.900 / 0.880.
  Pre-registered rule applied: candidates with Spider >= 0.742 and fresh >= 0.98 are a=0.9 and a=0.8; a=0.8 has the highest IFEval (0.769, +2.6 over a=1.0, rule needs +2.0), so the rule picks a=0.8.
  Caveats: IFEval has 541 prompts (standard error about 1.8 points), so +2.6 is a small difference; Spider dev -0.5 vs final is inside the noise. Not yet adopted: it changes the submitted model, the reproduce script and every number in the writeup.
- Official test-suite scorer (Zhong et al. 2020; databases from the Drive file, which downloaded on the Dec 5 retry; scorer taoyds/test-suite-sql-eval, --etype exec, accepts any column order) on the saved replies, our 961 questions, 3 seeds. Command: `python sqlrl/test_suite_eval.py RESULT.json --repo data/ts_eval/repo --db data/ts_db/database`
  base 0.615 (0.614/0.617/0.614), SFT 0.677, GRPO r1 0.710, final 0.725 (0.730/0.728/0.717). Base to final +11.0 points. Our own strict grader: 0.651 / 0.687 / 0.740 / 0.752. The scorer was sanity-checked first (gold as prediction 1.000, "SELECT 1" 0.000).
  Note: my first run read the "easy" column (0.894) instead of "all"; caught by the sanity check before any number was recorded elsewhere.
- Full reproduction started Dec 5 (user approved, cap about $12, expected about 2 h): `modal run --detach competition/modal_reproduce.py` (runs `bash competition/reproduce.sh` in halo:hopper-1.3.0, DATA_DIR = local copies of sft/train.jsonl, grpo/r1_fuzzed/groups.jsonl, rft/train.jsonl; GRPO trains the full 941-step schedule and keeps checkpoint 640 as in the original). Result model saved to Volume /mnt/halo/models/repro-final-merged; next: score it with modal_eval.py (3 seeds) and compare with 0.752.
- White Circle (Dec 5, user approved the audit): environment 8ff5c5a1-4511-453e-9a4f-16d06cc946fa (us). Four policies created from competition/whitecircle_policies.json
  (ids in order: Skipped join or condition b99ef636-ac25-464c-8bbf-5e33da947707, Hardcoded result 0513dfe3-5c8a-4285-a7c2-c1ffcbd17709, Write or destructive statement 1afcdc9b-9cf5-413b-96c4-e10f9561870f, Rambling or several answers 720ae5e0-8e49-4310-854c-1952aa4f07df).
  Run through `modal run competition/modal_whitecircle.py --args "<bash command>"` (key from the Modal secret `whitecircle`, never from a repo file).
  Pilot: 40 sampled answers (20 "lucky" = right on the real database, wrong on the row-deleted copy; 20 clean = right on both), policy "Skipped join or condition" only
  (`python scripts/before_training/score_offline_grpo.py competition/configs/whitecircle_audit_join.yaml --input competition/wc_audit/rows.jsonl --output OUT`).
  PROBLEM: the project's per-second event limit rejected most requests ("Rate limit exceeded"). Default settings scored 2 of 40, max_concurrency 1 scored 4, max_retries 20 scored 10, 4-row chunks with 8 s pauses scored 15.
  What was scored (partial, not a result): clean 0 of 7 flagged, lucky 2 of 8 flagged. Far too few rows to say anything. Credits used: not known (the failed requests may not be billed; check the dashboard).
  Next: ask #support-whitecircle what the project's event limit is and whether it can be raised, then rerun the 40 rows; only then scale to a few hundred.
- White Circle dropped (Dec 5, user decision): the project's event rate limit rejected most scoring requests, other participants report the same, and the organizers had not answered. The pilot tooling (policies file, audit rows, launcher) is removed from the working tree; it is in git history at commit df5cf8b3. White Circle is NOT claimed in submission.yaml `partner_tracks` or in the writeup's Platforms used, because nothing from it is part of the result.

## Full reproduction finished (2026-12-05)
- Command: `modal run --detach competition/modal_reproduce.py` (runs `bash competition/reproduce.sh` on one H100, public Halo image, released-format data).
- Result: exit code 0, 6,159 s (102.7 min). Stage ends: SFT+merge 989 s, GRPO+merge 5,843 s, RFT SFT+merge 6,159 s.
- Output: /mnt/halo/models/repro-final-merged. Eval: `modal run competition/modal_eval.py --model /mnt/halo/models/repro-final-merged --label repro_final` (running; compare with 0.752).
- Matched-steps Spider-only ablation started in parallel: `modal run --detach competition/modal_train_sft.py --config sft_qwen3_4b_sql_spider_only.yaml --overrides "--num_train_epochs=3.8 --output_dir=/mnt/halo/checkpoints/sft-spider-only-matched"` (same recipe and seed, about 200 steps like the full SFT).

## Reproduction eval and matched ablation (2026-12-05)
- Reproduction: `modal run competition/modal_eval.py --model /mnt/halo/models/repro-final-merged --label repro_final`: Spider dev 0.751 +/- 0.006 (original 0.752), fresh 0.992, 54.4 tokens. Reproduces.
- Matched ablation: `modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label sft_spider_only_matched --lora /mnt/halo/checkpoints/sft-spider-only-matched/checkpoint-202 --lora-rank 32` (202 steps, 911 s train):
  Spider dev 0.705 (base 0.652, full SFT 0.688); fresh 0.855 (base 0.940, full SFT 0.933).
  At equal steps Spider-only is better on Spider dev and much worse on fresh. The earlier "synthetic rows carry the gain" reading was a compute confound. Writeup corrected.

## Judge-style eval path (2026-12-05)
- Sweep table added to WRITEUP_DRAFT.md (rule picked a=0.8, not adopted; final model stays a=1.0).
- New: `sqlrl/make_eval_bundle.py` (Spider dev items + only the 20 dev databases, 102 MB, for the HF eval dataset; `--model __gold__` on the bundle scores 1.000 on 961 items) and `competition/run_eval.sh` (serve with vLLM, wait, 3-seed eval, result outside the repo; syntax checked, NOT yet run on a GPU).
- Measured eval durations on Modal (app start to stop, one model, Spider dev + fresh, 3 seeds each): about 3 to 4 min including model load. Well inside the 30-minute budget.
- Next: run `bash competition/run_eval.sh` on Modal in the vLLM image from a clean checkout (about $0.5) before filling run.command.
- Judge-style eval check on Modal: `modal run competition/modal_run_eval.py` (runs `bash competition/run_eval.sh` in the vLLM image, repro-final-merged, eval bundle copied in): exit 0, 148 s, Spider dev 0.751 +/- 0.004 over 3 seeds, 53.3 tokens.
- Dropped the 20-question real-database demo (`ice_hockey_draft`): neither of us could find its source or license. Removed from the writeup, model card and manifest notes; question file and its result files removed from the repo (history keeps them). Manifest notes also corrected: the matched ablation, reproduction and test-suite scorer replace the old "synthetic rows carried the gain" and "test-suite databases not downloaded" text.

## Hugging Face upload (2026-12-05, repos private until the final step)
- Repos: model Bigyan08/qwen3-4b-sql-halo (merged final-v2-merged, from Modal with the `hf-token` secret: `modal run competition/modal_hf_upload.py`), datasets Bigyan08/sqlrl-sft-data (sft/train.jsonl, sft/provenance.jsonl, grpo/r1_fuzzed/groups.jsonl, rft/train.jsonl, card) and Bigyan08/sqlrl-spider-dev-eval (961 items + 20 databases, card). Secret scan of the uploaded files: clean.
- Judge-style check from the Hub: `modal run competition/modal_run_eval.py --model Bigyan08/qwen3-4b-sql-halo --eval-repo Bigyan08/sqlrl-spider-dev-eval`: exit 0, 228 s including both downloads, Spider dev 0.753 +/- 0.009 (3 seeds). Manifest run.minutes = 4.
- Model card fixed: general check now compared with base (IFEval 0.743 vs 0.793), not the SFT model.

## Adopted the a = 0.8 blend as the submitted model (2026-12-05)
- Why: the pre-registered rule picked it; the user approved the ranked plan that includes it. Costs 0.5 points on Spider dev (paired bootstrap blend vs final -0.5, 95% CI [-1.4, +0.4]) and 1.0 point on the test-suite scorer (0.725 -> 0.715); IFEval 0.743 -> 0.769.
- Free analysis of saved replies (cd sqlrl; `python analyze_results.py bootstrap/robust/colorder ...`, `python test_suite_eval.py ...`): base -> blend +9.6 [+7.3, +12.0]; robust 0.733 (lucky share 1.9%); column order ignored 0.783 (strict 0.747); test-suite 0.715 (0.715/0.721/0.709).
- Code: `sqlrl/blend_weights.py` (shared), `competition/modal_blend.py` now calls it; `modal run competition/modal_blend.py --final /mnt/halo/models/final-v2-merged --alphas 0.8 --prefix recheck-a --same-as /mnt/halo/models/blend-a0.8` passed (tensor-for-tensor equal). `competition/reproduce.sh` has stage 4 (blend).
- Rebuilt model blended: `modal run competition/modal_blend.py --final /mnt/halo/models/repro-final-merged --alphas 0.8 --prefix repro-blend-a`; eval `modal run competition/modal_eval.py --model /mnt/halo/models/repro-blend-a0.8 --label repro_blend0.8`: Spider dev 0.740 +/- 0.002 (40.0-ish tokens: 38.3), fresh 0.993. Original blend: 0.747 / 0.988.
- HF model replaced by the blend (`modal run competition/modal_hf_upload.py --src /mnt/halo/models/blend-a0.8`). MISTAKE caught by the Hub eval: the old sharded weights and index stayed in the repo, so the first Hub eval (0.752, 51.6 tokens) still served the unblended model. Deleted the old shards and index with huggingface_hub; second Hub eval from the clean repo: 0.749 +/- 0.005, 41.7 tokens, 185 s. Lesson: upload_folder does not delete files.
- Docs made consistent with one set of numbers (the rerun values: base 0.651, SFT 0.687, GRPO 0.740; the first-run values 0.649/0.688/0.738 are kept only as "earlier runs"): WRITEUP_DRAFT.md, MODEL_CARD.md, SUBMISSION.md, submission.yaml.
- Read 100 random SFT rows (seed 2026; 53 Spider, 47 synthetic): all SQL plausible, no garbage. Spider rows contain a few noisy gold labels (about 4 of 53). Synthetic rows are narrower in style: across all 6,858, 62% of questions start with "List" (Spider rows 7%), 21% contain a raw column name with an underscore (Spider 0.2%), 18% use HAVING (Spider 6%). Matches the matched-ablation result (synthetic rows protect fresh items but add nothing on Spider dev).
- Discord note (White Circle): limit raised from 5 to 10 events/s for all hackathon projects. Not acted on; White Circle stays dropped unless the user decides otherwise.

## Real-application test on the Met Museum Open Access data (2026-12-05)
- Why this database: neither of us could find `ice_hockey_draft`; research (reports/Licensed real database for SQL test.md) found KaggleDBQA did not clear (1 of 8 source databases ACCEPT, provisional and single-table; 2 ODbL; 5 unverified). Fallback: Met Museum Open Access, CC0 1.0 (README text: "waived all copyright and related or neighboring rights ... using Creative Commons Zero"; repo LICENSE file is CC0 1.0 Universal; both read by us on Dec 5). Images are not part of it.
- Built with `python sqlrl/build_met_db.py --csv MetObjects.csv --out met_open_access.sqlite` (seed 7, 30,000 of about 470,000 objects, 9.2 MB): tables departments (19), classifications (620), artists (4,335), objects (30,000), object_artists (13,784), object_tags (24,122). The CSV and the db live outside the repo.
- 31 questions with gold SQL written BEFORE any model ran on them (this commit predates the runs): competition/app/met_questions.jsonl. I looked at the data (counts, top values), not at model outputs. One gold query was corrected before freezing (earliest begin year: SQLite sorts NULL first; question now says "recorded", gold ignores NULL). No ties in the gold answers (checked).
- Protocol: same prompt as everywhere (sqlrl/prompts.py), no hints, temperature 0.6, 3 seeds, thinking off; base, step-3 (unblended) and the submitted blend, same server settings. Report counts out of 31; with 31 questions one question is 3.2 points, so no ranking claims.
- Met results (3 seeds, `modal run competition/modal_eval.py --model <m> --label met_<x> --sets met --save-replies`): base 0.677 (21/31 each seed), final (unblended) 0.806 +/- 0.026, blend 0.817 +/- 0.015, tokens 35.1 / 49.2 / 32.9. Blend beats base on 8 questions, loses on 2. Read the replies: base returns name+count where only the name was asked (met-03, met-26); all models write 'female' for 'Female' (met-08) and sort NULL years first (met-17). Repo on HF (private): Bigyan08/met-open-access-sql-test (CC0). Cost about $1 (est.).

## BIRD dev, out-of-distribution check (2026-12-05) - protocol written before any run
- Data: official dev.zip (dev_20240627, 1,534 questions, 11 databases, 1.4 GB) from the BIRD site; used for evaluation only, no BIRD file is redistributed (the BIRD site says CC BY-SA 4.0, the paper's datasheet says CC BY-NC 4.0: the sources disagree, so we only link). `python sqlrl/prep_bird.py` keeps 1,531 questions whose gold query runs (5 s limit) and returns something other than empty, 0 or NULL.
- Headline set = no hint (our model was trained without BIRD's evidence hints); secondary, labelled set = question plus the hint. Same prompt format as everywhere (sqlrl/prompts.py), temperature 0.6, 3 seeds, thinking off, max 1,024 new tokens, same vLLM image. Models: base Qwen3-4B and the submitted blend, each with both sets. Our grader (strict column order, 5 s query limit) is not the official BIRD scorer, and our base is not comparable to published BIRD numbers (those use hints, greedy decoding and another grader). Report whatever comes out.
- Command: `modal run competition/modal_eval.py --model <model> --label bird_<x> --sets bird_nohint,bird_hint`.
- BIRD dev results (3 seeds, `modal run competition/modal_eval.py --model <m> --label bird_<base|blend> --sets bird_nohint,bird_hint --save-replies`): no hint base 0.192 (0.192/0.187/0.197), submitted blend 0.233; hint base 0.369, blend 0.378. Paired bootstrap (analyze_results.py bootstrap): no hint +4.1 [+2.5, +5.7], hint +0.9 [-1.0, +2.8], n=1531. Labels (last seed, no hint): base 301 correct / 1003 wrong / 227 error; blend 356 / 896 / 278 error. Tokens 49.2 vs 72.8 (no hint).
- Problems on the way: the first two runs crashed because `grade` raises (by design) when a gold query fails, and with 64 queries graded at once some heavy BIRD gold queries passed 5 s. Fix: `SQLRL_SQL_TIMEOUT` env var in sqlrl/reward.py (default 5, unchanged for training and all earlier numbers; modal_eval sets 30 for the bird sets); modal_eval now prints the error tail when run_eval fails. About $1 of the spend went to the two crashed runs.

## Greedy run (2026-12-05), protocol written before the run
- Why: published small-model numbers are mostly greedy; ours are sampled at temperature 0.6. Question: how much does greedy change base and the submitted blend on Spider dev and fresh items? Same prompt, thinking off, max 1,024 tokens, temperature 0, seeds 0 1 2 (they should agree). Models: base and the submitted blend. Command: `modal run competition/modal_eval.py --model <m> --label greedy_<x> --sets spider_dev,fresh_s1000 --temperature 0 --save-replies`. Then the official test-suite scorer on the saved replies.
- Greedy results (temperature 0, 3 seeds, `--temperature 0 --save-replies`): Spider dev base 0.660 (0.659/0.660/0.661), submitted blend 0.746 (0.745/0.746/0.746); paired bootstrap +8.6 [+6.0, +11.3], n=961. Fresh: base 0.932, blend 0.997. Test-suite scorer on the greedy replies (seed 0): base 0.618, blend 0.721 (+10.3). Tokens 31.5 vs 39.7. Compare sampled (0.6): 0.651/0.747, test-suite 0.615/0.715. So greedy vs sampled moves base +0.9 and the blend -0.1.

## Near-duplicate check, training questions against each eval set (2026-12-05)
- `python sqlrl/overlap_report.py --train sft/train.jsonl --eval NAME=items.jsonl ...`: for each eval question, the word-set Jaccard to its nearest question among the 13,434 training questions. No eval question has an identical word set to a training question.
- Eval questions whose nearest training question has Jaccard >= 0.5 / 0.6 / 0.7: Spider dev 366 / 114 / 0 of 961; fresh 74 / 22 / 0 of 200; Met 7 / 1 / 1 of 31; BIRD no hint 58 / 10 / 2 of 1,531. Mean nearest Jaccard 0.45, 0.45, 0.44, 0.32.
- Gain by closeness on Spider dev (sampled, 3 seeds, base vs submitted): nearest < 0.5 (n=595): 0.612 to 0.698, +8.6; 0.5-0.6 (n=252): +11.2; >= 0.6 (n=114): +11.4. So the gain does not come from the close neighbours: the 595 questions with no close training question gain as much as the whole set (+8.6).
- Limits: word overlap only, no paraphrase detection; the SQL side is not compared.

## reproduce.sh smoke test from the Hub (2026-12-05)
- `modal run --detach competition/modal_reproduce.py --smoke --from-hub`: DATA_REPO=Bigyan08/sqlrl-sft-data downloaded in the container, all four stages ran at 2 steps each, including the new blend stage. Exit 0, 1,002 s, blended model written. Checks the chaining and the download, not the numbers (the full run was verified earlier: 0.751 final, blend 0.740).

## Why BIRD answers fail to run (2026-12-05, from the saved replies of the submitted model, no-hint set, seed 0)
- 285 error replies (the count printed on the saved seed-0 run). Each reply's SQL was re-run on the real database: 203 (71%) "no such column", about 30 syntax errors from unquoted names (reserved words such as `order`, names with spaces or brackets such as `First Date` or `FRPM Count (K-12)`), the rest scattered (EXCEPT/INTERSECT pieces, joins).
- Typical case: the real column is `Percent (%) Eligible Free (K-12)` and the model writes `percent__percent__eligible_free__k_12`, or `FRPMCount` for `FRPM Count (K-12)`. Spider's names are clean words, BIRD's are not, so this is a naming shift rather than a reasoning failure.
- Not tested: whether a fix (training rows with messy quoted names, or a prompt that shows quoting) would raise the score. The analysis script was a one-off and is not committed.

## Fuzz recall test (2026-12-05), protocol written before the run
- Question: the reward only counts a correct answer if it also matches on two row-deleted copies. How many wrong-but-lucky answers does that catch (recall), and how many equivalent answers does it wrongly reject?
- Method: take the gold query of every Spider dev question (961) and apply single-edit mutations (change LIMIT, flip ASC/DESC, change a comparison, AND to OR, drop or add DISTINCT, COUNT to COUNT DISTINCT, MAX/MIN and SUM/AVG swaps, drop the last condition, shift the first integer constant, JOIN to LEFT JOIN). Keep mutants that run and give the gold answer on the real database (the ones the old reward would have paid). Ground truth: the official test-suite databases (about 110 variants per database, Zhong et al.): a mutant that differs from gold on any of them is truly wrong, the rest are treated as equivalent.
- Report: recall = truly wrong mutants that fail on at least one of our two copies; false rejects = equivalent mutants that fail on one; per mutation type. Limits: the mutations are mine and are single edits; the test suite is not perfect truth.
- Command: `python sqlrl/fuzz_recall.py --ts-db <test-suite database dir> --out <result.json>`; no GPU.
- Fuzz recall results (`python sqlrl/fuzz_recall.py`, 961 gold queries, 13 single-edit mutations; result in competition/results/fuzz_recall.json): 1,252 mutants still match the gold answer on the real database; the test-suite databases call 432 of them truly wrong and 820 equivalent. Our two row-deleted copies catch 26 of the 432 truly wrong (recall 6.0%) and reject 48 of the 820 equivalent ones (5.9%).
- By mutation: ADD DISTINCT is 825 of the 1,252 (mostly harmless, recall 3.0% of the 271 wrong ones); `>`/`<` to `>=`/`<=` 4.8% recall (63 wrong); JOIN to LEFT JOIN 17.7% recall and 19% rejects of equivalent ones (deleted rows break foreign keys, so a LEFT JOIN differs there while it agrees on the test suite, whose databases keep them intact); the other types have fewer than 15 matching mutants each, too few to read.
- Reading: row deletion catches luck that depends on the specific rows (a constant answer, a lucky LIMIT; the 2.2% audit), but it barely touches near-miss logic such as DISTINCT or boundary changes, which need extra rows to show. The fuzz reward is a partial guard, not an equivalence check; the official test-suite scorer (which adds rows) remains the stronger check and is what the writeup should lead with. Not tested: whether adding rows (as the test suite does) in the reward would have changed training.

## BIRD quoting test, step 1: prompt note (2026-12-06), protocol written before the run
- Question: 71% of the submitted model's BIRD error replies are "no such column" because it rewrites names like `Percent (%) Eligible Free (K-12)` into `percent__percent__eligible_free__k_12`. Is that a copying failure that one line in the prompt fixes, with no training?
- Method: same BIRD dev no-hint set (1,531 questions), thinking off, temperature 0.6, seeds 0 1 2, 1,024 max tokens, for base and the submitted blend. Only change: this line is appended to the user message (`--note`): "Copy table and column names exactly as they appear in the schema. Wrap any name that has spaces or punctuation, or that is a reserved word, in double quotes." The default prompt is unchanged (the note is opt-in, so every earlier number and the submitted eval stand).
- Compare with the earlier no-note runs (base 0.192, blend 0.233; errors last seed 227 / 278): accuracy, error count, and a paired bootstrap on the same items. A prompt note is a test of the cause, not a change to the submission: the submitted eval command uses no note.
- Command: `modal run competition/modal_eval.py --model <m> --label birdnote_<base|blend> --sets bird_nohint --save-replies --note "<the line>"`. Cost about $1 (est.), two H100 jobs.
- If the note helps a lot, step 2 (training rows with messy quoted names) is the real fix and would need a new training run; if not, the failure is not just copying and step 2 is not worth it. Not run until the result of step 1 is read.
- Result (run 2026-12-06, 3 seeds, no hint, same 1,531 items, thinking off, temperature 0.6, `--note` as above): base 0.179 (0.174/0.176/0.187) against 0.192 without the note; blend 0.221 (0.217/0.229/0.217) against 0.233. Error replies per seed: base 170/163/160 (were 219/226/227), blend 294/273/277 (were 285/285/278). Paired bootstrap, note minus no note: base -1.3 [-2.5, -0.1], blend -1.2 [-2.4, -0.0].
- Reading: the note cut the base model's error replies by about 30%, but those became wrong answers, so its accuracy fell. For the submitted blend the error count did not move and accuracy fell by about a point (the interval touches zero). So a prompt instruction does not fix the mangled column names; step 2 (training rows with messy quoted names) is not supported by this test and was not run. Limits: one note wording, one prompt position; a trained fix is untested.

## Teacher gap pilot (2026-12-06), protocol written before the run
- Question: is there a hosted teacher clearly stronger than the ones that wrote our synthetic rows? If not, more teacher distillation has no headroom to use.
- Method: `sqlrl/pilot_generators.py`, the same 200 Spider-train questions (sampling seed 0, dev questions excluded), the same prompt, temperature 0.2, max 4,096 tokens (room for reasoning models; the first pilot used 2,048), graded on the real database against gold. Teachers: `deepseek-ai/DeepSeek-V4-Pro-0813` and `zai-org/GLM-5.2`, budget $1.50 each, $3 in all. Earlier pilot to beat: MiniMax-M3 0.78, DeepSeek-V4.1-Flash 0.75, Qwen3.8-27B 0.75, gpt-oss-120b 0.675 (accuracy against gold; our student scores 0.747 on Spider dev, a different set).
- Bar, set before looking: a teacher counts as clearly stronger only at 0.85 or more. Below that, no shadow SFT run. Not tested here: whether a teacher solves the questions our student gets wrong (needs the saved replies).
- Command: `python sqlrl/pilot_generators.py --items ../data/sqlrl/train_spider/items.jsonl --dev ../data/sqlrl/spider_dev/items.jsonl --models deepseek-ai/DeepSeek-V4-Pro-0813 zai-org/GLM-5.2 --budget 3 --max-tokens 4096 --out ../data/sqlrl/pilot2`
- Result (200 Spider-train questions, temperature 0.2, 4,096 max tokens, no API errors): DeepSeek-V4-Pro-0813 0.755 (300.9 completion tokens, $0.377, $1.88 per 1,000 rows); GLM-5.2 0.795 (472.4 tokens, $0.539, $2.69 per 1,000 rows). Earlier best: MiniMax-M3 0.78.
- Reading: neither reaches the 0.85 bar set before the run, and GLM-5.2 is within 1.5 points of the best earlier teacher on 200 questions (one standard error is about 3 points), so no available teacher is shown to be stronger than the ones we used. The shadow SFT run is not started. Limits: Spider-train questions only, one sample each, no thinking control; the same-schema rows say nothing about BIRD-style names. Raw replies in ../data/sqlrl/pilot2 (outside the repo).

## Offline scaffold test on saved BIRD replies (2026-12-06), protocol written before the run
- Why: arXiv 2505.19988 (GPT-4o, no training) reaches the top of BIRD with profiling metadata, schema linking, a 3-candidate execution vote and SQL repair. That pipeline wraps a model and the judges run the fixed eval command, so it cannot change the judged score; two of its cheap parts can be tried on replies we already saved, on CPU, with no new model calls.
- Method (`sqlrl/scaffold_offline.py`, saved BIRD no-hint replies of base and the submitted blend, 3 seeds, 1,531 questions, the same grader and 30 s timeout as the evals): (a) identifier repair: when a reply fails with "no such column", replace the unknown name with the real column of that database whose normalized name (lower case, letters and digits only) is closest, if the match is unique and at least 0.8 similar, up to 5 rounds, and quote it; (b) execution vote over the 3 seeds: two or more agreeing results win, else the seed-0 reply; (c) both together (repair, then vote). Nothing else about the reply is changed.
- Report: accuracy per variant against the single-seed mean already logged (base 0.192, blend 0.233), how many replies repair changed and how many of those became correct, paired bootstrap per variant.
- Limits: repair uses the database schema, which a deployed system also has; the gold answer is never read when repairing. It does not fix syntax errors from unquoted names. A scaffold result is reported as "model plus scaffold" and never as the model's own score.
- Result (`sqlrl/scaffold_offline.py`, saved BIRD no-hint replies, 3 seeds, 1,531 questions; gold answers computed once with a 300 s limit, same comparison rule as `reward.grade`): the raw column reproduces the logged accuracy (blend 0.233/0.233/0.233, base 0.192/0.187/0.197).
  - Blend: identifier repair changed 520 replies, of which 12 became correct (none was correct before): single-seed accuracy 0.2358/0.2351/0.2351 (+0.2 to +0.3 points). Vote over 3 seeds 0.2364 (+0.3); repair then vote 0.2391 (+0.6).
  - Base: repair changed 410 replies, 1 became correct (+0.0 to +0.1); vote 0.1940 (+0.2); repair then vote 0.1940.
- Reading: the paper's two cheap steps move our BIRD score by well under a point, so they are not worth a scaffold section beyond this line. Most "no such column" replies are not fixed by renaming one column: after the rename they still fail or return a wrong answer. Not diagnosed which. No bootstrap run: the gains are smaller than the single-seed spread. The paper's profiling metadata, schema linking and few-shot parts were not tried (they change the prompt, which our model was not trained on).

## Regression check, paired (2026-12-06), protocol written before the run
- Why: the blend scored IFEval 0.769 against base 0.793 (-2.4, 541 prompts) and was within noise on MMLU, GSM8K and BFCL, but those runs were single, small and unpaired, and the judges run their own general check. Question: is any drop real?
- Method: `sqlrl/general_check.py` now stores per-prompt 0/1 results (`per_item`) and takes `--mmlu-n` and `--gsm-n`. Base (Qwen/Qwen3-4B) and the submitted blend (`/mnt/halo/models/blend-a0.8`), same server image and flags, temperature 0, no SQL prompt: full IFEval (541, strict), MMLU 1,500 questions, GSM8K 1,000 (thinking off and on), BFCL simple (100). Command: `modal run competition/modal_eval.py --model <m> --label reg_<base|blend> --sets general --general-n 1500,1000`. Two H100 jobs, about 2 USD (est.).
- Read-out: paired bootstrap over prompts of blend minus base per task. A regression counts as real when the 95% interval excludes zero on the negative side. Temperature 0 has no seed noise, so the only noise is which prompts were drawn. The new MMLU/GSM8K samples are larger than the earlier checks (400 and 250) and are reported as new numbers, not merged with the old ones.
- If a regression is real, the options are a larger base share in the blend (a = 0.7 had IFEval 0.784, Spider dev 0.738, fresh 0.977, which fails the rule fixed earlier) or leaving it and stating it. Changing the submitted model would rerun the reproduce check and every number in the submission files, so that needs a decision from the user.
- Result (2026-12-06, temperature 0, same prompts for both models, per-prompt results in `data/sqlrl/results/reg_{base,blend}_general_base.json`; paired bootstrap over prompts, blend minus base, 95% interval): IFEval strict (541) base 0.782, blend 0.776, -0.6 [-3.9, +2.8]; MMLU (1,500) 0.647 vs 0.629, -1.9 [-3.1, -0.6]; GSM8K thinking off (1,000) 0.920 vs 0.914, -0.6 [-2.0, +0.8]; GSM8K thinking on (1,000) 0.914 vs 0.907, -0.7 [-2.6, +1.1]; BFCL simple (100) 0.880 vs 0.900, +2.0 [-3.0, +7.0].
- Reading: the IFEval drop of 2.4 points in the earlier single run is not shown by this run. Base scored 0.793 before and 0.782 now on the same 541 prompts at temperature 0, so one run varies by about a point on its own (vLLM batching), and the paired interval spans zero. The one drop that excludes zero is MMLU, about 2 points (blend 61 questions worse against 33 better); GSM8K is 0.6 to 0.7 lower with intervals that include zero, and BFCL has only 100 items. Answers to MMLU were also shorter for the blend (8 vs 14 tokens), so part of the gap may be answer format, not knowledge: not examined. The earlier 400-question MMLU (0.625 vs 0.615) pointed the same way but was too small to show it.
- Cost: two H100 jobs, about 2 USD (est.). Not changed: the submitted model, the manifest and the limitations text.

## Edit-type recall table for the counterfactual-copy check (2026-12-06), protocol written before the run
- Why: the fuzz-recall test used only row deletion (6.0% recall, 5.9% false rejects). The closest published work (Rai et al., arXiv 2611.34363; Zhong et al. 2020 for the test suites) uses other edits too. Question: which copy edit catches which near-miss, and what does each cost in wrongly rejected equivalent queries?
- Method (`sqlrl/fuzz_edit_recall.py`, new; `sqlrl/fuzz.py`, which the reward uses, is unchanged): the same 961 Spider dev gold queries, the same 13 single-edit mutations and the same truth as before (a mutant that differs from gold on any official test-suite database is truly wrong, the rest equivalent). Per mutant that still matches the real database, whether it survives each copy type: delete (the two existing row-deleted copies), duplicate (every table's rows plus an exact second copy of every fourth row, constraints dropped), reverse (every table rewritten in reverse rowid order, which exposes luck on ties and unordered LIMIT). Report recall and false-reject rate per edit, for each pair and for all three together, overall and per mutation type.
- Read-out: the bar for "adds something" is a recall gain over delete alone that a bootstrap interval over questions separates from zero, at a false-reject rate no worse than doubling delete's 5.9%. Limits: the mutations are mine and single edits; test-suite truth is not perfect; duplicate rows can break key assumptions that a semantically equivalent query relies on (that shows up as false rejects, and is part of what is measured).
- Command: `python sqlrl/fuzz_edit_recall.py --ts-db <test-suite database dir> --out competition/results/fuzz_edit_recall.json`; CPU only.
- Result (`sqlrl/fuzz_edit_recall.py`, same 961 gold queries, 13 mutations, truth from the official test-suite databases; 1,252 mutants still match the real database: 432 truly wrong, 820 equivalent; 890 questions; per-mutant rows in competition/results/fuzz_edit_recall.json; intervals are a bootstrap over questions, 2,000 draws):
  - delete (the reward's current check): recall 6.0% [3.9, 8.3], false rejects 5.9% [4.3, 7.5] (reproduces the earlier run exactly).
  - duplicate: recall 35.0% [30.4, 39.6], false rejects 4.4% [3.0, 5.8]. Against delete: +29 points of recall [+23.6, +34.0], false-reject change -1.5 points [-3.7, +0.6].
  - reverse: recall 1.4% [0.4, 2.6], false rejects 0.2%.
  - delete + duplicate: recall 40.0% [35.5, 44.9], false rejects 10.2% [8.2, 12.3]; delete + duplicate + reverse 40.5% / 10.5%.
  - By mutation (truly wrong mutants, recall delete / duplicate / reverse): ADD DISTINCT (271) 3% / 49% / 1%; JOIN to LEFT JOIN (62) 18% / 3% / 0% with delete wrongly rejecting 19% of its 242 equivalent mutants and duplicate 4%; `>`/`<` to `>=`/`<=` (63) 5% / 3% / 0%; the other types have 8 or fewer wrong mutants each, too few to read.
- Reading: duplicating rows catches about 6 times as many near-miss answers as the reward's current row deletion at no higher false-reject rate; most of that is the DISTINCT mutation (271 of the 432), which is also the largest class here, so the overall figure leans on it. Boundary mistakes (`>` vs `>=`) are caught by neither edit (3 to 5%): they need a row at the boundary value, which only the test suite's generated databases have. Deletion and duplication catch different things (JOIN to LEFT JOIN against DISTINCT), so using both raises recall to 40% but doubles false rejects to 10%. The row-deleted copies in the GRPO reward were therefore a weaker guard than a duplicate-row copy would have been. Limits: mutations are mine, single edits, one benchmark; truth is the test suite; the duplicate copy drops constraints.

## Stronger-reward GRPO stage (2026-12-06), protocol written before the run
- Question: the reward only counts an answer as correct if it also matches on two row-deleted copies. A duplicate-row copy catches about 6 times more near-misses (table above). Does training the GRPO stage with that stronger reward change the model, on the same sampled answers?
- Step A (CPU, `sqlrl/fuzz_audit.py --edits duplicate`, new flag, default unchanged): rescore the same 4,000 groups x 8 sampled answers (`grpo/r1_out/groups.jsonl`) with the deleted copies plus a duplicate copy. Report how many answers the old reward paid 1.0 that the new one does not, and how many groups change.
- Gate: if fewer than 1% of the answers the old reward paid 1.0 lose it, the two rewards are nearly the same training signal and the run is not worth its cost; report that and stop. Otherwise step B.
- Step B (Modal, one H100, about 6 USD est.): the same config as `grpo_qwen3_4b_sql.yaml` (SFT-v1 merged, LoRA, seed 42, same data order) on the rescored groups, checkpoint 640 as in the original; merge. Only the rewards differ. Compare with the shipped GRPO round-1 model at the same step (Spider dev 0.740): Spider dev 3 seeds strict, the official test-suite scorer on the saved replies (the independent measure), fresh items, and the share of correct answers that are lucky on the duplicate copy. Paired bootstrap over questions. Decision rule: the new reward counts as better only if the test-suite score gain has an interval above zero; otherwise it is reported as no detectable effect. The submitted model is not changed either way; this is a side experiment, kept in scratch folders and not pushed to the Hub.
- Limits: one seed, one run; GRPO round-1 only (no rejection-sampling SFT or blend after it); the sampled answers come from the SFT model, so the new reward cannot show an effect on answers it never saw.
- Step A result (`fuzz_audit.py --edits duplicate`, 4,000 groups x 8 = 32,000 sampled answers): 24,618 answers match gold on the real database. The old reward (two row-deleted copies) held back 545 of them as lucky (2.2%) and paid 24,073 full credit. With the duplicate copy added, 1,626 are lucky (6.6% of correct), so 1,081 more answers lose full credit: 4.5% of what the old reward paid (gate: 1%, passed); 627 of 4,000 groups hold at least one lucky answer (old: 243). Some of the 1,081 are surely equivalent answers rejected by mistake (the duplicate copy rejected 4.4% of equivalent mutants in the table above); the share cannot be told here because no test-suite databases exist for Spider train. Rescored groups: `data/sqlrl/grpo/r1_out/groups_dupfuzzed.jsonl`. Gate passed, so step B goes ahead.
- Step B started 2026-12-06: `modal run --detach competition/modal_train_sft.py --method grpo/offline --config grpo_qwen3_4b_sql_dupreward.yaml` (config identical to grpo_qwen3_4b_sql.yaml except the groups file `data/grpo/r1_dupfuzzed/groups.jsonl` on the Volume, output folder `checkpoints/grpo-r1-dup` and `save_total_limit: 40`; same prompts and completions, 418 of 4,000 groups have different rewards; full 941-step schedule, checkpoint 640 is the one to use; Modal cap raised to 7,200 s, about 98 min expected, about 6.5 USD). Next: merge checkpoint 640, then `modal run competition/modal_eval.py --model /mnt/halo/models/sft-v1-merged --label grpo_r1dup --lora /mnt/halo/checkpoints/grpo-r1-dup/checkpoint-640 --lora-rank 32 --save-replies`, test-suite scorer on the replies, paired comparison with grpo_r1. Also: the edit-copy code moved into `sqlrl/fuzz.py`; the edit-type table was rerun through it and its overall table is identical.
- Step B result (2026-12-06). The run trained 994 steps, not 941: with the stronger reward fewer groups are all-equal and dropped, so the schedule is longer (97 min; learning-rate schedule position at step 640 is therefore not identical, so checkpoint 680, the same share of the schedule, is also reported). Models: SFT-v1 merged + adapter, served by vLLM as before. Baseline is the shipped round-1 model at step 640 (`rep_b_spider_dev.json`, replies saved).
  - Spider dev strict, 3 seeds: shipped 0.740 (0.746/0.743/0.730); stronger reward at 640 0.733 (0.743/0.743/0.712); at 680 0.733 (0.737/0.738/0.725). Paired bootstrap, 640 minus shipped: -0.7 [-1.9, +0.5] (680: the same).
  - Official test-suite scorer, 3 seeds: shipped 0.710 (0.711/0.714/0.706); 640 0.717 (0.716/0.729/0.706); 680 0.718 (0.717/0.727/0.711). The scorer gives per-seed means only, so no paired interval; the seed spread (up to 2 points) is larger than the +0.7 difference.
  - Fresh items: shipped 0.990; 640 0.982; 680 0.995 (200 items, one point is 0.5).
  - Lucky share of correct answers (`sqlrl/lucky_share.py`, 3 seeds, 2,883 answers): fail the duplicate-row copy: shipped 114 of 2,133 (5.3%), 640 78 of 2,112 (3.7%), 680 82 of 2,114 (3.9%); fail a row-deleted copy: 1.4%, 1.8%, 1.8%.
- Reading: by the rule fixed before the run (test-suite gain with an interval above zero) the stronger reward shows no detectable accuracy effect: strict accuracy is 0.7 lower and the test-suite score 0.7 higher, both inside the seed spread. What did change is the thing the reward targets: the model gives about a third fewer correct-looking answers that fail on duplicated rows (5.3% to 3.7%; the 3 seeds share questions, so the interval is wider than the counts suggest). One run, one seed, GRPO round 1 only: this says the stronger reward moves the lucky share and not accuracy at this scale, not that it never would. The submitted model is unchanged and nothing was pushed to the Hub.

## Cross-model comparison (2026-12-06), protocol written before the run
- Question: where does the submitted model sit among other open models of its size class on our own benchmark, and how far are specialist and larger models?
- Models (Hub IDs, all ungated, all evaluated as released, one merged checkpoint each): Qwen3-1.7B, Qwen3-4B-Instruct-2507, Qwen3-8B, Qwen2.5-Coder-3B-Instruct, Qwen2.5-Coder-7B-Instruct, Phi-4-mini-instruct, SmolLM3-3B, seeklhy/OmniSQL-7B, Snowflake/Arctic-Text2SQL-R1-7B, AlioLeuchtmann/flash-sqlite (2B, a BIRD model trained with column descriptions and chain of thought; run with our prompt, so a handicap for it). Ours: Qwen3-4B base and the submitted blend, from the runs already logged (same vLLM image and flags). Nebius references, as served, Spider dev one seed: Qwen/Qwen3.8-27B, openai/gpt-oss-120b, deepseek-ai/DeepSeek-V4.1-Flash-1017.
- Conditions, the same for everyone: our prompt (`sqlrl/prompts.py`, schema and question, no hint, no column descriptions), thinking off (`enable_thinking: false`; models that ignore the flag run as they are), temperature 0.6, 1,024 max tokens, seeds 0 1 2, vLLM 0.32.0 image on one H100, `--max-model-len 8192`. Sets: Spider dev (961), fresh items (200), BIRD dev no hint (1,531). Metrics: strict accuracy (our grader), the official test-suite scorer on Spider dev replies, average tokens, parameters. Paired bootstrap against the submitted model on Spider dev and BIRD.
- Native-prompt rows: OmniSQL and Arctic were trained on their own prompt formats; a second run with each model's published prompt is added after the first results, as a separate row and labelled, not substituted.
- Read-out rule: report every model, wins and losses. A model that cannot produce a SQL block in our format scores low; I report its no-SQL count so a format limit is not read as a skill limit. Where a published number exists for the same model and set under a different protocol, it is quoted next to ours and not mixed in.
- Cost: about 10 USD Modal (est., 2 jobs per model) and about 2 USD Nebius.
- Result (2026-12-06; per-model values in competition/results/cross_model_comparison.json, spec in cross_model_spec.json, table made by `sqlrl/compare_models.py`; 3 seeds, our prompt and grader, thinking off, 1,024 tokens, Nebius references seed 0 with 4,096 tokens as served; test-suite = official scorer on the same replies, per-seed means, no intervals). Spider dev strict / test-suite / fresh / BIRD no hint / average Spider tokens; paired differences against ours in points, 95% bootstrap over questions:
  - Ours (Qwen3-4B tuned, blend, 4.0B): 0.747 / 0.715 / 0.988 / 0.233 / 41 tokens.
  - Arctic-Text2SQL-R1-7B: 0.760 (+1.3 [-0.9, +3.5]) / 0.762 / 0.995 / 0.326 (BIRD +9.4 [+7.6, +11.1]) / 420 tokens.
  - Qwen2.5-Coder-7B-Instruct: 0.740 (-0.7 [-2.8, +1.4]) / 0.726 / 0.970 / 0.296 (+6.3 [+4.5, +8.1]) / 33 tokens.
  - OmniSQL-7B: 0.732 (-1.5 [-3.7, +0.7]) / 0.700 / 0.972 / 0.285 (+5.2 [+3.6, +6.9]) / 415 tokens.
  - Qwen3-4B-Instruct-2507: 0.708 (-4.0 [-6.4, -1.5]) / 0.675 / 0.997 / 0.254 (+2.1 [+0.5, +3.8]) / 38 tokens.
  - flash-sqlite 2B, our prompt: 0.702 (-4.5 [-6.7, -2.3]) / 0.694 / 0.965 / 0.245 (+1.2 [-0.5, +3.0]) / 423 tokens (700 on BIRD).
  - Qwen3-8B 0.643 (-10.4) / 0.627 / 0.955 / 0.220 (-1.3, interval includes zero); Qwen2.5-Coder-3B 0.643 (-10.4) / 0.624 / 0.940 / 0.218; Qwen3-4B base 0.651 (-9.6) / 0.615 / 0.938 / 0.192 (-4.1); Qwen3-1.7B 0.539 / 0.514 / 0.900 / 0.137; Phi-4-mini 0.498 / 0.484 / 0.917 / 0.133; SmolLM3-3B 0.506 / 0.484 / 0.765 / 0.110.
  - Nebius, seed 0, Spider dev only: DeepSeek-V4.1-Flash 0.749 (+0.2 [-2.5, +2.8]) / 0.697 / 225 tokens; Qwen3.8-27B 0.745 (-0.2 [-2.8, +2.2]) / 0.707 / 590 tokens; gpt-oss-120b 0.699 (-4.8 [-7.6, -2.0]) / 0.638 / 156 tokens.
- Reading: on Spider dev, the submitted 4B model beats every general model in its class by 4 to 21 points and every model of 8B or less that is not a SQL specialist, and it is not separated from the 7B models (Coder-7B, OmniSQL, Arctic) or from the 27B and Flash teachers (all intervals include zero). It is clearly behind Arctic-R1-7B on the official test-suite scorer (0.715 vs 0.762) and Coder-7B (0.726), and behind four models on BIRD no hint: Arctic +9.4, Coder-7B +6.3, OmniSQL +5.2, Qwen3-4B-Instruct-2507 +2.1. It answers in 41 tokens where Arctic, OmniSQL and flash-sqlite use 415 to 700. Cautions: our strict grader and the Spider style we trained on favour the tuned model (the strict grader was 3 to 4 points more favourable than the test-suite scorer in earlier checks), so the test-suite column is the fairer one; Spider dev is the benchmark we trained for, BIRD is not; Nebius references used a different max-token limit and one seed; flash-sqlite and the specialists ran with our prompt, not their own. Native-prompt reruns were not done: no model failed to produce SQL (no-SQL replies 0, except Qwen3.8-27B 28 of 961 and DeepSeek 3 on Nebius), so a prompt-format handicap looks small, but it is not tested.
- Costs: 20 Modal jobs (10 models x Spider+fresh and BIRD), about 10 USD (est.); three Nebius runs about 3 USD (est. from token counts, not read from the dashboard).

## Stronger base experiment: Qwen3-4B-Instruct-2507 (2026-12-06), protocol written before the run
- Why: untuned Qwen3-4B-Instruct-2507 beats our submitted model on BIRD no hint by 2.1 points [+0.5, +3.8] (0.254 vs 0.233) and is 4.0 points behind on Spider dev (0.708 vs 0.747). Question: does the same recipe on that base give a better model?
- Step 1 (gate), SFT only: `competition/configs/sft_qwen3_4b_instruct2507_sql.yaml` = the sft-v1 config (same 13,434 rows, LoRA r 32, seed 42, 2 epochs) on Qwen/Qwen3-4B-Instruct-2507. The tokenizer's own template is used (no thinking block, the same template vLLM applies at eval; Halo's `qwen3-instruct.jinja` drops the system message, so it was not used). Evaluate the adapter as before (`modal_eval.py --model Qwen/Qwen3-4B-Instruct-2507 --lora ...`): Spider dev and fresh, 3 seeds, test-suite scorer on the replies; BIRD no hint for it and for SFT-v1 (SFT-v1 BIRD was not run before). Compare with SFT-v1 (Spider dev 0.687, fresh 0.933) by paired bootstrap.
- Gate, fixed now: go on to the full chain (offline GRPO, rejection-sampling SFT, blend) only if SFT-Instruct-2507 beats SFT-v1 on BIRD no hint with a paired 95% interval above zero and is not more than 1.0 point below SFT-v1 on Spider dev. Otherwise stop and report.
- If the gate passes (step 2): rerun the chain on the new base with its own SFT model as the starting point. The offline GRPO groups and rejection-sampling rows were sampled from the old model, so they are off-policy for the new base (state this; resampling costs about 2 USD more and is not done unless the result looks promising). Compare the final with the submitted blend on Spider dev, test-suite, fresh, BIRD and the general check, with paired intervals. The submitted model is changed only if the user decides so after seeing the whole table.
- Cost: step 1 about 3 USD Modal (est.: SFT 15 min, two evals); step 2 about 10 USD more.
- Step 1 result (SFT on Qwen3-4B-Instruct-2507, checkpoint 198 of 198, 15 min; same data, config and seed as sft-v1; evaluated as the adapter on the untuned model, 3 seeds): Spider dev 0.729 (untuned 0.709, SFT-v1 0.687); official test-suite 0.725 (3 seeds 0.720/0.727/0.727; SFT-v1's was 0.677, our submitted blend's 0.715); fresh 0.923 (untuned 0.997, SFT-v1 0.933); BIRD no hint 0.224 (untuned 0.254, SFT-v1 0.187; the untuned Instruct-2507 beats this adapter, so SFT costs BIRD accuracy on both bases: Qwen3-4B 0.193 to 0.187 here, Instruct-2507 0.254 to 0.224). Paired bootstrap: BIRD vs SFT-v1 +3.7 [+2.4, +5.1]; Spider dev vs SFT-v1 +4.2 [+2.3, +6.1]; Spider dev vs the submitted blend -1.8 [-3.7, +0.1]; BIRD vs untuned -2.9 [-4.7, -1.2]. SFT-v1 on BIRD (new run, same protocol): base 0.193, SFT 0.187.
- Gate: passed (BIRD interval above zero, Spider dev higher than SFT-v1). SFT alone on the new base is already level with the final submitted model on the test-suite scorer, before any GRPO. Step 2 (the full chain on this base) goes ahead.
- Step 2a (offline GRPO on the new base, 2026-12-06): SFT-Inst2507 checkpoint 198 merged to /mnt/halo/models/sft-inst-merged; `grpo_qwen3_4b_instruct2507_sql.yaml` = the submitted GRPO config (same r1_fuzzed groups, same hyperparameters, seed 42, KL to the new SFT model) with the base path and output folder changed and no pinned template. Off-policy twice over: the answers were sampled from the old SFT model, and the prompt now renders with Instruct-2507's template (no empty think block). Checkpoints every 40 steps kept; evaluate the last one and step 640 (the submitted model's step) on Spider dev, test-suite, fresh and BIRD, paired against the submitted blend.
- Step 2a result (GRPO on Instruct-2507 base, 941 steps, 83 min; adapter evaluated over sft-inst-merged, 3 seeds): checkpoint 640: Spider dev 0.759, fresh 0.922, BIRD 0.237 (avg 153 tokens, 13 no-SQL replies); checkpoint 941: 0.755 / 0.948 / 0.238 (161 tokens, 26 no-SQL). The rambling the first GRPO round also shows is back, so the rejection-sampling round follows. Step 2b: the same rft rows as the submitted model (not resampled; the answers come from the old model), `sft_qwen3_4b_instruct2507_sql_rft.yaml` on grpo-inst-merged (checkpoint 640 chosen before seeing the final results, as the submitted model's step), then merge and the 0.8 blend with Qwen3-4B-Instruct-2507 as the base.
- Step 2b result (2026-12-06; full chain on Qwen3-4B-Instruct-2507: SFT ckpt 198, GRPO ckpt 640, RFT ckpt 54, 0.8 blend with the untuned Instruct-2507; `modal_blend.py` got a `--base` argument; 3 seeds, same eval setup; paired bootstrap against the submitted blend, new minus submitted, 95% interval):
  - Blend (a=0.8): Spider dev 0.768 (+2.0 [+0.3, +3.7]), test-suite 0.730 (3 seeds 0.729/0.733/0.727; submitted 0.715), BIRD no hint 0.261 (+2.9 [+1.5, +4.3]; untuned Instruct-2507 0.254, +0.8 [-0.9, +2.4]), fresh 0.945 (-4.3 [-7.2, -1.8]; submitted 0.988, untuned Instruct-2507 0.997), 30 tokens per Spider answer.
  - Unblended RFT model: Spider dev 0.783 (+3.6 [+1.9, +5.3]), test-suite 0.749, BIRD 0.253 (+2.0 [+0.6, +3.5]), fresh 0.947.
  - General check (untuned Instruct-2507 vs the new blend; IFEval 541, MMLU 1,500, GSM8K 1,000, BFCL 100; paired, 95%): IFEval 0.832 vs 0.815 (-1.7 [-4.3, +0.7]), MMLU 0.691 vs 0.699 (+0.8 [-0.4, +2.1]), GSM8K 0.927 vs 0.938 (+1.1 [-0.1, +2.3]), BFCL 0.900 vs 0.900. No regression found. (GSM8K thinking on is 0 for both: Instruct-2507 has no thinking mode.)
  - Caveats: GRPO groups and RFT rows were sampled from the old model (off-policy, no resampling); one run of each stage, one seed; checkpoint 640 was fixed before the results; the blend weight 0.8 was not tuned for this base; the fresh-items drop (0.945 vs 0.988) is a real loss on that set; Spider dev and the test-suite scorer stay in the benchmark we trained for.
  - Status: the submitted model is unchanged. Switching would mean re-running reproduce.sh, re-uploading the model, and rewriting the manifest, model card and writeup numbers (no change made).
- Costs: SFT 15 min, GRPO 83 min, RFT 5 min, merges, blend, 6 evals and the general checks: about 12 USD Modal (est.).

## Cause checks, CPU only (2026-12-06), from saved data
- Was the GRPO rambling rewarded or already present in its training data? The 32,000 round-1 samples (drawn from the SFT model) hold 5 rambling answers (over 600 characters or 4+ backticks), mean reward 0.26; the other 31,995 have mean 0.77. So the rambling was not paid and was not in the data: it appeared during training. The earlier guess (answers cut at 512 tokens were scored bad) is not supported either, since the data holds almost no long answers. Remaining candidate, not tested: the loss pushes down the wrong answers (mean negative-sample KL 0.6 to 1.4) and the freed probability goes to continuations the data never showed ("Wait, ...").
- Why does the Instruct-2507 chain score 0.945 on fresh items against 0.988 (submitted) and 0.997 (untuned Instruct)? By question kind (3 seeds): `group_having_sum` (11 of 200 items) 0.18 for the new blend, 1.00 untuned Instruct, 0.88 submitted; the other 21 kinds are 0.90 to 1.00 for the new blend. 11 items x 0.82 lost / 200 = 4.5 points, the whole gap. This is the kind whose wording we changed on Dec 4 because the base model added the total column next to the grouped value; strict column matching marks that wrong. So the fresh drop is one question kind and the extra-column habit, not a general loss. Also, after SFT alone Instruct-2507 had weak kinds `max_per_group` 0.47 and `avg_per_group` 0.33 that later stages repaired.
- MMLU drop, cause check (2026-12-06; rerun of the same 1,500 questions for base and the submitted blend with replies saved, `general_check.py` now keeps MMLU replies and gold; scores 0.647 vs 0.628 as before): replies with no A-D letter inside the 32-token cap: base 57, blend 95. On the 1,404 questions where both gave a letter, accuracy is 0.675 (base) vs 0.671 (blend). So the 1.9-point drop is the blend starting an explanation and being cut off before it names the letter (39 questions where only the blend has no letter), not a loss of knowledge. It is still a small instruction-following change (the prompt says "letter only"); the blend answers with a bare letter 708 times, the base 18.
- BIRD failure diagnosis (2026-12-06; `sqlrl/bird_diagnose.py`, saved no-hint replies, seed 0, 1,531 questions, each reply and its gold query re-run on the real database). Submitted blend: correct 23.3%; errors 18.6% (no such column 13.3%, syntax 3.3%, other 2.0%); wrong but runs 58.1%, of which same tables and same columns and same width and row count (so differs in values, casts, ordering or rounding) 6.3%, same tables but other columns 20.2%, other tables 17.8%. Only 87 of 1,531 gold queries touch a column whose name is not a plain word, and the model scores 0.069 on those against 0.243 on the rest. Of the 203 no-such-column errors, 174 (86%) are on questions whose gold uses plain names, so the earlier "mangled names" account fits only 29 (14%) of them. A sample of 12 of the 174 (read by the assistant): the model assigns a real column to the wrong table or alias (`T2.molecule_id`, `weight` taken from the wrong table, `sets.uuid`, `T1.year`, guessed join keys), in Spider's T1/T2 alias style, on schemas with many tables. The Instruct-2507 final blend has 104 no-such-column errors (6.8%) against 203, 27 syntax errors against 51, accuracy 26.5% (seed 0); that halving is where its BIRD gain comes from. Not tested: whether training on larger multi-table schemas with execution reward would fix it.
- CORRECTION (2026-12-06): the account above of the Instruct-2507 fresh-items drop ("the extra-column habit") is wrong. The failing `group_having_sum` replies of the new blend (read: 3 of 6 seed-0 failures) do not add a column: they skip the join and aggregate on the wrong table (`SELECT branch FROM members WHERE id IN (...) GROUP BY branch HAVING SUM(fee) > 1500`, with `fee` in `loans`) or are malformed (`HAVING SUM(e.credits) > 500 FROM enrollments e`). It is the same fault as the BIRD errors: a column given to the wrong table when the question needs a join. The drop is still one question kind (11 of 200 items), but the cause is join and column-table attribution, not output columns. The training set has 143 HAVING SUM rows, 97 of which also select the sum, so an extra-column habit was possible but is not what failed here.

## GRPO rambling at the source (2026-12-06), protocol written before the run
- Question: the round-1 GRPO model rambles in 12% of answers; the data had almost none (5 of 32,000), so it arose during training. Is it a step-size or distance-from-reference effect that a smaller learning rate or a larger KL weight prevents, so that the rejection-sampling stage is not needed?
- Runs (Modal, one H100 each, in parallel, about 6.5 USD each, 941-step schedule, checkpoints every 40): the shipped GRPO config unchanged except (L) `learning_rate: 1e-5` (shipped 2e-5), or (K) `kl_beta: 0.2` (shipped 0.05). Same SFT-v1 merged model, same groups (`r1_fuzzed`), seed 42. Only one change per run.
- Evaluate checkpoint 640 and the last checkpoint of each as adapter on the merged SFT model, Spider dev and fresh, 3 seeds, replies saved, test-suite scorer on the replies. Baseline: shipped round-1 at step 640 (`rep_b_spider_dev.json`: Spider dev 0.740, 12.1% of answers over 150 tokens, test-suite 0.710).
- Bar, fixed now: a variant counts as preventing the rambling if, at step 640, at most 4% of its Spider dev answers exceed 150 tokens and Spider dev is at least 0.730. A variant that rambles less but scores under 0.730 is reported as a trade-off. If neither meets the bar, the "drift from a large step" account is not supported and the rejection-sampling stage stays the fix.
- Limits: one seed per variant; the same-length comparisons are at the same step, not the same position in the schedule when lengths differ (the schedule length is set by the data, so it is the same here).

## Join and column-attribution data test (2026-12-06), protocol written before the run
- Question: the main fault left on BIRD and on the fresh `group_having_sum` kind is a column given to the wrong table in a query that needs a join. Do extra training rows that all need such joins reduce it?
- Data: `gen_synthetic.py --focus join` (new flag, default unchanged; prompt asks for questions where the filtered or aggregated column lives in another table than the returned or grouped one; wording generic, not the fresh generator's templates). Generators DeepSeek-V4.1-Flash and gpt-oss-120b, verifiers MiniMax-M3 plus the other two, at least 2 other models must agree, new Spider-train databases sample (seed 11), Nebius budget cap 3.5 USD. Smoke test: 14 of 27 candidates kept. Rows go through the same dev/fresh near-duplicate filter as before (`build_sft_data.py`) before training.
- Run: the SFT-v1 recipe unchanged (same config, seed 42, LoRA r32, 2 epochs) on the old 13,434 rows plus the new rows. Compare with SFT-v1 (Spider dev 0.687, fresh 0.933, BIRD no hint 0.187, last-seed no-such-column errors 382 of 1,531) on one server: Spider dev and fresh 3 seeds, BIRD no hint 3 seeds, paired bootstrap, `bird_diagnose.py` for the error split.
- Bar, fixed now: it helps if BIRD no hint rises by at least 1.5 points with a paired interval above zero, or no-such-column errors fall by at least 20% with accuracy not lower; and Spider dev is not more than 1.0 point below SFT-v1. If it passes, the extra rows go into a full chain run (later decision); if not, the attribution fault needs another remedy (execution-feedback training, a larger base) and I report that.
- Limits: more rows also means more steps (no matched-size control with ordinary rows; this is stated, and the targeted measure is the error split, not accuracy alone); one seed; SFT stage only.
- Join data built (2026-12-06): `gen_synthetic.py --focus join --dbs 100 --per-db 10 --repeat 2 --seed 11 --budget 3.5`: 2,788 candidates, 1,116 kept (DeepSeek-V4.1-Flash 767 of 936 valid, gpt-oss-120b 349 of 1,852), 3.51 USD spent, the cap was reached (about 1,300 verifier calls refused), so some candidates were never verified. Merged with the old synthetic rows and run through `build_sft_data.py` (the old inputs rebuild exactly 13,434 rows; with the new rows 14,509: synthetic 7,933 vs 6,858, 800 repeats removed instead of 759, the same 6 exact and 80 near eval matches). Row order differs from the old file. Config `sft_qwen3_4b_sql_join.yaml` differs only in dataset path and output folder. Nebius spend now about 16.5 of 25 USD by estimate.
- Join data test RESULT (2026-12-06; SFT-v1 recipe plus 1,075 join rows, 212 steps, 16 min; checkpoint 212 evaluated as adapter on Qwen3-4B, 3 seeds, same server settings; SFT-v1 BIRD from the 2026-12-06 rerun `sftv1b`): Spider dev 0.691 vs 0.687 (+0.4 [-0.5, +1.4]); fresh 0.958 vs 0.933 (seed spread 0.031, no per-item file for SFT-v1, so no paired interval); BIRD no hint 0.184 vs 0.187 (-0.3 [-1.0, +0.3]); seed-0 no-such-column errors 319 vs 317 (20.8% vs 20.7%), syntax 34 vs 39. The bar (BIRD +1.5 with interval above zero, or no-such-column errors down 20%) is NOT met. Reading: 1,075 SFT rows aimed at joins (7% more data) do not change the column-attribution fault, in this form and at this size. Limits: the rows are synthetic, written by models that themselves score 0.75-0.8 on this task; one seed; SFT stage only; the generation budget cap left some candidates unverified.
- Where the column errors do fall (same diagnostic, seed 0, no-such-column share of 1,531 BIRD questions): SFT-v1 20.7%, submitted blend (SFT + GRPO + RFT + blend) 13.3%, Instruct-2507 full chain 6.8%. So the reward-trained stages reduce them (the reward gives an error 0 and a wrong answer 0.1) and SFT rows do not. The remedy this points to is execution-reward training on larger multi-table schemas, not more SFT rows. Not tested.
- GRPO rambling test RESULT (2026-12-06/07; adapters over the merged SFT-v1 model, Spider dev 3 seeds, share of answers over 150 tokens; shipped round-1 at step 640: 0.740, 10.4%, 108 tokens, fresh 0.990):
  - Learning rate 1e-5, step 640: 0.730 (-1.0 [-2.0, +0.1]), 13.6%, 133 tokens, fresh 0.987. Step 941: not evaluated, the run has no checkpoint 941 (it stopped before the end of its schedule at about step 860; cause not looked into).
  - KL weight 0.2, step 640: 0.731 (-0.9 [-2.1, +0.3]), 6.8%, 85 tokens, fresh 0.977. Step 941: 0.724, 6.3%, 79 tokens, fresh 0.975.
  - Bar (at most 4% over 150 tokens and Spider dev at least 0.730 at step 640): neither variant meets it. A lower learning rate does not reduce the rambling (it is slightly higher), so a large-step account is not supported. A larger KL weight cuts it by about a third (10.4% to 6.8%) at a cost of about a point, and does not remove it, so the rejection-sampling stage stays the fix. Limits: one seed each; the lr run is incomplete; the cause of the rambling is still not identified.

## Alias habit and BIRD column errors (2026-12-07), cause check on saved replies, then a protocol written before the run
- Check (`sqlrl/alias_check.py`, saved BIRD no-hint replies, seed 0, 1,531 questions; T-alias = a `T1`/`T2`-style alias in the reply; "with"/"without" = no-such-column rate among replies that use or do not use one):
  | model | correct | no-such-column | T-alias use | no-col rate with alias / without |
  | Qwen3-4B base | 0.192 | 9.7% | 0.0% | - / 9.7% |
  | SFT-v1 | 0.189 | 20.7% | 58.8% | 27.1% / 11.6% |
  | submitted blend | 0.233 | 13.3% | 33.2% | 18.7% / 10.6% |
  | Instruct-2507 untuned | 0.253 | 4.2% | 0.1% | - / 4.2% |
  | Instruct-2507 final blend | 0.265 | 6.8% | 19.8% | 8.9% / 6.3% |
  Training rows: Spider rows use T-aliases in 38% of rows (6,576 rows), synthetic rows in 0% (6,858), so 19% of all rows; the SFT model uses them in 59% of BIRD answers.
- Reading: SFT on Spider style introduces the T1/T2 habit (0% to 59%) and doubles the column errors (9.7% to 20.7%); replies with an alias fail at about twice the rate of those without (27% vs 12%), and the no-alias rate is near the base model's. Later stages lower alias use (59% to 33%) and the error share with it. This corrects the earlier line that the reward-trained stages cut the errors: the data says the errors follow alias use, and it was not checked which stage removed the alias use (no BIRD run of the GRPO-only or pre-blend models). Caveat: observational. Aliases appear on join queries, which are harder anyway, so "with alias" mixes in difficulty; only a controlled run separates the two. The untuned Instruct-2507 model, which writes no aliases, also has the lowest error share, which fits the same account.
- Protocol (before any run): test whether the alias habit causes the errors. Rewrite the Spider training SQL without T-aliases (replace `T1.col` by `table.col` and drop `AS T1` when each table in the query appears once; self-joins keep their aliases), keep a rewritten row only if it returns the same result as the original on its real database, leave every other row as it is. Then the SFT-v1 recipe unchanged (13,434 rows, same seed and config) on the rewritten file. Compare with SFT-v1 on one server: BIRD no hint 3 seeds (main measure: share of no-such-column errors and of T-alias use; guard: BIRD accuracy), Spider dev strict and the official test-suite scorer (guard: test-suite not more than 1.0 point below SFT-v1's 0.677), fresh items. Pass: no-such-column share down by at least 4 points (20.7% to 16.7% or lower) with BIRD accuracy not lower and the test-suite guard met. If aliases fall but errors do not, the alias habit is a marker and not the cause.
- Limits: one seed; SFT stage only; a rewrite changes the style of 38% of Spider rows, so a Spider-dev change is expected and is reported, not judged.
- Alias-free data built (2026-12-07, CPU): `sqlrl/dealias_sql.py` (tests in `sqlrl/test_dealias.py`, 4 pass) rewrote 2,355 of the 2,527 Spider rows that use T-aliases; none was rejected by the same-result check on the real database; 172 rows with a self-join or a reused alias keep their aliases. Rows with a T-alias: 2,527 to 172 of 13,434. Synthetic rows untouched. Config `sft_qwen3_4b_sql_dealias.yaml` (dataset path and output folder only), data on the Volume at /mnt/halo/data/sft_dealias. Not yet run.
- Freeze date (user, 2026-12-07): end of Dec 12. After it only `reproduce.sh`, manifest and model-card fixes, and cost totals; any experiment that wins stays a side result unless the user decides to switch before then.
- Alias test RESULT (2026-12-07; SFT-v1 recipe on the alias-free rows, 198 steps, 15 min; checkpoint 198 as adapter over Qwen3-4B, 3 seeds, same server settings as SFT-v1): 
  - BIRD no hint: accuracy 0.198 vs SFT-v1 0.187, +1.1 [+0.0, +2.1]; seed-0 no-such-column errors 13.2% vs 20.7%; T-alias use 0.3% vs 58.8%; no-such-column rate among replies without an alias 13.1% (SFT-v1: 11.6%).
  - Spider dev strict 0.687 vs 0.687 (+0.0 [-1.5, +1.4]); official test-suite 0.685 (0.689/0.684/0.683) vs 0.677; Spider dev execution errors 52 vs 83 (last seed); fresh 0.948 vs 0.933 (no paired interval).
  - Bar (no-such-column share down by 4 points or more, BIRD accuracy not lower, test-suite not more than 1.0 below 0.677): met on all three.
  - Reading: removing the alias habit from the training SQL cuts the BIRD column errors by 7.5 points and halves the alias-free failure gap, without costing Spider accuracy; the alias habit is a cause, not only a marker. It does not reach the base model's 9.7%, so some of the excess comes from elsewhere. BIRD accuracy rises only 1.1 points (interval touches zero): fewer errors became wrong answers as often as right ones. Limits: one seed, SFT stage only; the full chain (GRPO groups and rejection-sampling rows hold alias-style answers sampled from the old model) has not been run on the alias-free data.

## Alias-free full chain (2026-12-07), protocol written before the run
- Question: does the alias-free SFT model (BIRD column errors 20.7% to 13.2% at the SFT stage) keep that advantage through GRPO, rejection-sampling SFT and the 0.8 blend?
- Chain, every setting as in the submitted model (`reproduce.sh`), changed only where the data came from the old model: (1) merge sft-dealias checkpoint 198; (2) sample 4,000 GRPO prompts (the same prompts as round 1) x 8 answers from that merged model at T 1.0, rescore with the two row-deleted copies (`fuzz_audit.py`), offline GRPO with the shipped config (941 steps or the schedule the new data gives, checkpoint 640 chosen now and checkpoint last also evaluated); (3) merge; sample 3,000 prompts (the round-2 prompts) x 8 from the GRPO model, rescore, `build_rft_data.py` as before, rejection-sampling SFT with the shipped config; (4) merge, 0.8 blend with Qwen3-4B. Nothing is reused from the old model's samples.
- Compare the alias-free final blend with the submitted blend on: BIRD no hint accuracy and the no-such-column and alias shares (`alias_check.py`), the official test-suite score on Spider dev, fresh items, and the paired Spider dev strict difference; plus the general check (IFEval, MMLU, GSM8K, BFCL) against base. Decisions are not made on Spider dev strict alone.
- Reading rule: better = BIRD no hint up by at least 1.5 points with a paired interval above zero and test-suite not more than 1.0 below the submitted 0.715. Anything else is reported as it is. The submitted model is not changed by this run; switching is the user's decision, before the Dec 12 freeze.
- Cost estimate: about 12 to 15 USD Modal, about 3 hours.
- Alias-free chain, steps 1-2 (2026-12-07): merged sft-dealias checkpoint 198; sampled the 4,000 round-1 prompts x 8 from it (T 1.0; the sampling job now sets `SQLRL_SQL_TIMEOUT=30` because a gold query on a large table timed out at 5 s under load and stopped the first try): correct 25,063 / wrong 5,309 / error 1,628 (old model: 24,618 / 5,045 / 2,337), mean reward 0.800 (old 0.785), 1,705 mixed groups (old 1,868). Rescored with the two row-deleted copies: 24,486 robust, 576 lucky (2.3%; old 2.2%). Offline GRPO started with `grpo_qwen3_4b_sql_dealias.yaml` (shipped config, new model path, groups `r1d_fuzzed`, output `grpo-dealias`, checkpoints every 40 kept).
- Alias-free chain, step 3 (2026-12-07): GRPO ran its schedule of 857 steps (about 72 min). Checkpoint 640 merged to grpo-dealias-merged. Sampled the 3,000 round-2 prompts x 8 from it: correct 17,557 / wrong 2,090 / error 4,218 / no_sql 135 (the old round-1 model on the same prompts: 18,818 / 2,174 / 2,921 / 87), mean reward 0.716 (old 0.762), 1,651 mixed groups. Rescored with the row-deleted copies: 17,330 robust, 227 lucky. `build_rft_data.py` gave 3,663 rows (old 3,441), 2,217 from prompts where the model rambled at least once. Rejection-sampling SFT config `sft_qwen3_4b_sql_rft_dealias.yaml` (shipped config, new model and data paths).
