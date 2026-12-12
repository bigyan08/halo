# Costs

Modal credits: $230 (redeemed Dec 4). Modal H100: about $3.95/hour. Ask before any run that may cost real money.

| Date | What | GPU-hours | Cost (USD) |
|---|---|---|---|
| 2026-12-04 | modal_check.py (nvidia-smi, halo --help), timeout 600 s | <= 0.17 | <= 0.66 (actual not read yet) |
| 2026-12-04 | modal_smoke_sft.py, failed try (docker not found) | ~0 | ~0 |
| 2026-12-04 | modal_smoke_sft.py, 10 SFT steps, about 3 min job | ~0.05 | ~0.2 (estimate; dashboard shows the real figure) |

Dashboard after modal_check: $0.01 used of $230.
| 2026-12-04 | modal_eval.py base, first try (failed at startup) | ~0 | ~0 |
| 2026-12-04 | modal_eval.py base Qwen3-4B, vLLM, 3483 requests | ~0.1 (job length estimated) | ~0.4 (estimate; dashboard has the real figure) |
| 2026-12-04 | modal_eval.py fresh-only re-baseline, two runs (~3 min each) | ~0.1 | ~0.4 (estimate; dashboard has the real figure) |

Nebius Token Factory: $110 credit, cap $25 for data generation (agreed Dec 4).

| Date | What | Cost (USD) |
|---|---|---|
| 2026-12-04 | 5 test requests | ~0.01 |
| 2026-12-04 | generator pilot, 4 models x 200 rows | 0.50 (sum of per-model spend in the results file) |
| 2026-12-04 | synthetic trial, 2 runs plus 2-database smoke test | ~0.4 (0.18 + 0.18 + 0.04, first run about 0.16) |
| 2026-12-04 | full synthetic generation, 8882 candidates | 8.42 (measured from token counts) |

Nebius total so far: about 9.3 of the 25 cap.
| 2026-12-04 | SFT debug runs (2 x 5 steps), full SFT run (901 s train), paired eval base vs SFT | ~2.0 (estimate; dashboard has the real figure) |
| 2026-12-04 | Modal | Spider-only ablation: train (8.3 min) + paired eval | ~1.5 (est.) |
| 2026-12-04 | Modal | General-capability check, base vs SFT v1 (8.3 min + image build) | ~0.7 (est.) |
| 2026-12-04 | Modal | GRPO debug: merge (CPU), sample 200x8 (H100), 10-step offline GRPO | ~0.7 (est.) |

| 2026-12-04 | Modal | GRPO r1 sampling (4,000 prompts x 8, 3.4 min H100) | ~0.3 (est.) |
| 2026-12-04 | Modal | GRPO r1 training: hit the 3600 s cap at step 666 of 941 (my estimate was ~117 steps, ~$0.8: wrong, see LOG) | ~3.95 (full hour H100; over the ~0.8 approved) |
| 2026-12-05 | Modal | Paired eval of GRPO r1 checkpoint-640 (merged SFT v1 + adapter), Spider dev + fresh_s1000 | ~1.0 (est.) |
| 2026-12-05 | Modal | GRPO r1: per-item eval rerun + general check (two parallel H100 jobs, ~10 min each) | ~1.5 (est.) |
| 2026-12-05 | Modal | GRPO r2: merge (CPU), sampling 3,000x8 (~0.3), training 200 steps (22 min, ~1.5), paired eval (~1.0) | ~2.9 (est.) |
| 2026-12-05 | Modal | Real-application set (20 questions) + thinking-on efficiency pass, two parallel H100 jobs (~15 min each) | ~1.5 (est.) |
| 2026-12-05 | Modal | Clean eval of the merged final checkpoint (grpo-r1-merged), Spider dev + fresh | ~0.4 (est.) |
| 2026-12-05 | Modal | Spider dev rerun with all replies saved: base + SFT v1 (one server) and final merged (second server), 3 seeds, parallel | ~0.8 (est.) |
| 2026-12-05 | Modal | Rejection-sampling SFT round: train 54 steps (254 s) + paired eval Spider dev/fresh, replies saved | ~1.0 (est.) |
| 2026-12-05 | Modal | Final v2: merge (CPU) + clean eval of merged checkpoint (Spider dev, fresh, replies saved) + general check, two parallel H100 jobs | ~1.2 (est.) |
| 2026-12-05 | Modal | Reproduce smoke test: SFT, GRPO, rejection-sampling SFT at 2 steps each + 3 merges, one H100, about 17 min | ~1.2 (est.) |
| 2026-12-05 | Modal | 20-question demo on a real database (since dropped: source and license unknown) on the final merged model | ~0.3 (est.) |
- Blend sweep (Dec 5): one CPU job (4 cores, 48 GB, a few minutes) to write 4 blended models, then 8 H100 eval jobs (4 x Spider dev + fresh with replies, 4 x general check). Estimate about $4 to $5; check the Modal dashboard.
- Full reproduction run (started Dec 5): one H100, hard cap 10,800 s (about $11.9), expected about 2 h (about $8). Actual: to be filled in.
- White Circle pilot (Dec 5): about 5 short CPU jobs on Modal (cents). White Circle credits used: unknown, to be read from the dashboard (user).

## Reproduction, actual (2026-12-05)
6,159 s on one H100 at $3.95/h = about $6.76 (estimate was $8). Reproduction eval about $0.5 and matched ablation (train about 17 min plus eval) about $1.5 are estimates until the dashboard is checked.
| 2026-12-05 | Modal | Reproduction run (6,159 s), reproduction eval, matched Spider-only ablation (train 911 s + eval), judge-style eval check (148 s) | ~6.8 + ~0.5 + ~1.5 + ~0.2 (est.) |
| 2026-12-05 | Modal | HF upload of the model (CPU, minutes) and the judge-style eval from the Hub (228 s on H100) | ~0.05 + ~0.3 (est.) |
| 2026-12-05 | Modal | Blend adoption: equality check of the shared blend code (CPU), blend + eval of the rebuilt model (CPU + H100, 3 seeds), HF model re-upload (CPU), two judge-style evals from the Hub (about 3 min each) | ~0.1 + ~0.7 + ~0.05 + ~0.6 (est.) |
Running total by estimate: about $36 of the Modal credit since the start. Check the dashboard; these are estimates.
| 2026-12-05 | Modal | Met Museum real-application test: 3 evals on 31 questions with saved replies | ~1.0 (est.) |
| 2026-12-05 | Modal | BIRD dev: two crashed attempts (gold timeout under load, ~1.0) plus two successful 2-set evals of base and blend with replies (~1.5), 1.4 GB of databases stored on the Volume | ~2.5 (est.) |
| 2026-12-05 | Modal | Greedy run: base and blend, Spider dev + fresh, replies saved | ~0.8 (est.) |
| 2026-12-05 | Modal | reproduce.sh smoke test, data from the Hub (1,002 s on H100) | ~1.1 (est.) |
| 2026-12-06 | Modal | BIRD quoting test: base and blend, bird_nohint only, 3 seeds, replies saved, two parallel H100 jobs | ~1.0 (est.) |
| 2026-12-06 | Nebius | Teacher gap pilot, DeepSeek-V4-Pro-0813 and GLM-5.2, 200 questions each (spent_usd 0.377 + 0.539) | 0.92 |

Nebius total so far: about 10.2 of the 25 cap (9.3 + 0.92).
| 2026-12-06 | Modal | Paired regression check: base and blend, IFEval, MMLU 1,500, GSM8K 1,000 x2, BFCL, per-prompt results (plus one failed launch that exited in seconds) | ~2.0 (est.) |
| 2026-12-06 | Modal | Stronger-reward GRPO side experiment: 994-step offline GRPO (97 min, one H100) plus two evals of checkpoints 640 and 680 (Spider dev, fresh, replies saved) | ~6.4 + ~1.5 (est.) |
Modal total so far by estimate: about 55 of the 230 credit (the BIRD note, regression check and this run are included). Check the dashboard.
| 2026-12-06 | Modal | Cross-model comparison: 10 models x (Spider dev + fresh) and BIRD no hint, 20 H100 jobs, replies saved | ~10 (est.) |
| 2026-12-06 | Nebius | Cross-model references on Spider dev, seed 0: gpt-oss-120b, DeepSeek-V4.1-Flash, Qwen3.8-27B (estimated from token counts) | ~3 (est.) |
Modal total by estimate: about 65 of 230; Nebius about 13 of the 25 cap. Check both dashboards.
| 2026-12-06 | Modal | Stronger-base experiment (Qwen3-4B-Instruct-2507): SFT, offline GRPO (83 min), RFT, merges, blend, evals and general checks | ~12 (est.) |
Modal total by estimate: about 77 of 230. Check the dashboard.
- Final full reproduction from the Hub (2026-12-07): first attempt lost at GRPO step 512 (about 59 min, about $4 est.); second attempt 6,158 s (about $6.8 est.) plus two evals (about $0.5 est.). Modal total by estimate: about 127 of 230. Check the dashboard.

## Consolidated tally (2026-12-12), run by run, estimates only (not read from the dashboards)
| Date | Platform | What | USD (est.) |
|---|---|---|---|
| 2026-12-06 | Modal | GRPO rambling variants: lr 1e-5 (stopped near step 860) and KL 0.2 (941 steps), four evals | ~12.5 |
| 2026-12-06 | Modal | MMLU rerun with replies saved, base and blend | ~1.0 |
| 2026-12-06 | Modal and Nebius | Join-data test: SFT 16 min and two evals (Modal ~2.5); join rows generation (Nebius 3.51, from the report) | ~2.5 / 3.51 |
| 2026-12-07 | Modal | Alias test: SFT 15 min and two evals | ~2.5 |
| 2026-12-07 | Modal | Alias-free chain: two sampling jobs, GRPO 857 steps (72 min), RFT, merges, blend, evals and general check | ~12 |
| 2026-12-07 | Modal | Final reproduction from the Hub: lost first attempt (~4), second attempt 6,158 s (~6.8), two evals (~0.5) | ~11.3 |
Modal total, summing every line of this file: about 119 of the 230 credit. Nebius total: 10.2 earlier + about 3 (cross-model references) + 3.51 (join rows) = about 16.7 of the 25 cap. Both are our own estimates; replace them with the dashboard figures when read.
