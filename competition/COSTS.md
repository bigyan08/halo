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

