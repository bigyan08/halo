# Notes from the Halo Competition Participant Guide

## Decisions by the user (Dec 4)

0. Dec 5: the user says the deadline is **Dec 10 for sure**. The HF token and X account are created later, near the deadline, when the user says so.
   Do not publish, push to the public fork or post before then.

1. Deadline: assume **Dec 10, 11:59 PM CET** (Dec 11, about 4:44 AM Nepal). Do not rely on the Dec 13 PT date.
2. Best-use tracks: enter `modal` and `nebius` (set in submission.yaml). HuggingFace is not an allowed `partner_tracks` value and
   `ft-hf` is already its own track, so it is credited in the writeup's Platforms used section, `generated_with`, `builds_on`,
   public model and dataset repos with cards, and a HuggingFace Space for the writeup (ideally with a small demo).
3. Dataset license: the safest choice, release the whole training set under CC-BY-SA-4.0 (Spider is share-alike). Say so in the dataset card.
   Nothing is published to HuggingFace until the user says so.

Read on 2026-12-04 through the Notion connector (the public page is rendered with JavaScript, so a plain fetch gets nothing).
Guide: https://whitecircle.notion.site/Halo-Competition-Participant-Guide-426c3dbe979081339184c8e3efef870d
Terms (last updated Nov 26): https://whitecircle.com/halo/competition/terms.md
Pages not read yet: Credits, Compute, Prizes, Teams, Discord, Best-use, Modal, Nebius, White Circle, Discord FAQ.

## The deadline is unclear: ask the organizers

| Source | Says | Page last edited |
|---|---|---|
| Guide main page | submissions close Dec 13, 11:59 PM PT; judging Dec 14-20; winners Dec 21 | Dec 3, 23:41 UTC |
| Guide "How to submit" | Dec 13, 11:59 PM PT = Dec 14, 07:59 UTC = Dec 14, 08:59 CET = Dec 14, 13:29 IST; but its "After the deadline" table still says judging Dec 11-17, winners Dec 18 | Dec 3, 23:44 UTC |
| Guide "Post-training" page | Dec 10, 11:59 PM CET | Dec 1 |
| Guide FAQ | Dec 10, 11:59 PM CET; "commits after Dec 10 are checked on GitHub and HuggingFace" | Dec 1 |
| Halo `competition` branch README and AGENTS.md (tip f08583f6, our base) | Dec 10, 11:59 PM CET | n/a |
| Terms | no date; "before the deadline on the Competition Page"; dates may be amended and are announced on the Competition Page or Discord (12.1) | Nov 26 |

The two newest edits say Dec 13 PT, the older pages and the repo say Dec 10 CET. Probably extended, not confirmed.
**Plan to Dec 10 until an organizer confirms.** Ask in Discord `#announcements` or `#support`, or halo@whitecircle.ai.
If Dec 13 PT holds (Dec 14, 08:59 CET), Dec 11-13 is spare time for GRPO. Never push to GitHub or HuggingFace after the real cutoff.

## How a fine-tune is judged (Post-training page)

Order: 1. rerun our eval command on base and trained model (same sampling, 3 seeds, numbers must match within noise).
2. fresh items from our generator, gain must hold. 3. contamination check (exact and near duplicates against eval and fresh items).
4. general check: instruction following, general knowledge, math, tool use; a clear drop costs points, a large drop disqualifies.
5. read 100 random training rows. 6. efficiency claims measured on the same serving setup. 7. top 5 per track are retrained
from recipe and seed on their compute, then steps 1 and 2 again.
Anything except retraining and evaluating the model has a hard 30-minute limit. Everything must work on the public Halo image.
Score: objective result 35, usefulness 20, data and evals 20, writeup 25. Writeup must be clean and specific, "no AI slop", and
should include real applications already tried.

## What the submission needs

- Public fork has final code, `competition/submission.yaml` (`final_review: true`) and `competition/SUBMISSION.md`, matching the latest private code.
- Model (adapter) and datasets (training, synthetic, eval sets) public on HuggingFace by the final submission; private before.
  Cards say they are for the WhiteCircle Halo competition and trained with Halo. Do not commit to them after the cutoff.
- Training code, configs, data generation code, eval code, and trajectories of the coding agent in the public fork or on HuggingFace.
- Writeup on a HuggingFace Space or Lovable, open without sign-in, with `Team lead: @bigyan08` and a "Platforms used" section.
- X post linking the writeup, address in `finetune.post` (required for post-training).
- Trajectories: Claude Code sessions are in `~/.claude/projects/-home-bigyan-Desktop-halo-comp-halo-private/` (.jsonl plus subagent files).
  Scan with `trufflehog filesystem ./trajectories`, redact, `tar -czf`, upload to a HuggingFace repo or commit if under 10 MB.
  `cleanupPeriodDays` must not be 0. Put the address in `trajectories`.
- No file over 10 MB, changed files under 100 MB in total, no symlinks, submodules or secrets, history included.
- The GitHub App must be installed on the private repo and on the public fork; the fork must exist before the cutoff.
- Private repo collaborators are exactly the team (at most 4 people ever committing).

## Platforms used (writeup section, and `partner_tracks` in the manifest)

To enter a partner best-use track, list the platform in the writeup (what ran there, how much), in `partner_tracks`
(`modal`, `nebius`, ...), and describe it in manifest section 6. An undisclosed platform does not count.
We used: Modal (training and eval on H100) and Nebius Token Factory (synthetic data and verification), plus Hugging Face for Spider.
Decided: yes, `partner_tracks: ["modal", "nebius"]`.

## Licensing flags for our data

- Spider is CC-BY-SA-4.0 (share-alike). Our training set holds 6,576 Spider rows; the guide wants datasets under Apache-2.0.
  Decided: release the whole set under CC-BY-SA-4.0.
- Guide: "If you generate data with an API model, also follow that provider's terms." Check output terms for DeepSeek-V4.1-Flash,
  gpt-oss-120b and MiniMax-M3 (verifier only) and for Nebius itself. List every model and dataset with versions.
- The trained model follows its base model's license (Qwen3-4B).

## Where to ask

Discord `#halo` for Halo bugs, `#support` for anything else, `#support-credits`, `#support-modal`, `#support-nebius`.
Loopholes in a benchmark: report privately to halo@whitecircle.ai, never exploit.
Rules and setup: halo@whitecircle.ai.
