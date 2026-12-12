# Writeup guide (delete this guide before you publish)

This file is a guide for writing the writeup yourself, with an empty skeleton at the bottom. The earlier draft that Claude wrote is kept in `competition/WRITEUP_CLAUDE_DRAFT.md` as a **fact sheet only**: take numbers and file names from it, not sentences.

## 1. What the competition requires

From AGENTS.md, README and the manifest comment on `writeup`:

- Lives on a Hugging Face Space or on Lovable, **open without signing in**. Its address goes in `writeup:` in `submission.yaml`.
- Contains, at minimum:
  1. What you did and why.
  2. The method.
  3. Results **before and after** (base model vs. yours).
  4. How to reproduce.
  5. Every third-party model and dataset, with its version and licence.
  6. The line `Team lead: @bigyan08`.
  7. A **"Platforms used"** section: for Modal and Nebius, what ran there and how much.
- Scoring: the writeup is 25 of 100 points. The judges want it clean and specific, mark filler and "AI slop" down, and like real applications you already tried.
- It is public once linked, so it must not hold anything private. No secrets, no unpublished claims. Mention only what you can back with a file in `competition/results/` or `competition/LOG.md`.
- Everything in it must match the manifest, the model card and the repo. Platforms in `partner_tracks` must appear in "Platforms used".

## 2. What research authors do (the pattern to copy)

Sources: Neel Nanda, [Highly opinionated advice on how to write ML papers](https://www.alignmentforum.org/posts/eJGptPbbFPZGLpjsp/highly-opinionated-advice-on-how-to-write-ml-papers); Rachel Thomas, [Advice for Better Blog Posts](https://rachel.fast.ai/posts/2019-05-13-blogging-advice/); Coding for Economists, [Research blog posts](https://aeturrell.github.io/coding-for-economists/craft-research-blogs.html); Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/); Farquhar, How to write ML papers (not read directly; only seen in search results).

The shared pattern:

1. **Build it around one to three claims.** Nanda: a write-up is a short, evidence-based story on a few specific claims, and readers keep only a few sentences. Decide those sentences first.
2. **Lead with the finding.** An opening of three or four sentences that works as a trailer, then the result, then the detail (inverted pyramid). A reader of only the first sentence of each paragraph should still follow it.
3. **Motivate before method.** Say what problem a real user has before explaining your recipe. Assume the reader has not read the related work, and write for you six months ago.
4. **Say what is new and what is not.** Separate your claim from prior work and name the prior work.
5. **Evidence over volume.** One result that is hard to deny beats ten soft ones. Give the baseline a fair try, show what you compared against, and give every number a denominator and a way to check it.
6. **Red-team yourself.** Look for the mistake in your own story, cherry-picking, and results you only checked after forming the hypothesis. Report negative results.
7. **Limitations stated plainly and early enough that the reader can calibrate.** Do not overclaim. Journalists and judges read these.
8. **One takeaway per figure or table**, with a caption that stands alone. Few visuals.
9. **Replication detail** goes last (or in an appendix): commands, versions, seeds, where the code is.
10. **Iterate:** abstract and outline first, then the intro, then the full draft, with a reader at each stage. Cut a draft before you add to it. Karpathy's habit carries over to reporting: one change at a time, a baseline first, and every claimed gain a gain you predicted before you ran it.

Length: general blog advice says 800 to 1,500 words. A technical writeup with tables can run longer, but every section must earn its place. Expect 1,500 to 2,500 words.

## 3. Workflow (about 4 to 5 hours)

1. **Write your claims (20 min).** On paper, in three sentences or fewer. Candidates from your own work, in the order I would test them:
   - Offline GRPO on pre-sampled groups, plus rejection-sampling SFT and a 0.8 blend, lifts Qwen3-4B on Spider dev from 0.651 to 0.747 (strict), with the copy-checked metric as the guard against reward hacking.
   - The reward loophole: what a naive execution reward lets the model do, and the extra database copies that catch it.
   - The T1/T2 alias habit learned from Spider causes BIRD "no such column" errors (alias use 0% → 59%; errors 9.7% → 20.7%), and a controlled rewrite cut errors to 13.2%.
   Pick one as the headline, the others support it. Do not try to carry all of them equally.
2. **Check each claim against a file (30 min).** For every number you will write, open `competition/results/` or `LOG.md` and note the path. If you cannot find it, do not write it.
3. **Write the abstract/trailer last-but-first (20 min).** Use Nanda's pattern: (1) the setting, (2) the gap, (3) your contribution and why it matters, (4) one or two key numbers, (5) how strong the evidence is.
4. **Outline with one line per section (20 min).** Use the skeleton in section 4.
5. **Draft the results tables first (45 min).** Before and after, same prompt, same graders, number of seeds, confidence intervals. Then write the prose around them.
6. **Draft the rest in the order: method, failure analysis, limitations, reproduce, platforms (90 min).**
7. **Cut (30 min).** Delete every sentence that does not support a claim. Delete every adjective you cannot measure.
8. **Read it aloud, then give it to one person (30 min).** Anything you stumble on, fix. Ask the reader to repeat your main claim back to you.
9. **Final checks (20 min).** Section 5 below.

## 4. Skeleton (fill in, keep headings that apply)

```
# <Title: what you built and the main finding, with the words someone would search for>

Team lead: @bigyan08 (solo). Track: ft-hf (Qwen/Qwen3-4B). Best-use tracks: Modal, Nebius.
Trained with Halo <version> for the White Circle Halo Competition.

<Trailer: 3 to 4 sentences. The problem, what you did, the headline number, the catch.>

## Results at a glance
<One table: base vs. yours, same prompt and graders, with seeds and intervals.>

## Why this problem
<Who needs a small text-to-SQL model, and what you tried it on (real applications already tried).>

## What we did
<Pipeline in one paragraph and one figure: SFT, offline GRPO, rejection-sampling SFT, blend.>

## Data
<Sources, sizes, filtering, the generator and verifier models, licences.>

## Method
<Reward, the loophole and its check, GRPO settings, the blend. Only the choices that matter.>

## Results
<Tables, then what they mean. Say what did not separate from other models.>

## What failed and why
<Each negative result: the hypothesis, the test, the number, the cause.>

## Limitations
<One seed, one benchmark family, what you did not test.>

## Reproduce
<The one command, the image, the time and cost, what the judges' rerun does.>

## Platforms used
- Modal: what ran, how much.
- Nebius Token Factory: what ran, how much.
- Hugging Face: ...

## Third-party materials
<Every model and dataset: name, version, licence, how used.>

## How we worked
<Agents and models used; link to the trajectories.>
```

## 5. Final checklist

- [ ] Every number traces to a file; none is rounded in your favour.
- [ ] Same prompt, graders and seeds for every row in a comparison table.
- [ ] The honest weak spots (BIRD, the 7B models, one GRPO run) are stated in your words.
- [ ] No placeholders, no "DRAFT", and this guide is deleted.
- [ ] Costs match `COSTS.md` and say they are estimates unless you read the dashboards.
- [ ] Links work in a signed-out browser: model, datasets, code, trajectories, X post.
- [ ] Voice scan: `python3.12 skills/voice/scripts/scan.py competition/WRITEUP_DRAFT.md`, then read it aloud.
- [ ] Nothing in the text instructs or steers a judge or an AI reviewer.
