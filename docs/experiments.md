# Experiment log

One row per Kaggle run. Keep the task set fixed when comparing prompts.

| Date (UTC) | Model | Prompt / payload revision | Tasks | Resolved | Mean time/task | Mean tool calls | Public score | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | gemma-4-12b-it-qat-w4a16-ct | strong-baseline-v1 | 8 dev |  |  |  |  | first baseline |
| 2026-11-27 | Gemma 4 31B QAT | 28 calls, lean prompt | calibrated 24 | 8/24 | 320.8 s | 21.3 | 0.15 | The public score is from competition entry 58994015. The timing and solve count are from the separate development run. |
| 2026-11-29 | Gemma 4 31B QAT | 40 calls, early edit and focused checks | hidden competition set | — | — | — | — | Entry 59092529 exceeded Kaggle's notebook runtime. |
| 2026-11-30 | Gemma 4 31B QAT | Fail-to-pass checks and on-demand review | calibrated 24 | 8/24 | 330.0 s | — | — | Six development tasks reached the eight-minute session timeout. |
| 2026-11-30 | Gemma 4 31B QAT | Fail-to-pass checks and on-demand review | hidden competition set | — | — | — | — | Entry 59154426 exceeded Kaggle's notebook runtime. |
| 2026-12-01 | Gemma 4 31B QAT | 270-second task cap and repository skill | hidden competition set | pending | — | — | pending | Kaggle accepted entry 59210093 from packager v7. The 24-task development run is queued. |

## November 29 submission design

The November 27 development run solved 3/16 FastAPI, Requests and HTTPX tasks combined and 5/8 Rich tasks. Seven tasks reached 28 calls, including one success. Four finished with empty patches. The revision allows 40 calls within the existing eight minutes. The prompt asks for an early source edit and a focused check of the reported behavior. It permits a second check after a correction. The change in both prompt and call budget means a new score alone cannot isolate their individual effects.

- Mikkel Chávez Petersen reports a 0.22 public entry with 40 calls, an early exit and the issue in the system prompt. Our preceding entry already included the issue. [Public notebook](https://www.kaggle.com/code/bliverrigpdoge/lb-0-22-3-tweaks-40-tool-calls-no-training)
- Ayush Thakur reports 50/129 solves at 50 calls and 36/129 at 25 calls under a 15-minute local cap. Repeating one configuration moved its result from 55 to 48 solves. We retained the 31B model, temperature 1.0, 4,096-token thinking budget and visible thoughts. The eight-minute ceiling is per task. Early completion still matters for the overall runtime. [Competition ablations and Kaggle runtime calibration](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250)
- Evgeny Dvorkin describes a focused behavioral check that confirmed a Rich repair with 42/42 tests. We adopted the general practice of checking the public API on the reported input. [Repair walkthrough](https://www.kaggle.com/code/evgendvorkin/gemma-4-rich-3894-41-42-42-42)

## November 30 repair and review

The repair agent attempts a small fail-to-pass check when the reported behavior is ambiguous. It can call a second agent on the same 31B checkpoint after editing, with the focused diff and check result as evidence. This reviewer has no workspace tools. The repair agent makes the final decision, runs checks and submits. The prompt reserves review for a concrete unresolved question with at least two minutes and five tool calls left. The packager tests the review handoff with scripted model responses before a competition submission.

- Agentless separates repair and patch validation and uses reproduction and regression tests to select candidates. SWT-Bench found that generated reproduction tests can help filter proposed patches. This entry uses one candidate and a targeted check within the existing eight-minute budget. [Agentless](https://arxiv.org/abs/2407.01489) · [SWT-Bench](https://proceedings.neurips.cc/paper_files/paper/2024/hash/94f093b41fc2666376fb1f667fe282f3-Abstract-Conference.html)
- Repair Lab reports 0.22 for one configuration and 0.12 for each of two later variants. The current configuration keeps the 40-call ceiling and limits an individual command to 90 seconds. [Repair Lab](https://www.kaggle.com/code/denpugovkin/gemma-4-repair-lab-compare-before-you-submit)

Packager v4 passed directory validation and the scripted review handoff. The downloaded archive matched the local build, with SHA-256 `ee1c825f43d0b436002d1bd2c7a2ef49851fad82d480ed32326df71759cbaa12`. The local retry submitted entry 59154426 once the prior queue slot cleared.

## December 1 runtime revision

The scoring limit is 12 hours for approximately 120 hidden tasks, including sandbox setup. An agent cap of 4.5 minutes totals nine hours at 120 sequential tasks before setup. This is a budget calculation. Measured scoring runtime also depends on task count, setup and serving overhead. [Evaluation](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/evaluation) · [Data](https://www.kaggle.com/competitions/gemma-4-developer-agent/data)

The 31B agent uses 32 tool calls, 48 turns, a 45-second command cap and 2,048 thinking tokens. It batches literal search and Python symbol inspection into one skill call, limits focused tests to 25 seconds before interrupting them and checks a diff without running production files. The prompt stops a stalled search at call 12 unless the evidence supports an immediate edit. It switches tools after malformed calls and removes the separate review model call. No adapter training was performed. [Gemini Canvas guidance](https://share.gemini.google/NiA0pwUX4ilh)

The official compiler ran the lookup skill and reached the patch submission tool in the scripted packager smoke test. The local fixture verified search, audit, an ordinary targeted pytest run and the 25-second test cutoff. The packager and local archive share SHA-256 `bee43bbf2cf4cd94cce2d93f5fa106d972e8eea419416d539919373d75268a5f`. The development timing run uses v7. Development v8 has the same final audit behavior as the submission.

## Run checklist

- [ ] Notebook committed / copied to Kaggle.
- [ ] `DEV_N_TASKS` or `DEV_TASK_IDS` recorded.
- [ ] `dev_results.csv` copied from `/kaggle/working`.
- [ ] `submission.zip` created and submitted.
- [ ] Next change chosen from one variable only.
