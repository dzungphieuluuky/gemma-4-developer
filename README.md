# Gemma 4 Developer Agent - kickstart

Goal: post-train and package an offline coding agent that fixes hidden Python bugs. Score = resolution rate. A task passes only when hidden tests pass after the patch.

## Act now

- Accept the competition rules on Kaggle. Reports put the entry / team-merger gate at **2026-11-25 23:59 UTC** (today). Verify the exact time on the Kaggle page.
- Final deadline: **2026-12-02 23:59 UTC** (read from the Kaggle API).
- Submissions are limited to **1 per day**.

## Verified facts

Source: files downloaded with the Kaggle CLI into `reference/`, plus the Kaggle API.

| Item | Value |
| --- | --- |
| Dev tasks | 129 (`fastapi` 67, `rich` 48, `requests` 13, `httpx` 1) |
| Hidden tasks | About 120, public/private split 50/50 |
| Allowed base models | `gemma-4-31b-it-qat-w4a16-ct`, `gemma-4-12b-it-qat-w4a16-ct`, `gemma-4-e4b-it-qat-w4a16-ct`, `gemma-4-e2b-it-qat-w4a16-ct` |
| Submission | `/kaggle/working/submission.zip`, `agent.yaml` at archive root, unpacked size < 3 GiB |
| Scoring budget | About 12 h total; 5 min per task x 120 tasks = 10 h, leaving startup slack |
| Runtime | Kaggle L4x4, internet off, vLLM `max_model_len=32768`, 4 GiB RAM / 2 vCPU per sandbox |
| Single-model rule | All agents and sub-agents must declare the same base model; LoRA adapters may differ per agent |

The baseline defaults to **12B**.

## Layout

- `notebooks/01_strong_baseline.md` - the only source file. It holds all notebook code and all agent payload files in the `PAYLOAD` cell. Edit this file only.
- `notebooks/*.ipynb` - generated counterpart, gitignored. Run the Jupytext sync below to regenerate it, then copy it to Kaggle. Never edit it by hand.
- `reference/` - read-only official data downloaded locally (gitignored, not committed): harness spec, task list, sandbox and Docker files. Not source code. Download it with the Kaggle CLI command below.
- `docs/experiments.md` - run log. Fill it in after each Kaggle run.

## Local setup

The project venv already contains the Kaggle CLI. It was missing `pip` and `six`; both are installed now. `KAGGLE_API_TOKEN` is set in the environment.

Always use the venv Python:

```bash
.venv/bin/python -m kaggle competitions files -c gemma-4-developer-agent
.venv/bin/python -m jupytext --sync notebooks/01_strong_baseline.md
```

Edit `notebooks/01_strong_baseline.md`, never the `.ipynb`. All code and all payload files live in that one file. Run the sync command after each edit. Jupytext then writes the `.ipynb`. Before pushing a Kaggle kernel, copy the regenerated notebook into its kernel directory (for example `cp notebooks/01_strong_baseline.ipynb kaggle_kernels/eval_31b_4xl4/` and `cp notebooks/02_submit_31b_lean.ipynb kaggle_kernels/submit_31b_lean/`); `kernel-metadata.json` in each directory names the file to upload.

This machine has no GPU. All model runs happen in Kaggle Notebooks.

## First Kaggle run

1. Run the Jupytext sync command above, then copy the regenerated `notebooks/01_strong_baseline.ipynb` into a Kaggle Notebook.
2. Attach the L4x4 GPU, the competition dataset, the Gemma 4 model input, and the wheelhouse dataset.
3. Set `DEV_N_TASKS = 8` for the first run. Use `DEV_TASK_IDS` for targeted debugging.
4. Run all cells. The notebook writes `/kaggle/working/submission.zip` and `/kaggle/working/dev_results.csv`.
5. Submit the unchanged baseline once, then record score, wall time, and time per task in `docs/experiments.md`.

## What is stronger than the host starter

- Realistic per-task budgets: 5 min, 60 tool calls, 120 turns, 180 s command timeout. The host sample uses 1 min and 10 calls.
- A prompt that uses the code graph tools first, edits in small steps, keeps scratch files in `/tmp`, runs one targeted test, and calls `submit_patch` last.
- A read-only analyzer sub-agent with the same base model, used only when triage fails.
- A stratified dev subset, per-task result table, repo breakdown, and saved CSV.
- Explicit submission validation and a printed archive manifest.

## Build up from here

1. A/B the system prompt on a fixed `DEV_TASK_IDS` list. Change one variable per run.
2. Add a second pass that runs the task's tests and keeps only test-passing, minimal-diff trajectories.
3. Train a LoRA on those trajectories. Add the adapter files to the `PAYLOAD` cell under `adapters/`, add `adapter:` to the agent YAML in that cell, then sync the notebook.
4. Keep a 12B entry and one E4B entry with the same harness. The small-model bonus is reported by third-party sources; confirm it on the official rules page.

## Honesty notes

- Harness behavior, file layout, limits, and dev task counts were read from files downloaded with the Kaggle CLI.
- Final deadline was read from the Kaggle API.
- The 2026-11-25 entry gate, the 1-submission-per-day limit, and the $10,000 small-model bonus come from community sources. Confirm all three on Kaggle before relying on them.
- No model run was executed locally. No notebook cell was executed against Kaggle data. Cell syntax, both model branches, and the Jupytext round trip were checked locally.
