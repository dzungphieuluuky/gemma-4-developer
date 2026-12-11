---
jupyter:
  jupytext:
    formats: ipynb,md
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.7
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Gemma 4 31B / E4B — Concurrent 4× L4 Evaluation & Rollout Collector

This `.md` file is the only source of the notebook code and the agent payload.
Sync with `.venv/bin/python -m jupytext --sync notebooks/01_strong_baseline.md`.
Never run locally without GPUs — push to Kaggle with `NvidiaL4` (4× L4) via Kaggle CLI.

## 1. Environment configuration & offline wheelhouse

```python
import glob
import importlib
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['TRANSFORMERS_NO_FLAX'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['VLLM_NO_USAGE_STATS'] = '1'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ['VLLM_ENGINE_READY_TIMEOUT_S'] = '1200'
os.environ['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS'] = '1'
os.environ['NCCL_DEBUG'] = 'WARN'
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['LITELLM_TELEMETRY'] = 'False'
os.environ['LITELLM_LOG'] = 'WARNING'
os.environ['OPENAI_API_KEY'] = os.environ.get('OPENAI_API_KEY', 'EMPTY')
os.environ['LOCAL_API_KEY'] = os.environ.get('LOCAL_API_KEY', 'EMPTY')
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['OTEL_SDK_DISABLED'] = 'true'
os.environ['OTEL_PYTHON_DISABLED'] = 'true'


def configure_logging() -> None:
    """Silence verbose third-party loggers."""
    for name in (
        'LiteLLM',
        'LiteLLM Router',
        'LiteLLM Proxy',
        'litellm',
        'httpx',
        'httpcore',
        'openai',
        'urllib3',
        'opentelemetry',
        'opentelemetry.context',
    ):
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)
        if 'litellm' in name.lower():
            lg.propagate = False
            lg.handlers.clear()


configure_logging()

WHEELHOUSE_DIR = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
if not WHEELHOUSE_DIR.is_dir():
    hits = sorted(Path('/kaggle/input').rglob('swegemma-*.whl'))
    assert hits, 'Wheelhouse dataset not found under /kaggle/input'
    WHEELHOUSE_DIR = hits[0].parent

for pth_pattern in (
    '/usr/local/lib/python*/dist-packages/*cutlass*.pth',
    '/usr/local/lib/python*/site-packages/*cutlass*.pth',
):
    for pth in glob.glob(pth_pattern):
        try:
            os.unlink(pth)
        except OSError:
            pass

tmp_whl = Path('/tmp/wheelhouse')
tmp_whl.mkdir(parents=True, exist_ok=True)
for w in WHEELHOUSE_DIR.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    target_name = (
        w.name.replace('cu128', '+cu128')
        if ('cu128' in w.name and '+' not in w.name)
        else w.name
    )
    target = tmp_whl / target_name
    if not target.exists():
        try:
            os.symlink(w, target)
        except OSError:
            shutil.copyfile(w, target)

wheels = sorted(str(w) for w in tmp_whl.glob('*.whl'))
print(f'Installing {len(wheels)} wheels from {WHEELHOUSE_DIR}...')
subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels],
    check=True,
)
importlib.invalidate_caches()
configure_logging()
print('Wheelhouse installation complete.')
```

## 2. Time-budgeted repair agent and repository skill

```python
import re
from collections import Counter

from swegemma.models import load_tasks

# --- User knobs -------------------------------------------------------------
MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'   # 31B / 12B / e4b / e2b QAT variants
EVAL_SPLIT = 'calibrated_24'                 # 'calibrated_24' | 'stratified_24' | 'dev_70' | 'rich_44' | 'all_114'
DEV_TASK_IDS = []                            # explicit override if non-empty
EVAL_CONCURRENCY = 2                         # 31B/12B: keep active KV <= 28k < 46k on tp=4 (zero preemption)
CONCURRENCY_PER_GPU = 2                      # E4B/E2B: concurrent tasks per tp=1 GPU server (x4 = 8)
THINKING_BUDGET = 2048
MAX_TOOL_CALLS = 32
MAX_TIME_MINUTES = 4.5
TIMEOUT_SECONDS = 45
MAX_TURNS = 48
IS_COMPETITION_RERUN = os.environ.get('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower() in ('1', 'true', 'yes')

SYSTEM_PROMPT = f"""Fix the reported behavior in /workspace with a small source patch. The grader runs its own regression tests on a clean checkout. Keep tests and test configuration intact.

Find the code quickly. Extract the exact public API and expected behavior from the issue. If a file is named, read its relevant range. Otherwise use run_skill_script with skill_name repo-intel, file_path scripts/repo_intel.py and args ["locate", "exact symbol", "second clue"]. Inspect the closest implementation and immediate caller. If a tool emits a schema or JSON error, switch to one short read_file or run_command call with fresh arguments.

Get an early working edit. Use a tiny pre-edit reproduction only if it will quickly distinguish two plausible causes. Aim to edit by paid call 8. At call 12 with no source edit, apply one targeted change only if the existing evidence supports it. Otherwise finish the task immediately. Keep scratch files in /tmp.

Verify one behavior. After an edit, use the skill with args ["test", "tests/test_file.py::test_name"], or a concise direct assertion if imports and fixtures permit. The focused pytest wrapper stops after 25 seconds. On a relevant failure and with time left, make one correction. Skip broad tests and leave dependency setup alone. Use args ["audit"] or git diff --check if you need to inspect a multi-file change.

You have {MAX_TIME_MINUTES} minutes and {MAX_TOOL_CALLS} paid calls. When late in the run, use get_status before testing or reworking. With less than 55 seconds left, finish the current coherent patch and submit_patch. Call submit_patch once, then stop.

Issue
{{problem_description}}
{{hints?}}
"""

PAYLOAD = {
    'agent.yaml': f"""name: swe_agent
model: {MODEL_NAME}
instruction: !include prompts/system.md
tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
skills:
  - skills/repo-intel
generate_content_config: !include configs/sampling.yaml
""",
    'configs/sampling.yaml': f"""temperature: 0.3
top_p: 0.95
top_k: 64
max_output_tokens: 4096
thinking_config:
  thinking_budget: {THINKING_BUDGET}
  include_thoughts: true
""",
    'eval_config.yaml': f"""evaluation:
  timeout_seconds: {TIMEOUT_SECONDS}
  max_tool_calls: {MAX_TOOL_CALLS}
  max_time_minutes: {MAX_TIME_MINUTES}
  max_turns: {MAX_TURNS}
""",
    'skills/repo-intel/SKILL.md': '''---
name: repo-intel
description: Locate Python code, run one focused test, and audit the working tree with bounded output.
---

Call run_skill_script with skill_name repo-intel and file_path scripts/repo_intel.py.
Pass args as a list of strings:
- ["locate", "specific symbol", "exact error text"] searches up to three literal clues.
- ["test", "tests/test_file.py::test_case"] runs one pytest test for at most 25 seconds.
- ["audit"] checks the diff and parses changed Python files without executing them.

Use read_file or run_command directly if the skill call fails.
''',
    'skills/repo-intel/scripts/repo_intel.py': r'''import argparse
import ast
from pathlib import Path
import subprocess
import sys
import tempfile

# ADK changes into a temporary directory before running the skill. The
# original interpreter command still points to the wrapper in the repository.
wrapper_path = Path(sys.orig_argv[1]).resolve()
wrapper_dir = wrapper_path.parent
ROOT = wrapper_dir if (wrapper_dir / ".git").exists() else Path.cwd().resolve()


def git(*args):
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=5
    )


def workspace_file(name):
    path = (ROOT / name).resolve()
    return path if path.is_relative_to(ROOT) and path.is_file() else None


def locate(terms):
    options = [part for term in terms[:3] for part in ("-e", term)]
    search = git("grep", "-n", "-I", "-F", "-m", "2", *options, "--", "*.py")
    if search.returncode == 1:
        print("No Python matches. Try an alternate symbol or an explicit file path.")
        return
    if search.returncode:
        print(search.stderr[:600])
        return

    matches = search.stdout.splitlines()
    # Favor exact leading search terms and source over tests when both match.
    matches.sort(key=lambda hit: (hit.startswith(("tests/", "test/")), terms[0] not in hit))
    shown = set()
    for match in matches:
        name, number, _ = match.split(":", 2)
        if name in shown:
            continue
        shown.add(name)
        print(match[:200])
        path = workspace_file(name)
        if path and path.stat().st_size <= 256_000:
            source = path.read_text(encoding="utf-8", errors="replace")
            line = int(number)
            try:
                nodes = ast.walk(ast.parse(source))
                containers = (
                    node for node in nodes
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.lineno <= line <= node.end_lineno
                )
                enclosing = min(containers, key=lambda node: node.end_lineno - node.lineno, default=None)
            except SyntaxError:
                enclosing = None
            if enclosing:
                print(f"  {enclosing.name}, lines {enclosing.lineno}-{enclosing.end_lineno}")
            lines = source.splitlines()
            if len(shown) <= 3:
                start = max(1, line - 2)
                for n, text in enumerate(lines[start - 1:line + 2], start=start):
                    print(f"  {n}: {text[:140]}")
        if len(shown) == 6:
            break


def targeted_test(node):
    filename, separator, selection = node.partition("::")
    path = workspace_file(filename)
    if not separator or not selection or not path or path.suffix != ".py":
        print("Supply one test node as path/to/test_file.py::test_name.")
        return
    target = f"./{path.relative_to(ROOT).as_posix()}::{selection}"
    with tempfile.TemporaryFile() as output:
        result = subprocess.run(
            ["timeout", "-k", "2s", "25s", sys.executable, "-m", "pytest", "-q",
             "--tb=short", "-x", "-p", "no:cacheprovider", target],
            cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
        )
        size = output.tell()
        output.seek(0)
        first = output.read(500 if size > 2400 else 2400)
        print(first.decode(errors="replace").rstrip())
        if size > 2400:
            output.seek(-1800, 2)
            print("[output truncated]")
            print(output.read().decode(errors="replace").rstrip())
    print(f"pytest exit {result.returncode}" + (" (time limit)" if result.returncode in (124, 137) else ""))


def audit():
    diff = git("diff", "HEAD", "--check")
    print(f"git diff --check exit {diff.returncode}")
    if diff.stdout or diff.stderr:
        print((diff.stdout + diff.stderr)[:600])
    changed = git("diff", "HEAD", "--name-only", "-z")
    untracked = git("ls-files", "--others", "--exclude-standard", "-z")
    names = dict.fromkeys((changed.stdout + untracked.stdout).strip("\0").split("\0"))
    names.pop("", None)
    if wrapper_dir == ROOT:
        names.pop(wrapper_path.name, None)
    print(f"{len(names)} changed or untracked files")
    for name in list(names)[:20]:
        path = workspace_file(name)
        print(name[:180])
        if path and path.suffix == ".py" and path.stat().st_size <= 256_000:
            try:
                compile(path.read_bytes(), name, "exec")
            except (SyntaxError, ValueError) as error:
                print(f"  Syntax error: {error}")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("locate").add_argument("terms", nargs="+")
    commands.add_parser("test").add_argument("node")
    commands.add_parser("audit")
    args = parser.parse_args()
    if args.mode == "locate":
        locate(args.terms)
    elif args.mode == "test":
        targeted_test(args.node)
    else:
        audit()


if __name__ == "__main__":
    main()
''',
    'prompts/system.md': SYSTEM_PROMPT,
}

DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
WORKING_DIR = Path('/kaggle/working')
WORKING_DIR.mkdir(parents=True, exist_ok=True)
AGENT_DIR = WORKING_DIR / 'sample_submission'

if AGENT_DIR.exists():
    shutil.rmtree(AGENT_DIR)
for rel, content in PAYLOAD.items():
    dest = AGENT_DIR / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding='utf-8', newline='\n')

brace_tokens = set(re.findall(r'\{[^}]+\}', SYSTEM_PROMPT))
assert brace_tokens == {'{problem_description}', '{hints?}'}, brace_tokens

TASKS_PATH = DATA_DIR / 'tasks.jsonl'
tasks = load_tasks(TASKS_PATH)
print(f'Model: {MODEL_NAME} | IS_COMPETITION_RERUN={IS_COMPETITION_RERUN} | tasks={len(tasks)}')
print('Repos:', dict(Counter(t.repo for t in tasks)))
```

## 3. Start 4× L4 vLLM Server(s) (Skipped on Competition Rerun)

```python
import litellm
import torch
from adk_submission import VllmConfig, VllmServer, discover_adapters
from adk_submission.discovery import discover_declared_models
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

litellm.drop_params = True

ALLOWED_MODEL_NAMES = frozenset({
    'gemma-4-31b-it-qat-w4a16-ct',
    'gemma-4-12b-it-qat-w4a16-ct',
    'gemma-4-e4b-it-qat-w4a16-ct',
    'gemma-4-e2b-it-qat-w4a16-ct',
})
MODEL_VLLM_EXTRA_ARGS = {
    'gemma-4-12b-it-qat-w4a16-ct': (
        '--hf-overrides',
        '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}',
    ),
}
INFERENCE_API_KEY = os.environ.get('LOCAL_API_KEY', 'EMPTY')

declared_models = discover_declared_models(AGENT_DIR)
assert len(declared_models) == 1, f'Expected 1 declared model, got: {sorted(declared_models)}'
declared_model = next(iter(declared_models))
assert declared_model in ALLOWED_MODEL_NAMES, f'Unsupported model {declared_model!r}'

adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
adapter_map = getattr(adapters, 'adapters', None) or {}
detected_ranks = [r for info in adapter_map.values() if (r := getattr(info, 'rank', None)) is not None and r > 0]

gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f'Detected GPUs: {gpu_count}')
if gpu_count > 0:
    print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip())
if gpu_count < 4 and not IS_COMPETITION_RERUN:
    print(f'WARNING: Expected 4x L4 GPUs, found {gpu_count}.')

server_instances = []
model_registries = []

if not IS_COMPETITION_RERUN:
    MODEL_PATH = Path(f'/kaggle/input/models/google/gemma-4/other/{declared_model}/2')
    if not MODEL_PATH.exists():
        cands = sorted(Path('/kaggle/input').rglob(f'*{declared_model}*/**/config.json'))
        assert cands, f'Model weights not found for {declared_model}'
        MODEL_PATH = cands[0].parent

    dtype = 'bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'auto'
    is_small_model = declared_model in ('gemma-4-e4b-it-qat-w4a16-ct', 'gemma-4-e2b-it-qat-w4a16-ct')

    if is_small_model and gpu_count >= 2:
        # Branch B: 4 independent tp=1 vLLM replicas (one per L4 GPU) for zero-overhead data parallelism
        for gpu_idx in range(gpu_count):
            port = 8000 + gpu_idx
            orig_cuda_vis = os.environ.get('CUDA_VISIBLE_DEVICES')
            os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_idx)
            try:
                cfg = VllmConfig(
                    model=str(MODEL_PATH),
                    port=port,
                    host='127.0.0.1',
                    tool_call_parser='gemma4',
                    reasoning_parser='gemma4',
                    max_model_len=32768,
                    dtype=dtype,
                    gpu_memory_utilization=0.90,
                    enable_auto_tool_choice=True,
                    enable_lora=bool(adapter_map),
                    max_loras=max(1, len(adapter_map)),
                    max_lora_rank=max(detected_ranks) if detected_ranks else 128,
                    scheduler_reserve_full_isl=False,
                    tensor_parallel_size=1,
                    startup_timeout=60 * 20,
                    extra_args=MODEL_VLLM_EXTRA_ARGS.get(declared_model, ()),
                )
                srv = VllmServer(cfg, adapter_manifest=adapters)
                srv.start()
            finally:
                if orig_cuda_vis is None:
                    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
                else:
                    os.environ['CUDA_VISIBLE_DEVICES'] = orig_cuda_vis
            server_instances.append(srv)
            model_registries.append(
                srv.create_model_registry(aliases=[declared_model], model_prefix='openai/', api_key=INFERENCE_API_KEY)
            )
            print(f'vLLM replica {gpu_idx} started on {srv.base_url} (CUDA_VISIBLE_DEVICES={gpu_idx}, tp=1)')
    else:
        # Branch A: 31B / 12B — tensor_parallel_size=4 across all 4 L4 GPUs simultaneously
        tp_size = 4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1)
        cfg = VllmConfig(
            model=str(MODEL_PATH),
            port=8000,
            host='127.0.0.1',
            tool_call_parser='gemma4',
            reasoning_parser='gemma4',
            max_model_len=32768,
            dtype=dtype,
            gpu_memory_utilization=0.90,
            enable_auto_tool_choice=True,
            enable_lora=bool(adapter_map),
            max_loras=max(1, len(adapter_map)),
            max_lora_rank=max(detected_ranks) if detected_ranks else 128,
            scheduler_reserve_full_isl=False,
            tensor_parallel_size=tp_size,
            startup_timeout=60 * 20,
            extra_args=MODEL_VLLM_EXTRA_ARGS.get(declared_model, ()),
        )
        srv = VllmServer(cfg, adapter_manifest=adapters)
        srv.start()
        server_instances.append(srv)
        model_registries.append(
            srv.create_model_registry(aliases=[declared_model], model_prefix='openai/', api_key=INFERENCE_API_KEY)
        )
        print(f'vLLM server started on {srv.base_url} (tp={tp_size})')
else:
    print('Competition rerun detected: skipping local vLLM startup.')
```

## 4. Concurrent 4× L4 Evaluation on Sound Tasks + GPU Telemetry

```python
import asyncio
import concurrent.futures
import threading
import time

import pandas as pd
import yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator

limits, gen_constraints = build_submission_limits()

# 15 verified unsound tasks (empty passes or gold fails) from dmitriigluzdov's audit
UNSOUND_TASK_IDS = frozenset({
    'fastapi_14077', 'fastapi_14186', 'fastapi_14356', 'fastapi_14851', 'fastapi_15745',
    'requests_6589', 'requests_6592', 'requests_6629', 'requests_6757', 'requests_7433', 'requests_7502',
    'rich_3480', 'rich_3486', 'rich_3772', 'rich_4006',
})


def select_eval_tasks(all_tasks):
    if DEV_TASK_IDS:
        wanted = set(DEV_TASK_IDS)
        return [t for t in all_tasks if t.instance_id in wanted]
    sound = [t for t in all_tasks if t.instance_id not in UNSOUND_TASK_IDS]
    dev_70 = [t for t in sound if t.repo != 'Textualize/rich']
    rich_44 = [t for t in sound if t.repo == 'Textualize/rich']
    if EVAL_SPLIT == 'dev_70':
        return dev_70
    if EVAL_SPLIT == 'rich_44':
        return rich_44
    if EVAL_SPLIT == 'all_114':
        return sound
    if EVAL_SPLIT == 'calibrated_24':
        # Balanced 24-task benchmark (16 sound dev + 8 sound rich holdout) spanning easy, discriminating, and hard tasks
        calibrated_ids = (
            # Dev (16): 2 always-solved + 10 discriminating (incl. requests & httpx) + 4 hard
            'fastapi_14301', 'fastapi_14372',
            'fastapi_13537', 'fastapi_14297', 'fastapi_14303', 'fastapi_14360', 'fastapi_14361',
            'fastapi_14430', 'fastapi_14459', 'requests_7427', 'requests_7505', 'httpx_3672',
            'fastapi_15588', 'fastapi_15661', 'fastapi_14962', 'fastapi_15280',
            # Rich holdout (8): 2 always-solved + 4 discriminating + 2 hard
            'rich_3006', 'rich_3894',
            'rich_2725', 'rich_3067', 'rich_3521', 'rich_3718',
            'rich_4070', 'rich_4075',
        )
        by_id = {t.instance_id: t for t in sound}
        return [by_id[tid] for tid in calibrated_ids if tid in by_id]
    # 'stratified_24': 16 sound dev (13 fastapi, 2 requests, 1 httpx) + 8 sound rich holdout
    fa = [t for t in dev_70 if t.repo == 'fastapi/fastapi'][:13]
    rq = [t for t in dev_70 if t.repo == 'psf/requests'][:2]
    hx = [t for t in dev_70 if t.repo == 'encode/httpx'][:1]
    ri = rich_44[:8]
    return fa + rq + hx + ri


def run_sync(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


if not IS_COMPETITION_RERUN:
    eval_tasks = select_eval_tasks(tasks)
    print(f'Selected {len(eval_tasks)} sound tasks for EVAL_SPLIT={EVAL_SPLIT!r}: '
          f'{dict(Counter(t.repo for t in eval_tasks))}')

    raw_cfg = yaml.safe_load((AGENT_DIR / 'eval_config.yaml').read_text(encoding='utf-8')) or {}
    section = raw_cfg.get('evaluation', raw_cfg)
    GRAPH_DIR = str(DATA_DIR / 'graphs')
    EMBEDDINGS_DIR = str(DATA_DIR / 'embeddings')

    def make_evaluator(model_reg, results_subdir: str) -> Evaluator:
        cfg = EvalConfig(
            tasks_path=TASKS_PATH,
            snapshots_dir=DATA_DIR / 'snapshots',
            results_dir=WORKING_DIR / results_subdir,
            submission_dir=AGENT_DIR,
            models=model_reg,
            sandbox='subprocess',
            timeout_seconds=int(section.get('timeout_seconds', TIMEOUT_SECONDS)),
            verification_timeout_seconds=300,
            max_time_minutes=float(section.get('max_time_minutes', MAX_TIME_MINUTES)),
            max_tool_calls=int(section.get('max_tool_calls', MAX_TOOL_CALLS)),
            max_turns=int(section.get('max_turns', MAX_TURNS)),
            limits=limits,
            generation_constraints=gen_constraints,
            adapter_manifest=adapters,
            context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
            events_compaction_config=EventsCompactionConfig(
                compaction_interval=5,
                overlap_size=2,
                token_threshold=14336,
                event_retention_size=5,
            ),
            graph_dir=GRAPH_DIR,
            embeddings_dir=EMBEDDINGS_DIR,
            wheels_dir=DATA_DIR / 'wheels',
            verbose=False,
        )
        return Evaluator(cfg)

    # Background 4-GPU telemetry sampler
    telemetry_rows = []
    stop_telemetry = threading.Event()
    t_eval_start = time.time()

    def _poll_gpus():
        while not stop_telemetry.is_set():
            try:
                out = subprocess.run(
                    [
                        'nvidia-smi',
                        '--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw',
                        '--format=csv,noheader,nounits',
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                ).stdout
                ts = round(time.time() - t_eval_start, 1)
                for line in out.strip().splitlines():
                    parts = [p.strip() for p in line.split(',')]
                    if len(parts) == 5:
                        telemetry_rows.append({
                            't_s': ts,
                            'gpu': int(parts[0]),
                            'util_pct': float(parts[1]),
                            'mem_used_mib': float(parts[2]),
                            'mem_total_mib': float(parts[3]),
                            'power_w': float(parts[4]) if parts[4] != '[N/A]' else 0.0,
                        })
            except Exception:
                pass
            stop_telemetry.wait(15.0)

    mon_thread = threading.Thread(target=_poll_gpus, daemon=True)
    mon_thread.start()

    rows = []
    results_csv = WORKING_DIR / 'dev_results.csv'

    async def _run_concurrent():
        lock = asyncio.Lock()
        total = len(eval_tasks)

        async def _eval_one(ev: Evaluator, sem: asyncio.Semaphore, idx: int, task):
            async with sem:
                res = await ev.evaluate_task(task=task, task_index=idx, total_tasks=total)
                patch = (res.agent_patch or '').strip()
                row = {
                    'id': task.instance_id,
                    'repo': task.repo,
                    'split': 'rich_holdout' if task.repo == 'Textualize/rich' else 'dev',
                    'resolved': bool(res.resolved),
                    'patch_chars': len(patch),
                    'tool_calls': res.tool_calls,
                    'duration_s': round(res.duration_seconds, 1),
                    'test_exit_code': res.test_exit_code,
                    'error': str(getattr(res, 'error', '') or '')[:300],
                }
                async with lock:
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(results_csv, index=False)
                    print(
                        f"[{len(rows)}/{total}] {row['id']:>18} ({row['split']:>12}) "
                        f"resolved={str(row['resolved']):>5} patch={row['patch_chars']:>5} "
                        f"calls={row['tool_calls']:>2} {row['duration_s']:>5}s "
                        f"err={row['error'][:60]}",
                        flush=True,
                    )

        if len(model_registries) == 1:
            ev = make_evaluator(model_registries[0], 'results')
            sem = asyncio.Semaphore(EVAL_CONCURRENCY)
            print(f'Running {total} tasks concurrently (EVAL_CONCURRENCY={EVAL_CONCURRENCY}, tp=4)...', flush=True)
            await asyncio.gather(*(_eval_one(ev, sem, i, t) for i, t in enumerate(eval_tasks, 1)))
        else:
            evaluators = [make_evaluator(reg, f'results_gpu{g}') for g, reg in enumerate(model_registries)]
            sems = [asyncio.Semaphore(CONCURRENCY_PER_GPU) for _ in evaluators]
            print(f'Running {total} tasks across {len(evaluators)}x tp=1 GPU replicas '
                  f'(CONCURRENCY_PER_GPU={CONCURRENCY_PER_GPU})...', flush=True)
            await asyncio.gather(*(
                _eval_one(evaluators[(i - 1) % len(evaluators)], sems[(i - 1) % len(evaluators)], i, t)
                for i, t in enumerate(eval_tasks, 1)
            ))

    try:
        run_sync(_run_concurrent())
    finally:
        stop_telemetry.set()
        mon_thread.join(timeout=5)
        for srv in server_instances:
            try:
                srv.stop()
            except Exception:
                pass

    wall_total_s = time.time() - t_eval_start
    df = pd.DataFrame(rows)
    df.to_csv(results_csv, index=False)

    print('\n=== SPLIT BREAKDOWN ===')
    print(df.groupby('split')['resolved'].agg(['count', 'sum', 'mean']).to_string())
    print('\n=== REPO BREAKDOWN ===')
    print(df.groupby('repo')['resolved'].agg(['count', 'sum', 'mean']).to_string())

    n_empty = int((df['patch_chars'] == 0).sum())
    n_ctx_err = int(df['error'].str.contains('ContextWindowExceededError', na=False).sum())
    mean_s = df['duration_s'].mean()
    p95_s = df['duration_s'].quantile(0.95)
    proj_120_h = (wall_total_s / len(df)) * 120 / 3600.0
    print(f"\nOverall resolution: {df['resolved'].sum()}/{len(df)} ({df['resolved'].mean():.3f})")
    print(f'Empty patches: {n_empty}/{len(df)} | ContextWindowExceededError: {n_ctx_err}')
    print(f'Per-task duration: mean={mean_s:.1f}s, p95={p95_s:.1f}s | Wall total: {wall_total_s/60:.1f}m '
          f'| Projected 120 tasks at this concurrency: {proj_120_h:.2f}h')

    if telemetry_rows:
        tdf = pd.DataFrame(telemetry_rows)
        tdf.to_csv(WORKING_DIR / 'gpu_telemetry.csv', index=False)
        print('\n=== 4-GPU TELEMETRY ===')
        print(tdf.groupby('gpu').agg(
            samples=('util_pct', 'count'),
            mean_util_pct=('util_pct', 'mean'),
            max_util_pct=('util_pct', 'max'),
            peak_vram_mib=('mem_used_mib', 'max'),
            mean_power_w=('power_w', 'mean'),
        ).round(1).to_string())
else:
    print('Competition rerun detected: skipping local evaluation.')
```

## 5. Package & validate `submission.zip`

```python
import zipfile
from adk_submission import validate_directory
from swegemma.config import ALLOWED_SUBMISSION_EXTENSIONS, MAX_SUBMISSION_SIZE_BYTES

for dirpath, dirnames, filenames in os.walk(AGENT_DIR, followlinks=False):
    parent = Path(dirpath)
    for name in (*dirnames, *filenames):
        assert not (parent / name).is_symlink(), f'Symlinks disallowed: {name}'
validate_directory(AGENT_DIR, limits=limits)

zip_path = WORKING_DIR / 'submission.zip'
with zipfile.ZipFile(zip_path, 'w') as zf:
    for p in sorted(AGENT_DIR.rglob('*')):
        if p.is_file():
            rel = p.relative_to(AGENT_DIR).as_posix()
            info = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, p.read_bytes())

with zipfile.ZipFile(zip_path, 'r') as zf:
    assert zf.testzip() is None
    infos = zf.infolist()
    total_size = sum(i.file_size for i in infos)
    assert total_size <= MAX_SUBMISSION_SIZE_BYTES, f'Archive exceeds 3 GiB: {total_size}'
    for info in infos:
        if not info.is_dir():
            assert Path(info.filename).suffix.lower() in ALLOWED_SUBMISSION_EXTENSIONS

print(f'Created {zip_path} ({zip_path.stat().st_size} bytes)')
with zipfile.ZipFile(zip_path) as zf:
    print('Manifest:', [i.filename for i in zf.infolist() if not i.is_dir()])
```
