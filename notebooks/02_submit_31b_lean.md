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

# Gemma 4 31B Time-Budgeted Repair Submission

Packages a 31B repair agent with bounded repository search, test and audit tools into `/kaggle/working/submission.zip`.
Sync with `.venv/bin/python -m jupytext --sync notebooks/02_submit_31b_lean.md`.

## 1. Define the 31B repair agent

```python
import hashlib
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import yaml

WORKING_DIR = Path('/kaggle/working')
WORKING_DIR.mkdir(parents=True, exist_ok=True)
AGENT_DIR = WORKING_DIR / 'submission_bundle'
ZIP_PATH = WORKING_DIR / 'submission.zip'

MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'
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

if AGENT_DIR.exists():
    shutil.rmtree(AGENT_DIR)
for rel, content in PAYLOAD.items():
    dest = AGENT_DIR / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding='utf-8', newline='\n')

print(f'Wrote {len(PAYLOAD)} files to {AGENT_DIR} ({len(SYSTEM_PROMPT)} chars in prompts/system.md)')
```

## 2. Structural & Official Wheelhouse Validation

```python
ALLOWED_MODELS = frozenset({
    'gemma-4-31b-it-qat-w4a16-ct',
    'gemma-4-12b-it-qat-w4a16-ct',
    'gemma-4-e4b-it-qat-w4a16-ct',
    'gemma-4-e2b-it-qat-w4a16-ct',
})
ALLOWED_EXTS = frozenset({'.yaml', '.yml', '.md', '.txt', '.py', '.json', '.safetensors'})


class IncludeLoader(yaml.SafeLoader):
    pass


def _include_constructor(loader, node):
    rel = loader.construct_scalar(node)
    target = (Path(loader.name).parent / rel).resolve()
    assert target.is_relative_to(AGENT_DIR.resolve()), f'Path traversal in !include: {rel}'
    assert target.is_file(), f'Missing !include target: {rel}'
    with target.open(encoding='utf-8') as include_file:
        if target.suffix in ('.md', '.txt'):
            return include_file.read()
        return yaml.load(include_file, Loader=IncludeLoader)


IncludeLoader.add_constructor('!include', _include_constructor)

# 1. Static & semantic checks
assert (AGENT_DIR / 'agent.yaml').is_file(), 'Missing root agent.yaml'
for p in AGENT_DIR.rglob('*'):
    assert not p.is_symlink(), f'Symlink disallowed: {p}'
    if p.is_file():
        assert p.suffix.lower() in ALLOWED_EXTS, f'Disallowed extension: {p}'

with (AGENT_DIR / 'agent.yaml').open(encoding='utf-8') as agent_file:
    agent_cfg = yaml.load(agent_file, Loader=IncludeLoader)
eval_cfg = yaml.safe_load((AGENT_DIR / 'eval_config.yaml').read_text(encoding='utf-8'))['evaluation']
sampling_cfg = agent_cfg['generate_content_config']

assert agent_cfg['model'] in ALLOWED_MODELS, f"Unsupported model: {agent_cfg['model']}"
repair_tools = {tool for tool in agent_cfg['tools'] if isinstance(tool, str)}
assert repair_tools == {
    'run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch'
}
assert agent_cfg['skills'] == ['skills/repo-intel']
script_name = 'skills/repo-intel/scripts/repo_intel.py'
compile(PAYLOAD[script_name], script_name, 'exec')
assert eval_cfg == {
    'timeout_seconds': TIMEOUT_SECONDS, 'max_tool_calls': MAX_TOOL_CALLS,
    'max_time_minutes': MAX_TIME_MINUTES, 'max_turns': MAX_TURNS,
}
assert sampling_cfg['max_output_tokens'] == 4096
assert sampling_cfg['thinking_config']['include_thoughts'] is True, 'include_thoughts must be True'

# Ensure ADK state interpolation only sees {problem_description} and {hints?}
brace_tokens = set(re.findall(r'\{[^}]+\}', SYSTEM_PROMPT))
assert brace_tokens == {'{problem_description}', '{hints?}'}, brace_tokens

total_bytes = sum(p.stat().st_size for p in AGENT_DIR.rglob('*') if p.is_file())
assert total_bytes < 3 * 1024**3, f'Bundle exceeds 3 GiB: {total_bytes}'
print(f'Static checks PASS: model={agent_cfg["model"]}, tools={len(agent_cfg["tools"])}, bytes={total_bytes}')

# Check under the same declarative compiler used by the evaluator.
wheel = next(Path('/kaggle/input').rglob('adk_submission-*.whl'))
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', str(wheel)], check=True)
from adk_submission import ModelRegistry, SubmissionLimits, compile_submission, validate_directory
from adk_submission.discovery import discover_declared_models

limits = SubmissionLimits(allowed_file_extensions=ALLOWED_EXTS, adapter_extensions=frozenset({'.safetensors'}))
validate_directory(AGENT_DIR, limits=limits)
assert discover_declared_models(AGENT_DIR) == {agent_cfg['model']}
print('Official directory and model checks passed.')

if not IS_COMPETITION_RERUN:
    from tempfile import TemporaryDirectory

    from google.adk.code_executors.base_code_executor import BaseCodeExecutor
    from google.adk.code_executors.code_execution_utils import CodeExecutionResult
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    class SmokeExecutor(BaseCodeExecutor):
        workspace: Path

        def execute_code(self, invocation_context, code_execution_input):
            wrapper = self.workspace / '.skill_smoke.py'
            wrapper.write_text(code_execution_input.code, encoding='utf-8')
            result = subprocess.run(
                [sys.executable, str(wrapper)], cwd=self.workspace,
                capture_output=True, text=True, timeout=10, check=True,
            )
            return CodeExecutionResult(stdout=result.stdout, stderr=result.stderr, output_files=[])

    class SmokeModel(BaseLlm):
        async def generate_content_async(self, llm_request, stream=False):
            assert 'Demo issue for compiler validation.' in llm_request.config.system_instruction
            responses = {
                part.function_response.name: part.function_response.response
                for content in llm_request.contents
                for part in content.parts or []
                if part.function_response is not None
            }
            if 'submit_patch' in responses:
                part = types.Part.from_text(text='Done.')
            elif 'run_skill_script' in responses:
                assert 'math_demo.py:1' in str(responses['run_skill_script']), responses
                part = types.Part.from_function_call(name='submit_patch', args={})
            else:
                part = types.Part.from_function_call(name='run_skill_script', args={
                    'skill_name': 'repo-intel',
                    'file_path': 'scripts/repo_intel.py',
                    'args': ['locate', 'increment'],
                })
            yield LlmResponse(content=types.Content(role='model', parts=[part]))

    async def smoke_skill(workspace):
        (workspace / 'math_demo.py').write_text('def increment(x):\n    return x + 1\n', encoding='utf-8')
        subprocess.run(['git', 'init', '-q', str(workspace)], check=True)
        subprocess.run(['git', '-C', str(workspace), 'add', 'math_demo.py'], check=True)
        submitted = []

        def submit_patch():
            submitted.append(True)
            return {'status': 'ok'}

        def unused_tool():
            raise AssertionError('Unexpected tool call in smoke run')

        models = ModelRegistry()
        models.register(MODEL_NAME, SmokeModel(model=MODEL_NAME))
        tools = dict.fromkeys(repair_tools, unused_tool)
        tools['submit_patch'] = submit_patch
        agent = compile_submission(
            AGENT_DIR, tools, models, limits=limits,
            code_executor=SmokeExecutor(workspace=workspace), script_timeout=TIMEOUT_SECONDS,
        )
        runner = InMemoryRunner(agent=agent, app_name='repair_smoke')
        try:
            session = await runner.session_service.create_session(
                app_name=runner.app_name, user_id='smoke',
                state={'problem_description': 'Demo issue for compiler validation.'},
            )
            message = types.Content(role='user', parts=[types.Part.from_text(text='Run smoke test.')])
            async for _ in runner.run_async(user_id='smoke', session_id=session.id, new_message=message):
                pass
            assert submitted == [True], submitted
        finally:
            await runner.close()

    with TemporaryDirectory() as smoke_workspace:
        await smoke_skill(Path(smoke_workspace))
    print('Compiled agent ran the repository skill and reached submit_patch.')
```

## 3. Package Deterministic `submission.zip`

```python
with zipfile.ZipFile(ZIP_PATH, 'w') as zf:
    for p in sorted(AGENT_DIR.rglob('*')):
        if p.is_file():
            rel = p.relative_to(AGENT_DIR).as_posix()
            info = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, p.read_bytes())

with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    assert zf.testzip() is None, 'Corrupt ZIP!'
    names = zf.namelist()
    assert names == sorted(PAYLOAD), names
    for name in names:
        assert zf.read(name) == PAYLOAD[name].encode('utf-8'), name

sha = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
print(f'Created {ZIP_PATH} ({ZIP_PATH.stat().st_size} bytes) | SHA-256: {sha}')
print('Manifest:', names)
```
