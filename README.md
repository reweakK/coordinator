# Implementation Coordinator

A Windows command-line tool that runs a coding agent and an independent reviewer against a separate Git copy of a project. The coder keeps its session across revisions. Each reviewer starts fresh and checks a specific commit.

You or a supervising agent decide which changes to integrate. Coordinator reports the approved commit and leaves the original working tree alone. You can also pause a task, answer a question, or grant more review rounds.

## Try it locally

You need Windows, Python 3.12 or later and Git. The program has no third-party Python runtime dependencies. From the repository root in PowerShell, check the CLI without starting an agent.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m coordinator --help
```

If Windows opens the Microsoft Store, use the Python launcher (`py -3`) in place of `python`. For an editable installation in an active virtual environment, run `python -m pip install -e .` instead. This also installs the `coordinator` command.

## Before running a task

- Start with a Git project that has at least one commit. Coordinator uses the committed version. Keep uncommitted changes separate.
- Make Git available on `PATH` or set `COORDINATOR_GIT` to its executable. Coordinator also checks common Git for Windows and GitHub Desktop installation paths.
- Install and authenticate the agent CLIs you plan to use. Choose Codex (`codex` or `COORDINATOR_CODEX`) or Google Antigravity (`agy` or `COORDINATOR_AGY`) for each role.
- Test each new CLI version on a disposable Git project before using it on real work. Check that the original files stay unchanged and that you can stop a task.

**Keep task data private.** Agent CLIs may send prompts and project content to their providers. Task files can include absolute paths, Git history, session IDs, prompts, diffs and raw command output. Keep role settings, task directories and status notes outside any repository you publish. Review logs before sharing them.

## Configuration (`roles.json`)

Copy [examples/roles.example.json](examples/roles.example.json) to a private `roles.json` file. Replace the placeholder model names with models available to your CLIs. You can set either `model` or `effort` to `null` to use the CLI default.

```json
{
  "coder": {
    "harness": "codex",
    "model": "CODER_MODEL",
    "effort": "low"
  },
  "reviewer": {
    "harness": "antigravity",
    "model": "REVIEWER_MODEL",
    "effort": "medium"
  },
  "review_limit": 5,
  "status_path": "csv-progress.md",
  "invocation_timeout": null
}
```

- Choose `codex` or `antigravity` independently for each role. You can use the same CLI for both.
- **Antigravity effort** accepts native `agy` values: `none`, `low`, `medium`, `high`, `xhigh`, `max`. Unsupported values are rejected before starting work.
- **Codex effort** passes `-c model_reasoning_effort="<effort>"` using Codex's native vocabulary.
- `review_limit` defaults to `5`.
- `status_path` is an optional Markdown display outside the original project and task. Before updating or clearing a nonempty file, Coordinator checks for the `<!-- coordinator-status -->` header. If another note replaces the display, Coordinator warns and leaves that note untouched.
- `invocation_timeout` limits each agent invocation in seconds. Set it to `null` to disable timeouts.

## Usage

All commands print one machine-readable JSON object to **stdout** and concise diagnostics to **stderr**.

### 1. Start a delegated task

```powershell
python -m coordinator start `
  --project C:\path\to\orders `
  --spec C:\path\to\export-spec.md `
  --task C:\path\to\tasks\csv `
  --settings C:\path\to\roles.json
```

Use `--review-limit 5`, `--status-path C:\notes\csv-progress.md` or `--timeout 300` to override the corresponding settings.

### 2. Inspect a running or handed-off task

```powershell
python -m coordinator inspect --task C:\path\to\tasks\csv
```

### 3. Stop an active run (from a separate terminal)

```powershell
python -m coordinator stop --task C:\path\to\tasks\csv
```

Distinguishes `stop_confirmed`, `already_finished`, `no_active_run`, and `stop_requested_unconfirmed`. When confirmed, the active Windows Job Object (CLI and child test processes) is verified empty and the task is preserved.

### 4. Continue after escalation, limit exhaustion, stop, failure, or timeout

- **After Coder or Reviewer escalation** (clarification required; does not add free review rounds):

  ```powershell
  python -m coordinator continue --task C:\path\to\tasks\csv --instructions C:\path\to\clarification.md
  ```

- **Grant additional review rounds** (for exhausted budget, or combined with clarification when budget is 0):

  ```powershell
  python -m coordinator continue --task C:\path\to\tasks\csv --extra-reviews 2
  ```

- **After confirmed stop, timeout, or failure** (automatically restores `workspace/` cleanly to the latest completed submission, or pinned base if none exists, before resuming the coder):

  ```powershell
  python -m coordinator continue --task C:\path\to\tasks\csv
  ```

- **After uncertain termination** (only after manually verifying no orphan process remains):

  ```powershell
  python -m coordinator continue --task C:\path\to\tasks\csv --confirm-terminated
  ```

- **Supervisory reopening of an approved task** (only for substantial concerns after the supervisor's review):

  ```powershell
  python -m coordinator continue --task C:\path\to\tasks\csv --reopen --instructions C:\path\to\objection.md
  ```

### 5. Integrate manually and explicitly accept

The supervisor evaluates the approved submission (for example with the `diff_command` printed in the handoff JSON), integrates it into the original project as **one squashed commit**, verifies the combined project, writes an integration note (see [examples/integration-note.example.md](examples/integration-note.example.md)), and runs:

```powershell
python -m coordinator accept `
  --task C:\path\to\tasks\csv `
  --submission "EXACT_40_CHAR_APPROVED_COMMIT_SHA" `
  --note C:\path\to\integration-note.md
```

Only after `specification.md` and `final-evaluation.md` are written and read back cleanly does `accept` delete temporary task subdirectories (`records/`, `internal/`, `workspace/`, `review/`, `scratch/`) and clear the dedicated status note.

Cleanup stops at the first error. If a file is locked, close it and repeat the same `accept` command to finish cleanup. Integration has already happened. If the task state is missing, inspect the reported leftovers manually.

## Task Directory Layout

During an active task, disjoint sibling directories map directly to role write boundaries:

```text
tasks/<task-name>/
  records/
    specification.md    Immutable copy of the agreed specification (read-only to agents)
    discussion.md       Chronological public exchanges + supervisor clarifications (read-only)
    diff.patch          Latest incremental diff for the current review (read-only)
  internal/
    state.json          Authoritative coordination record (write-denied to agents)
    git/                Authoritative independent Git store (write-denied to agents)
    run/                Per-invocation stdout/stderr/settings/stop flags (write-denied to agents)
  workspace/            Coder's writable working files (no `.git` directory inside)
  review/               Temporary fresh detached read-only Git checkout for the current review
  scratch/              Disposable per-invocation cwd, TEMP/TMP, and Python pycache dir
```

After explicit acceptance, only `specification.md` and `final-evaluation.md` remain in `tasks/<task-name>/`.

## Standing Instructions

Standing role instructions live in [src/coordinator/prompts.py](src/coordinator/prompts.py) (`CODER_STANDING_INSTRUCTIONS` and `REVIEWER_STANDING_INSTRUCTIONS`). Both roles must write a nonblank report and finish with one exact token alone on the final line (plain or single-paired `**TOKEN**`):

- **Coder:** `SUBMIT` or `ESCALATE`
- **Reviewer:** `APPROVE`, `REQUEST_CHANGES`, or `ESCALATE`

## Supported Harnesses and Known Limitations

- **Codex (`codex`):** Launches non-interactively with `--no-daemon exec --ignore-user-config --ignore-rules -s workspace-write -c approval_policy="never" -c windows.sandbox="mxc"`, prompt on stdin (`-`), `--add-dir <workspace>` for Coder, `--ephemeral` for Reviewer, and explicit `resume <thread_id> -` for Coder continuity. Requires `turn.started`, unique current-turn `final_answer` matching `-o`, and terminal `turn.completed`.
- **Google Antigravity (`antigravity`):** Launches non-interactively with `--no-server --sandbox --disable-slash-commands --output-format stream-json` and per-invocation `--settings` enabling `enableTerminalSandbox`, `proceed-in-sandbox`, `allowNonWorkspaceAccess: false`, and explicit sibling directory `allow`/`deny` rules (including strictly read-only access to the resolved Git installation root when available). Every prompt is written to read-only `records/current_input.md` with a single-line `--print` directive (safe under Windows `.cmd` wrappers and argv length limits) and deleted immediately when the turn finishes. Requires terminal `event == "result"` with `status == "SUCCESS"`.
  - *Windows note for Git inside Antigravity:* On machines where Git is only bundled inside `%LOCALAPPDATA%\GitHubDesktop\...` (without standard Git for Windows in `C:\Program Files\Git`), Windows AppContainer ACLs can deny executing `.exe` binaries outside `C:\Program Files`. If an Antigravity reviewer still reports `Access is denied` when running `git`, either install standard Git for Windows into `C:\Program Files\Git` (which inherits Windows `ALL APPLICATION PACKAGES` read-and-execute permissions and is preferred automatically by `find_git_executable`) or use `codex` as the reviewer when Git history inspection is required.
- **Mistral Vibe** is disabled for unattended work on Windows. In tests with Vibe 3.1.4, child processes could still write to protected files.
- **Links** — Coordinator refuses tracked symbolic links and stops if it encounters symbolic links or Windows junctions when saving, reviewing, restoring or deleting a task tree. Keep linked dependencies out of the task folders.
- **Other limits:** Windows-only (relies on Windows Job Objects and Win32 process checks; fails clearly on non-Windows platforms); does not isolate external network databases/services; remote server-side cancellation after local process termination is outside scope.

## Running automated tests

From the repository root in PowerShell, run the offline suite.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m unittest discover -v -s tests
```

These tests use temporary Git repositories and local stand-ins for the agent CLIs. One optional replay test skips unless `COORDINATOR_TEST_CAPTURES` points to a compatible private set of CLI recordings. No recordings are distributed with this project.
