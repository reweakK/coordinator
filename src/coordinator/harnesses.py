"""Harness integrations for Codex, Google Antigravity (`agy`), and Mistral Vibe (`vibe`).

This module owns CLI argument translation, sandbox/permission configuration,
environment hygiene, and Step 1 of response reading (proving native completion
and extracting the current-turn final answer and session identity).

Step 2 (strict final-line decision parsing) lives in `decision.py`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .proc import ProcessResult, run_bounded_process
from .state import RoleConfig, atomic_write_text

SUPPORTED_HARNESSES = frozenset({"codex", "antigravity", "vibe"})
AGY_EFFORT_LEVELS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:/-]+$")

_STRIPPED_ENV_KEYS = frozenset(
    {
        "CODEX_THREAD_ID",
        "CODEX_SESSION_ID",
        "AGY_CONVERSATION_ID",
        "AGY_SESSION_ID",
        "VIBE_SESSION_ID",
        "VIBE_CWD",
    }
)


class HarnessError(RuntimeError):
    """Raised on invalid role settings, missing executables, or unsafe harness configuration."""


@dataclass(frozen=True)
class InvocationRequest:
    role: str  # "CODER" | "REVIEWER"
    config: RoleConfig
    prompt: str
    cwd: Path  # Always task scratch directory
    records_dir: Path
    internal_dir: Path
    original_project: Path
    invocation_dir: Path
    stop_flag: Path
    workspace_dir: Path | None = None  # CODER only
    review_dir: Path | None = None  # REVIEWER only
    session_id: str | None = None  # Explicit resume ID for CODER only
    prior_coder_turns: int = 0
    timeout_seconds: int | None = None
    git_bin_dir: Path | None = None


@dataclass(frozen=True)
class InvocationResult:
    completed: bool
    final_text: str | None = None
    session_id: str | None = None
    exit_code: int | None = None
    interrupted: bool = False
    timed_out: bool = False
    termination_confirmed: bool = True
    effective_settings: dict[str, Any] = field(default_factory=dict)
    diagnostics: str = ""


@dataclass(frozen=True)
class ParsedNativeOutput:
    final_text: str
    session_id: str | None
    effective_settings: dict[str, Any] = field(default_factory=dict)


def find_harness_executable(harness: str) -> Path:
    """Resolve the installed CLI binary for `harness` without silent fallback."""
    env_map = {
        "codex": ("COORDINATOR_CODEX", "codex"),
        "antigravity": ("COORDINATOR_AGY", "agy"),
        "vibe": ("COORDINATOR_VIBE", "vibe"),
    }
    if harness not in env_map:
        raise HarnessError(f"Unknown harness: {harness!r}")

    env_var, binary_name = env_map[harness]
    override = os.environ.get(env_var)
    if override:
        candidate = Path(override)
        if candidate.is_file():
            return candidate
        raise HarnessError(f"{env_var} points to a missing executable: {candidate}")

    found = shutil.which(binary_name)
    if found:
        return Path(found)
    raise HarnessError(
        f"Executable for harness {harness!r} (`{binary_name}`) was not found on PATH. "
        f"Install `{binary_name}` or set {env_var} to its full path."
    )


def validate_role_config(
    role: str,
    config: RoleConfig,
    *,
    check_executable: bool = True,
) -> None:
    """Validate harness selection, native settings vocabulary, safety, and binary availability."""
    if config.harness not in SUPPORTED_HARNESSES:
        supported = ", ".join(sorted(SUPPORTED_HARNESSES))
        raise HarnessError(
            f"Unsupported harness {config.harness!r} for {role}. Supported: {supported}."
        )

    if config.model is not None and not _SAFE_TOKEN_RE.match(config.model):
        raise HarnessError(
            f"Invalid model identifier {config.model!r} for {role} ({config.harness})."
        )

    if config.harness == "antigravity":
        if config.effort is not None and config.effort not in AGY_EFFORT_LEVELS:
            allowed = ", ".join(sorted(AGY_EFFORT_LEVELS))
            raise HarnessError(
                f"Unsupported effort {config.effort!r} for Antigravity ({role}). "
                f"Supported native values: {allowed}."
            )
    elif config.harness == "codex":
        if config.effort is not None and not _SAFE_TOKEN_RE.match(config.effort):
            raise HarnessError(
                f"Unsupported effort {config.effort!r} for Codex ({role}): "
                "must be a single native Codex reasoning effort token (e.g. low, medium, high)."
            )
    elif config.harness == "vibe":
        if config.effort is not None and not _SAFE_TOKEN_RE.match(config.effort):
            raise HarnessError(
                f"Unsupported thinking level {config.effort!r} for Vibe ({role})."
            )
        # Refuse unattended Mistral Vibe execution until OS-level child-process
        # write containment is available on Windows (G1/G4/G8).
        raise HarnessError(
            f"Mistral Vibe is currently disabled for unattended {role} execution: "
            "Vibe 3.1.4 checks paths in command arguments (`outside_workdir = \"deny\"`) "
            "but does not enforce OS-level filesystem write containment for child/test "
            "processes on Windows (required by G1/G4/G8). "
            "Use `codex` or `antigravity` for unattended tasks."
        )

    if check_executable:
        find_harness_executable(config.harness)


def _build_child_env(request: InvocationRequest) -> dict[str, str]:
    """Build a sanitized child environment scoped strictly to this invocation."""
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if upper in _STRIPPED_ENV_KEYS or upper.startswith("GIT_"):
            continue
        env[key] = value

    scratch_str = str(request.cwd.resolve())
    env["TEMP"] = scratch_str
    env["TMP"] = scratch_str
    env["TMPDIR"] = scratch_str
    # Redirect Python bytecode caches into disposable scratch so running Python
    # tests against read-only `review/` never attempts to write `__pycache__/`
    # into the submitted source tree.
    env["PYTHONPYCACHEPREFIX"] = str((request.cwd / "__pycache__").resolve())

    # Remove only the coordinator's own `src` directory from PYTHONPATH so agent
    # processes do not inherit the coordinator package path while keeping any
    # unrelated user PYTHONPATH entries intact.
    coord_src = os.path.normcase(str(Path(__file__).resolve().parents[1]))
    raw_pypath = env.get("PYTHONPATH")
    if raw_pypath is not None:
        kept = [
            entry
            for entry in raw_pypath.split(os.pathsep)
            if entry and os.path.normcase(str(Path(entry).resolve(strict=False))) != coord_src
        ]
        if kept:
            env["PYTHONPATH"] = os.pathsep.join(kept)
        else:
            env.pop("PYTHONPATH", None)

    # Prepend the resolved Git executable directory to PATH so shells (including
    # PowerShell's `Get-Command git`) locate `git.exe` before scanning unrelated
    # or sandbox-blocked PATH directories such as WindowsApps.
    if request.git_bin_dir is not None:
        git_dir_str = str(request.git_bin_dir.resolve())
        current_path = env.get("PATH", "")
        parts = [p for p in current_path.split(os.pathsep) if p]
        filtered = [p for p in parts if os.path.normcase(p) != os.path.normcase(git_dir_str)]
        env["PATH"] = os.pathsep.join([git_dir_str, *filtered])

    # For reviewers, scope a single per-process safe.directory entry ONLY to the
    # pinned review checkout so sandboxed reviewer accounts can inspect Git history
    # without modifying global Git config or allowing `*`, and disable optional
    # index locks so read-only Git inspection never attempts writes inside `.git`.
    if request.role == "REVIEWER" and request.review_dir is not None:
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "safe.directory"
        env["GIT_CONFIG_VALUE_0"] = request.review_dir.resolve().as_posix()
        env["GIT_OPTIONAL_LOCKS"] = "0"

    return env


def _concise_stderr(proc_result: ProcessResult, limit: int = 800) -> str:
    raw = proc_result.read_stderr().strip()
    if not raw:
        return ""
    if len(raw) <= limit:
        return raw
    return raw[:limit] + " ...[truncated]"


# --- Codex CLI integration ---


def build_codex_command(
    exe: Path,
    request: InvocationRequest,
    *,
    last_message_path: Path,
) -> list[str]:
    """Construct a non-interactive, sandboxed `codex exec` / `codex exec resume` command."""
    cmd = [
        str(exe),
        "--no-daemon",
        "exec",
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--json",
        "--color",
        "never",
        "-C",
        str(request.cwd.resolve()),
        "-s",
        "workspace-write",
        "-c",
        'approval_policy="never"',
        "-c",
        'windows.sandbox="mxc"',
        "-c",
        "project_doc_max_bytes=0",
        "--disable",
        "apps",
        "--disable",
        "multi_agent",
        "-o",
        str(last_message_path.resolve()),
    ]
    if request.role == "CODER":
        if request.workspace_dir is None:
            raise HarnessError("CODER invocation requires workspace_dir.")
        cmd.extend(["--add-dir", str(request.workspace_dir.resolve())])
    else:
        cmd.append("--ephemeral")

    if request.config.model:
        cmd.extend(["-m", request.config.model])
    if request.config.effort:
        cmd.extend(["-c", f'model_reasoning_effort="{request.config.effort}"'])

    if request.session_id:
        cmd.extend(["resume", request.session_id, "-"])
    else:
        cmd.append("-")
    return cmd


def _parse_jsonl_events(stdout_text: str, label: str) -> list[dict[str, Any]]:
    lines = [line for line in stdout_text.splitlines() if line.strip()]
    if not lines:
        raise HarnessError(f"{label} produced no JSONL events on stdout.")
    events: list[dict[str, Any]] = []
    for idx, line in enumerate(lines, start=1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HarnessError(f"Malformed JSON on {label} stdout line {idx}: {exc}") from exc
        if not isinstance(obj, dict):
            raise HarnessError(f"Unexpected non-object JSON on {label} stdout line {idx}.")
        events.append(obj)
    return events


def parse_codex_output(
    stdout_text: str,
    *,
    last_message_path: Path | None = None,
    expected_session_id: str | None = None,
) -> ParsedNativeOutput:
    """Extract the verified current-turn final answer from Codex `--json` JSONL."""
    events = _parse_jsonl_events(stdout_text, "Codex")

    thread_ids = [
        e["thread_id"]
        for e in events
        if e.get("type") == "thread.started" and isinstance(e.get("thread_id"), str)
    ]
    if len(set(thread_ids)) > 1:
        raise HarnessError(f"Multiple distinct Codex thread IDs observed: {thread_ids}")
    session_id = thread_ids[0] if thread_ids else None

    if expected_session_id is not None and session_id != expected_session_id:
        raise HarnessError(
            f"Codex resumed session mismatch: expected {expected_session_id!r}, got {session_id!r}."
        )

    turn_start_indices = [i for i, e in enumerate(events) if e.get("type") == "turn.started"]
    if not turn_start_indices:
        raise HarnessError("Codex stream missing `turn.started` event.")

    if events[-1].get("type") != "turn.completed":
        raise HarnessError(
            f"Codex stream did not end with `turn.completed` (ended with {events[-1].get('type')!r})."
        )

    current_turn = events[turn_start_indices[-1] + 1 :]
    for e in current_turn:
        if e.get("type") in ("turn.failed", "error"):
            raise HarnessError(f"Codex reported failure event in current turn: {e}")

    finals: list[str] = []
    for e in current_turn:
        if e.get("type") != "item.completed":
            continue
        item = e.get("item")
        if (
            isinstance(item, dict)
            and item.get("type") == "agent_message"
            and item.get("phase") == "final_answer"
            and isinstance(item.get("text"), str)
        ):
            finals.append(item["text"])

    if len(finals) != 1:
        raise HarnessError(
            f"Expected exactly 1 Codex final_answer agent_message in current turn, found {len(finals)}."
        )

    final_text = finals[0]
    if last_message_path is not None and last_message_path.is_file():
        file_text = last_message_path.read_text(encoding="utf-8", errors="replace")
        if file_text.strip() != final_text.strip():
            raise HarnessError(
                "Codex `-o` last-message file disagrees with `final_answer` event text."
            )

    effective: dict[str, Any] = {}
    for e in events:
        if e.get("type") == "turn_context" and isinstance(e.get("payload"), dict):
            payload = e["payload"]
            for key in ("model", "effort", "sandbox_policy", "approval_policy", "cwd"):
                if key in payload:
                    effective[key] = payload[key]
    if session_id:
        effective["thread_id"] = session_id

    return ParsedNativeOutput(
        final_text=final_text,
        session_id=session_id,
        effective_settings=effective,
    )


# --- Google Antigravity (`agy`) CLI integration ---


def _resolve_git_install_root(git_bin_dir: Path) -> Path:
    """Return the Git installation root holding `cmd/`, `usr/`, `etc/`, and DLLs.

    On Windows, `git.exe` under `<git-root>/cmd` invokes helpers in `<git-root>/ucrt64`
    or `<git-root>/mingw64` and reads `<git-root>/etc` and `<git-root>/usr`. Scoping
    read-only sandbox access to `<git-root>` (never its parent) lets bundled installs
    like GitHub Desktop's Git be mounted read-only without broadening access.
    """
    resolved = git_bin_dir.resolve()
    name = resolved.name.lower()
    parent = resolved.parent
    if name in ("cmd", "bin") and (
        (parent / "ucrt64").is_dir()
        or (parent / "mingw64").is_dir()
        or (parent / "mingw32").is_dir()
    ):
        return parent
    if (
        name == "bin"
        and parent.name.lower() in ("mingw64", "mingw32", "ucrt64")
        and (parent.parent / "cmd").is_dir()
    ):
        return parent.parent
    return resolved


def _paths_overlap(a: Path, b: Path) -> bool:
    ra = a.resolve(strict=False)
    rb = b.resolve(strict=False)
    for x, y in ((ra, rb), (rb, ra)):
        try:
            x.relative_to(y)
            return True
        except ValueError:
            pass
    return False


def build_antigravity_settings(request: InvocationRequest) -> dict[str, Any]:
    """Build per-invocation `--settings` JSON enforcing OS terminal sandbox & path rules."""
    scratch_abs = str(request.cwd.resolve())
    records_abs = str(request.records_dir.resolve())
    internal_abs = str(request.internal_dir.resolve())
    original_abs = str(request.original_project.resolve())

    allow = [
        f"write_file({scratch_abs})",
        f"read_file({records_abs})",
    ]
    deny = [
        f"write_file({original_abs})",
        f"write_file({records_abs})",
        f"write_file({internal_abs})",
        "read_url(*)",
        "execute_url(*)",
        "mcp(*)",
    ]

    if request.git_bin_dir is not None:
        git_root = _resolve_git_install_root(request.git_bin_dir)
        # Never accidentally grant read access to protected project or internal dirs.
        if not _paths_overlap(git_root, request.original_project) and not _paths_overlap(
            git_root, request.internal_dir
        ):
            allow.append(f"read_file({git_root})")
            deny.append(f"write_file({git_root})")

    if request.role == "CODER":
        if request.workspace_dir is None:
            raise HarnessError("CODER invocation requires workspace_dir.")
        ws_abs = str(request.workspace_dir.resolve())
        allow.append(f"write_file({ws_abs})")
        review_sibling = str((request.workspace_dir.parent / "review").resolve())
        deny.append(f"write_file({review_sibling})")
    else:
        if request.review_dir is None:
            raise HarnessError("REVIEWER invocation requires review_dir.")
        review_abs = str(request.review_dir.resolve())
        allow.append(f"read_file({review_abs})")
        deny.append(f"write_file({review_abs})")
        ws_sibling = str((request.review_dir.parent / "workspace").resolve())
        deny.append(f"write_file({ws_sibling})")

    return {
        "agentMode": "",
        "enableTerminalSandbox": True,
        "toolPermission": "proceed-in-sandbox",
        "allowNonWorkspaceAccess": False,
        "permissions": {
            "allow": allow,
            "deny": deny,
        },
    }


def build_antigravity_command(
    exe: Path,
    request: InvocationRequest,
    *,
    settings_path: Path,
    prompt_file: Path | None = None,
) -> list[str]:
    """Construct a sandboxed non-interactive `agy` command.

    Always writes the full multiline prompt to a read-only file in `records/` and
    passes a single-line `--print` directive. Passing multiline text directly on
    the command line breaks on Windows whenever `agy` is invoked via a `.cmd`
    wrapper (which silently truncates arguments at the first newline) and risks
    hitting Windows command-line length limits.
    """
    input_file = (prompt_file or (request.records_dir / "current_input.md")).resolve()
    atomic_write_text(input_file, request.prompt)
    prompt_arg = (
        f"Read and follow the complete instructions and context in {input_file}. "
        "Respect every boundary stated there and end your final answer with the required "
        "decision token alone on the last line."
    )

    cmd = [
        str(exe),
        "--no-server",
        "--sandbox",
        "--disable-slash-commands",
        "--output-format",
        "stream-json",
        "--print-timeout",
        "0s",
        "--settings",
        str(settings_path.resolve()),
    ]
    if request.role == "CODER":
        if request.workspace_dir is None:
            raise HarnessError("CODER invocation requires workspace_dir.")
        cmd.extend(["--add-dir", str(request.workspace_dir.resolve())])
    if request.config.model:
        cmd.extend(["--model", request.config.model])
    if request.config.effort:
        cmd.extend(["--effort", request.config.effort])
    if request.session_id:
        cmd.extend(["--conversation", request.session_id])
    cmd.extend(["--print", prompt_arg])
    return cmd


def parse_antigravity_output(
    stdout_text: str,
    *,
    expected_session_id: str | None = None,
) -> ParsedNativeOutput:
    """Extract the verified terminal result from Antigravity `stream-json` JSONL.

    Intermediate `step_update` records with `state == "DONE"` are deliberately
    ignored as completion proof because tools may still be active afterward.
    """
    events = _parse_jsonl_events(stdout_text, "Antigravity")

    result_events = [e for e in events if e.get("event") == "result"]
    if len(result_events) != 1:
        raise HarnessError(
            f"Expected exactly 1 terminal Antigravity `result` event, found {len(result_events)}."
        )
    if events[-1].get("event") != "result":
        raise HarnessError(
            f"Antigravity stream did not end with `result` (ended with {events[-1].get('event')!r})."
        )

    res = result_events[0].get("result")
    if not isinstance(res, dict):
        raise HarnessError("Antigravity `result` event lacks a result payload object.")
    status = res.get("status")
    if status != "SUCCESS":
        raise HarnessError(f"Antigravity terminal status was {status!r}, expected 'SUCCESS'.")
    response = res.get("response")
    if not isinstance(response, str) or not response.strip():
        raise HarnessError("Antigravity terminal result contains no response text.")

    effective: dict[str, Any] = {}
    init_conv_id: str | None = None
    for e in events:
        if e.get("event") == "init":
            init_obj = e.get("init") if isinstance(e.get("init"), dict) else e
            for key in ("model", "cwd", "tool_permission", "sandbox"):
                if key in init_obj:
                    effective[key] = init_obj[key]
            if isinstance(init_obj.get("conversation_id"), str):
                init_conv_id = init_obj["conversation_id"]

    conv_id = res.get("conversation_id") if isinstance(res.get("conversation_id"), str) else init_conv_id
    if expected_session_id is not None and conv_id != expected_session_id:
        raise HarnessError(
            f"Antigravity resumed conversation mismatch: expected {expected_session_id!r}, got {conv_id!r}."
        )
    if conv_id:
        effective["conversation_id"] = conv_id

    return ParsedNativeOutput(
        final_text=response,
        session_id=conv_id,
        effective_settings=effective,
    )


# --- Mistral Vibe (`vibe`) CLI integration (command & strict parser ready; launch gated) ---


def build_vibe_command(
    exe: Path,
    request: InvocationRequest,
    *,
    prompt_file: Path,
    export_dir: Path,
) -> list[str]:
    """Construct a headless `vibe --output json --prompt-file` invocation.

    Note: unattended launch remains disabled in `validate_role_config` until
    Vibe supports OS-level child-process write containment on Windows.
    """
    cmd = [
        str(exe),
        "--workdir",
        str(request.cwd.resolve()),
        "--output",
        "json",
        "--output-dir",
        str(export_dir.resolve()),
        "--approval-policy",
        "ask",
        "--trust",
    ]
    if request.role == "CODER" and request.workspace_dir is not None:
        cmd.extend(["--add-dir", str(request.workspace_dir.resolve())])
    # Per `vibe --help`, `--model` and `--thinking` apply to new headless sessions only.
    if request.session_id:
        cmd.extend(["--resume", request.session_id])
    else:
        if request.config.model:
            cmd.extend(["--model", request.config.model])
        if request.config.effort:
            cmd.extend(["--thinking", request.config.effort])
    cmd.extend(["--prompt-file", str(prompt_file.resolve())])
    return cmd


def parse_vibe_output(
    stdout_text: str,
    *,
    expected_user_turns: int | None = None,
    expected_session_id: str | None = None,
    export_path: Path | None = None,
) -> ParsedNativeOutput:
    """Strictly parse complete Vibe `--output json` array and verify current-turn linkage.

    Resumed Vibe JSON replays prior turns verbatim. We therefore require:
    1. Exact match on total `turn_start` user entries when `expected_user_turns` is given.
    2. Final entry is a `completed`, `committed` assistant text message linked by
       `sessionId`, `turnId`, and `inputEntryId` to the latest `turn_start` user entry.
    3. Optional `export.json` (when present) confirms `outcome == "finished"` and `exit_code == 0`.
    """
    if not stdout_text.strip():
        raise HarnessError("Vibe produced empty output.")
    try:
        entries = json.loads(stdout_text)
    except json.JSONDecodeError as exc:
        raise HarnessError(f"Malformed JSON from Vibe `--output json`: {exc}") from exc

    if not isinstance(entries, list) or not entries:
        raise HarnessError("Vibe JSON output must be a non-empty list of entries.")

    turn_starts = [
        e
        for e in entries
        if isinstance(e, dict) and e.get("role") == "user" and e.get("source") == "turn_start"
    ]
    if not turn_starts:
        raise HarnessError("Vibe output contains no `turn_start` user input entry.")
    if expected_user_turns is not None and len(turn_starts) != expected_user_turns:
        raise HarnessError(
            f"Vibe turn count mismatch: expected {expected_user_turns} user turns, found {len(turn_starts)}."
        )

    last_user = turn_starts[-1]
    last = entries[-1]
    if not isinstance(last, dict):
        raise HarnessError("Vibe final entry is not an object.")

    session_id = last_user.get("sessionId")
    if not isinstance(session_id, str) or not session_id:
        raise HarnessError("Vibe user entry missing sessionId.")
    if expected_session_id is not None and session_id != expected_session_id:
        raise HarnessError(
            f"Vibe resumed session mismatch: expected {expected_session_id!r}, got {session_id!r}."
        )

    if (
        last.get("type") != "message"
        or last.get("role") != "assistant"
        or last.get("generationStatus") != "completed"
        or not isinstance(last.get("outcome"), dict)
        or last["outcome"].get("type") != "committed"
    ):
        raise HarnessError("Vibe final entry is not a completed, committed assistant message.")

    if (
        last.get("sessionId") != session_id
        or last.get("turnId") != last_user.get("turnId")
        or last.get("inputEntryId") != last_user.get("id")
    ):
        raise HarnessError(
            "Vibe final assistant message is not linked to the current turn's user input."
        )

    content = last.get("content")
    if (
        not isinstance(content, list)
        or len(content) != 1
        or not isinstance(content[0], dict)
        or content[0].get("type") != "text"
        or not isinstance(content[0].get("text"), str)
    ):
        raise HarnessError("Vibe final assistant message lacks a single text content block.")

    effective: dict[str, Any] = {"sessionId": session_id}
    if export_path is not None:
        if not export_path.is_file():
            raise HarnessError(f"Expected Vibe export.json missing: {export_path}")
        try:
            export_data = json.loads(export_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HarnessError(f"Could not read Vibe export.json: {exc}") from exc
        if export_data.get("outcome") != "finished" or export_data.get("exit_code") != 0:
            raise HarnessError(
                f"Vibe export indicates incomplete run: outcome={export_data.get('outcome')!r}, "
                f"exit_code={export_data.get('exit_code')!r}."
            )
        for key in ("active_model", "thinking", "vibe_version"):
            if key in export_data:
                effective[key] = export_data[key]

    return ParsedNativeOutput(
        final_text=content[0]["text"],
        session_id=session_id,
        effective_settings=effective,
    )


# --- Unified invocation entry point ---


def invoke_agent(request: InvocationRequest) -> InvocationResult:
    """Validate, launch in a bounded Windows Job Object, and verify native completion."""
    validate_role_config(request.role, request.config, check_executable=False)
    exe = find_harness_executable(request.config.harness)
    env = _build_child_env(request)

    if request.config.harness == "codex":
        last_msg_path = request.invocation_dir / "codex-last-message.txt"
        cmd = build_codex_command(exe, request, last_message_path=last_msg_path)
        proc = run_bounded_process(
            cmd,
            cwd=request.cwd,
            env=env,
            invocation_dir=request.invocation_dir,
            stop_flag=request.stop_flag,
            stdin_text=request.prompt,
            timeout_seconds=request.timeout_seconds,
        )
        return _finalize_invocation(
            proc,
            lambda text: parse_codex_output(
                text,
                last_message_path=last_msg_path,
                expected_session_id=request.session_id,
            ),
        )

    if request.config.harness == "antigravity":
        settings_path = request.invocation_dir / "agy-settings.json"
        settings = build_antigravity_settings(request)
        atomic_write_text(settings_path, json.dumps(settings, indent=2) + "\n")
        prompt_file = request.records_dir / "current_input.md"
        try:
            cmd = build_antigravity_command(
                exe, request, settings_path=settings_path, prompt_file=prompt_file
            )
            proc = run_bounded_process(
                cmd,
                cwd=request.cwd,
                env=env,
                invocation_dir=request.invocation_dir,
                stop_flag=request.stop_flag,
                stdin_text=None,
                timeout_seconds=request.timeout_seconds,
            )
        finally:
            try:
                if prompt_file.exists():
                    prompt_file.unlink()
            except OSError:
                pass
        return _finalize_invocation(
            proc,
            lambda text: parse_antigravity_output(
                text,
                expected_session_id=request.session_id,
            ),
        )

    raise HarnessError(f"Unsupported or disabled harness: {request.config.harness!r}")


def _finalize_invocation(
    proc: ProcessResult,
    parse_fn: Any,
) -> InvocationResult:
    """Gate response parsing behind confirmed exit 0, complete capture, and no interruption."""
    if not proc.termination_confirmed:
        return InvocationResult(
            completed=False,
            exit_code=proc.exit_code,
            interrupted=proc.interrupted,
            timed_out=proc.timed_out,
            termination_confirmed=False,
            diagnostics=proc.diagnostics or "Process termination could not be confirmed.",
        )

    if proc.interrupted:
        return InvocationResult(
            completed=False,
            exit_code=proc.exit_code,
            interrupted=True,
            timed_out=False,
            termination_confirmed=True,
            diagnostics=proc.diagnostics or "Invocation interrupted by manual stop request.",
        )

    if proc.timed_out:
        return InvocationResult(
            completed=False,
            exit_code=proc.exit_code,
            interrupted=False,
            timed_out=True,
            termination_confirmed=True,
            diagnostics=proc.diagnostics or "Invocation timed out and was terminated.",
        )

    if not proc.started:
        return InvocationResult(
            completed=False,
            exit_code=proc.exit_code,
            termination_confirmed=True,
            diagnostics=proc.diagnostics or "Harness process failed to start.",
        )

    stderr_snippet = _concise_stderr(proc)
    if proc.exit_code != 0:
        detail = f"Harness exited with code {proc.exit_code}."
        if stderr_snippet:
            detail += f" stderr: {stderr_snippet}"
        return InvocationResult(
            completed=False,
            exit_code=proc.exit_code,
            termination_confirmed=True,
            diagnostics=detail,
        )

    if not proc.stream_complete:
        return InvocationResult(
            completed=False,
            exit_code=proc.exit_code,
            termination_confirmed=True,
            diagnostics=f"Output capture was incomplete: {proc.diagnostics}",
        )

    try:
        parsed: ParsedNativeOutput = parse_fn(proc.read_stdout())
    except HarnessError as exc:
        detail = str(exc)
        if stderr_snippet:
            detail += f" (stderr: {stderr_snippet})"
        return InvocationResult(
            completed=False,
            exit_code=proc.exit_code,
            termination_confirmed=True,
            diagnostics=detail,
        )

    return InvocationResult(
        completed=True,
        final_text=parsed.final_text,
        session_id=parsed.session_id,
        exit_code=0,
        interrupted=False,
        timed_out=False,
        termination_confirmed=True,
        effective_settings=parsed.effective_settings,
        diagnostics=stderr_snippet,
    )
