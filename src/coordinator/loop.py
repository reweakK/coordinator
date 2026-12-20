"""Central sequential coordination loop and task lifecycle operations.

One visible sequential loop drives ordinary delegation (`start` and `continue`).
Inspection, manual stopping, and explicit acceptance with cleanup live beside it
so every state transition can be read in one place.
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .decision import DecisionParseError, parse_decision
from .git_ops import (
    GitError,
    capture_submission,
    compute_diff,
    find_git_executable,
    init_task_repository,
    prepare_review_checkout,
    resolve_project_base_commit,
    restore_workspace_from_commit,
    verify_commit_exists,
    verify_review_checkout_unmodified,
)
from .harnesses import (
    InvocationRequest,
    InvocationResult,
    invoke_agent,
    validate_role_config,
)
from .prompts import (
    build_coder_initial_prompt,
    build_coder_resume_prompt,
    build_reviewer_prompt,
)
from .state import (
    TASK_MANAGED_SUBDIRS,
    RoleConfig,
    StateError,
    StatusWriter,
    TaskPaths,
    TaskState,
    append_discussion,
    atomic_write_text,
    build_final_evaluation_report,
    is_finalized_task,
    load_state,
    local_timestamp,
    read_discussion,
    safe_rmtree_within,
    save_state,
    short_sha,
    validate_status_path,
)

InvokeFn = Callable[[InvocationRequest], InvocationResult]


class CoordinatorError(RuntimeError):
    """Raised when a user request violates task preconditions or invariants."""


@dataclass(frozen=True)
class _RunContext:
    """Identifies one coordinator run across all of its coder/reviewer turns."""

    run_id: str
    stop_flag: Path
    started_at: str
    coordinator_pid: int

    def active_record(
        self,
        *,
        phase: str,
        actor: str | None = None,
        invocation_id: str | None = None,
        round_number: int | None = None,
        submission: str | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "run_id": self.run_id,
            "coordinator_pid": self.coordinator_pid,
            "stop_flag": str(self.stop_flag),
            "phase": phase,
            "actor": actor,
            "started_at": self.started_at,
        }
        if invocation_id is not None:
            record["invocation_id"] = invocation_id
        if round_number is not None:
            record["round"] = round_number
        if submission is not None:
            record["submission"] = submission
        return record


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


def _pid_is_alive(pid: int) -> bool:
    """Best-effort check whether a Windows process with `pid` still exists."""
    if os.name != "nt":
        raise RuntimeError("Implementation coordinator currently supports Windows only.")
    if pid <= 0:
        return False
    import ctypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        return (
            bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code)))
            and code.value == STILL_ACTIVE
        )
    finally:
        kernel32.CloseHandle(handle)


def _active_run_status(state: TaskState) -> tuple[bool, bool]:
    """Return `(is_running_healthy, is_termination_uncertain)` from persisted state."""
    if state.termination_uncertain:
        return False, True
    if state.active_invocation is None:
        return False, False
    pid = int(state.active_invocation.get("coordinator_pid", 0) or 0)
    if _pid_is_alive(pid):
        return True, False
    return False, True


def _reset_scratch_dir(paths: TaskPaths) -> None:
    safe_rmtree_within(paths.scratch_dir, paths.root)
    paths.scratch_dir.mkdir(parents=True, exist_ok=True)


def _status_writer_for(paths: TaskPaths, state: TaskState) -> StatusWriter:
    status_file = Path(state.status_path) if state.status_path else None
    return StatusWriter(status_file, task_label=paths.root.name)


def _next_safe_actions(paths: TaskPaths, state: TaskState) -> list[str]:
    running, uncertain = _active_run_status(state)
    if running and state.active_invocation is not None:
        pid = state.active_invocation.get("coordinator_pid")
        actor = state.active_invocation.get("actor") or state.next_actor
        phase = state.active_invocation.get("phase") or "running"
        return [
            f"Task is currently running (coordinator PID {pid}, actor: {actor}, phase: {phase}).",
            f'Wait for completion or stop it with: python -m coordinator stop --task "{paths.root}"',
        ]
    if uncertain:
        return [
            "Verify no process from the previous invocation is still running.",
            "Do not restore, continue, or clean up until termination is confirmed.",
            f'Once confirmed, resume with: python -m coordinator continue --task "{paths.root}" --confirm-terminated',
        ]
    outcome = state.last_outcome
    if outcome == "accepted":
        sub = state.last_review_submission or state.current_submission
        return [
            "Task was already accepted and final documents were preserved, but temporary directories remain.",
            f'Retry cleanup with: python -m coordinator accept --task "{paths.root}" --submission {sub} --note <integration.md>',
        ]
    if outcome == "approved":
        sub = state.last_review_submission or state.current_submission
        return [
            f"Inspect reviewed submission {sub} in {paths.git_dir} (or {paths.review_dir}).",
            "Integrate changes into the original project as one squashed commit and verify the combined project.",
            f'Accept and clean up: python -m coordinator accept --task "{paths.root}" --submission {sub} --note <integration.md>',
            f'Or reopen with substantial objection: python -m coordinator continue --task "{paths.root}" --reopen --instructions <reason.md>',
        ]
    if outcome == "escalated":
        extra = " --extra-reviews 2" if state.reviews_remaining <= 0 else ""
        return [
            f"Read the question in {paths.discussion_file}.",
            f'Continue with clarification: python -m coordinator continue --task "{paths.root}" --instructions <clarification.md>{extra}',
        ]
    if outcome == "review_limit_reached":
        return [
            f"Inspect latest review in {paths.discussion_file} and submission {state.current_submission}.",
            f'Grant more reviews to continue: python -m coordinator continue --task "{paths.root}" --extra-reviews 2',
        ]
    if outcome in ("stopped", "timeout", "failed"):
        extra = " --extra-reviews 1" if state.reviews_remaining <= 0 else ""
        note = " (will restore workspace to latest completed submission/base)" if state.needs_restore else ""
        return [
            f"Inspect failure details and surviving files in {paths.root}.",
            f'Authorize continuation{note}: python -m coordinator continue --task "{paths.root}"{extra}',
        ]
    return [f"Inspect task records in {paths.root}."]


def build_handoff(paths: TaskPaths, state: TaskState) -> dict[str, Any]:
    """Build the machine-readable JSON handoff returned to the supervisor."""
    running, uncertain = _active_run_status(state)
    payload: dict[str, Any] = {
        "task": str(paths.root),
        "task_id": state.task_id,
        "outcome": "running" if running else state.last_outcome,
        "running": running,
        "participant": state.last_actor,
        "next_actor": state.next_actor,
        "original_project": state.original_project,
        "base_commit": state.base_commit,
        "submission": state.current_submission,
        "previous_submission": state.previous_submission,
        "reviews_used": state.reviews_used,
        "review_limit": state.review_limit,
        "reviews_remaining": state.reviews_remaining,
        "last_review_verdict": state.last_review_verdict,
        "last_review_submission": state.last_review_submission,
        "termination_uncertain": uncertain,
        "needs_restore": state.needs_restore,
        "specification": str(paths.spec_file),
        "discussion": str(paths.discussion_file),
        "git_dir": str(paths.git_dir),
        "workspace": str(paths.workspace_dir),
        "review_dir": str(paths.review_dir) if paths.review_dir.exists() else None,
        "diff_file": str(paths.diff_file) if paths.diff_file.exists() else None,
        "status_path": state.status_path,
        "requested_settings": {
            "coder": state.coder.__dict__,
            "reviewer": state.reviewer.__dict__,
            "invocation_timeout": state.invocation_timeout,
        },
        "effective_settings": state.last_effective_settings,
        "next_actions": _next_safe_actions(paths, state),
    }
    if state.last_outcome == "escalated" and state.last_question_text:
        payload["question"] = state.last_question_text
    if state.last_error:
        payload["error"] = state.last_error
    if state.last_outcome == "approved" and state.last_review_report:
        payload["final_review_report"] = state.last_review_report
        payload["diff_command"] = (
            f'git --git-dir="{paths.git_dir}" diff {state.base_commit} {state.last_review_submission}'
        )
    if state.last_outcome == "accepted":
        payload["cleanup_complete"] = False
        payload["specification"] = str(paths.final_spec_file)
        payload["final_evaluation"] = str(paths.final_evaluation_file)
    return payload


def _finish_run_handoff(
    paths: TaskPaths,
    state: TaskState,
    status: StatusWriter,
    *,
    actor: str | None,
    outcome: str,
    activity: str,
    error: str | None = None,
    needs_restore: bool = False,
    termination_uncertain: bool = False,
    event_note: str | None = None,
) -> dict[str, Any]:
    """Clear active-run marker, persist terminal run outcome, update display, and return handoff."""
    state.active_invocation = None
    if actor is not None:
        state.last_actor = actor
    state.last_outcome = outcome
    state.last_error = error
    if needs_restore:
        state.needs_restore = True
    if termination_uncertain:
        state.termination_uncertain = True
    save_state(paths, state)
    status.update(state, activity=activity, active_participant=None, event_note=event_note)
    return build_handoff(paths, state)


def _invoke_and_guard(
    paths: TaskPaths,
    state: TaskState,
    status: StatusWriter,
    run_ctx: _RunContext,
    *,
    req: InvocationRequest,
    active_info: dict[str, Any],
    activity: str,
    event_note: str,
    invoke_fn: InvokeFn,
    restore_on_failure: bool,
) -> tuple[InvocationResult | None, dict[str, Any] | None]:
    """Persist active invocation record, run the harness, and reject incomplete outcomes.

    On a completed invocation, `state.active_invocation` stays populated (in
    `phase="processing"`) until the coordinator finishes post-turn commits or
    exits the whole run, so `coordinator stop` never sees a false gap between turns.
    """
    role = req.role
    label = "Coder" if role == "CODER" else "Reviewer"

    state.active_invocation = active_info
    state.last_outcome = "running"
    state.last_error = None
    save_state(paths, state)
    status.update(state, activity=activity, active_participant=label, event_note=event_note)

    try:
        result = invoke_fn(req)
    except Exception as exc:
        # Without a result the supervisor cannot assume the job is empty.
        result = InvocationResult(
            completed=False,
            termination_confirmed=False,
            diagnostics=f"{label} invocation error: {exc}",
        )

    if result.effective_settings:
        state.last_effective_settings[role.lower()] = result.effective_settings

    if not result.termination_confirmed:
        detail = (
            f"{label} process termination could not be confirmed; "
            f"continuation and restoration are blocked. {result.diagnostics}".strip()
        )
        return None, _finish_run_handoff(
            paths,
            state,
            status,
            actor=role,
            outcome="failed",
            error=detail,
            activity="Stopped — termination uncertain",
            needs_restore=restore_on_failure,
            termination_uncertain=True,
            event_note=f"{label} termination unconfirmed",
        )

    if result.interrupted:
        return None, _finish_run_handoff(
            paths,
            state,
            status,
            actor=role,
            outcome="stopped",
            error=result.diagnostics or f"{label} invocation interrupted by manual stop.",
            activity="Stopped by request — awaiting the supervisor",
            needs_restore=restore_on_failure,
            event_note=f"{label} stopped by request",
        )

    if result.timed_out:
        return None, _finish_run_handoff(
            paths,
            state,
            status,
            actor=role,
            outcome="timeout",
            error=result.diagnostics or f"{label} invocation exceeded configured timeout.",
            activity="Timed out — awaiting the supervisor",
            needs_restore=restore_on_failure,
            event_note=f"{label} timed out",
        )

    if not result.completed:
        return None, _finish_run_handoff(
            paths,
            state,
            status,
            actor=role,
            outcome="failed",
            error=result.diagnostics or f"{label} invocation failed without a verified final answer.",
            activity=f"{label} failed — awaiting the supervisor",
            needs_restore=restore_on_failure,
            event_note=f"{label} failed",
        )

    # Keep the run marked active while post-turn Git/state handling runs.
    state.active_invocation = run_ctx.active_record(phase="processing", actor=role)
    save_state(paths, state)
    return result, None


def start_task(
    *,
    original_project: Path,
    spec_path: Path,
    task_dir: Path,
    coder: RoleConfig,
    reviewer: RoleConfig,
    review_limit: int = 5,
    status_path: Path | None = None,
    invocation_timeout: int | None = None,
    invoke_fn: InvokeFn = invoke_agent,
    validate_roles: bool = True,
) -> dict[str, Any]:
    """Validate prerequisites, initialize an isolated task, and run until handoff."""
    orig = original_project.resolve(strict=False)
    spec = spec_path.resolve(strict=False)
    root = task_dir.resolve(strict=False)

    if review_limit < 1:
        raise CoordinatorError("review_limit must be at least 1.")
    if invocation_timeout is not None and invocation_timeout < 1:
        raise CoordinatorError("timeout must be a positive integer number of seconds.")
    if not spec.is_file():
        raise CoordinatorError(f"Specification file not found: {spec}")
    spec_text = spec.read_text(encoding="utf-8")
    if not spec_text.strip():
        raise CoordinatorError(f"Specification file is empty: {spec}")
    if _paths_overlap(orig, root):
        raise CoordinatorError(
            f"Task directory ({root}) must be separate from original project ({orig})."
        )
    if root.exists() and any(root.iterdir()):
        raise CoordinatorError(f"Task directory already exists and is not empty: {root}")

    validated_status = (
        validate_status_path(status_path, orig, root, spec_source=spec)
        if status_path is not None
        else None
    )
    if validate_roles:
        validate_role_config("CODER", coder)
        validate_role_config("REVIEWER", reviewer)

    # Pin the exact local HEAD commit before creating any task directories.
    git_exe = find_git_executable()
    base_commit = resolve_project_base_commit(orig, git_exe=git_exe)

    paths = TaskPaths(root=root)
    paths.records_dir.mkdir(parents=True, exist_ok=True)
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    paths.scratch_dir.mkdir(parents=True, exist_ok=True)

    atomic_write_text(paths.spec_file, spec_text)
    atomic_write_text(paths.discussion_file, "")
    init_task_repository(orig, base_commit, paths.git_dir, paths.workspace_dir, git_exe=git_exe)

    state = TaskState(
        task_id=f"{root.name}-{uuid.uuid4().hex[:8]}",
        original_project=str(orig),
        base_commit=base_commit,
        coder=coder,
        reviewer=reviewer,
        review_limit=review_limit,
        reviews_used=0,
        invocation_timeout=invocation_timeout,
        status_path=str(validated_status) if validated_status else None,
        next_actor="CODER",
    )
    save_state(paths, state)

    status = _status_writer_for(paths, state)
    status.update(
        state,
        activity="Task initialized — starting Coder",
        active_participant=None,
        event_note=f"Started at base {short_sha(base_commit)} (budget: {review_limit} reviews)",
    )
    return run_coordination_loop(paths, state, status, invoke_fn=invoke_fn, git_exe=git_exe)


def run_coordination_loop(
    paths: TaskPaths,
    state: TaskState,
    status: StatusWriter,
    *,
    invoke_fn: InvokeFn = invoke_agent,
    git_exe: Path | None = None,
    restored_to_commit: str | None = None,
) -> dict[str, Any]:
    """Sequential coordination loop: alternates Coder and Reviewer until handoff."""
    git_bin = git_exe or find_git_executable()
    pending_restore_notice = restored_to_commit

    # Allocate one run-wide stop flag and keep `active_invocation` set across
    # turns until the entire coordinator run exits cleanly.
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"run-{uuid.uuid4().hex[:10]}"
    run_ctx = _RunContext(
        run_id=run_id,
        stop_flag=paths.run_dir / f"{run_id}.stop",
        started_at=local_timestamp(),
        coordinator_pid=os.getpid(),
    )
    state.active_invocation = run_ctx.active_record(phase="starting", actor=state.next_actor)
    state.last_outcome = "running"
    state.last_error = None
    save_state(paths, state)

    while state.reviews_used < state.review_limit:
        if run_ctx.stop_flag.exists():
            return _finish_run_handoff(
                paths,
                state,
                status,
                actor=state.last_actor or state.next_actor,
                outcome="stopped",
                error="Run stopped by manual stop request between turns.",
                activity="Stopped by request — awaiting the supervisor",
                event_note="Stopped between turns",
            )

        if state.next_actor == "CODER":
            handoff = _run_coder_turn(
                paths,
                state,
                status,
                run_ctx,
                invoke_fn=invoke_fn,
                git_exe=git_bin,
                restored_to_commit=pending_restore_notice,
            )
            pending_restore_notice = None
        else:
            handoff = _run_reviewer_turn(
                paths,
                state,
                status,
                run_ctx,
                invoke_fn=invoke_fn,
                git_exe=git_bin,
            )
        if handoff is not None:
            return handoff

    return _finish_run_handoff(
        paths,
        state,
        status,
        actor=state.last_actor,
        outcome="review_limit_reached",
        error=None,
        activity="Review limit reached — awaiting the supervisor",
        event_note=f"Reached authorized limit ({state.reviews_used}/{state.review_limit})",
    )


def _run_coder_turn(
    paths: TaskPaths,
    state: TaskState,
    status: StatusWriter,
    run_ctx: _RunContext,
    *,
    invoke_fn: InvokeFn,
    git_exe: Path,
    restored_to_commit: str | None,
) -> dict[str, Any] | None:
    _reset_scratch_dir(paths)
    spec_text = paths.spec_file.read_text(encoding="utf-8")
    discussion_text = read_discussion(paths)

    if state.coder_session_id is None:
        prompt = build_coder_initial_prompt(
            paths,
            state,
            specification=spec_text,
            discussion=discussion_text,
        )
        activity = "Implementing specification"
    else:
        offset = min(state.coder_discussion_offset, len(discussion_text))
        new_discussion = discussion_text[offset:].strip()
        prompt = build_coder_resume_prompt(
            paths,
            state,
            new_discussion=new_discussion,
            restored_to_commit=restored_to_commit,
        )
        activity = (
            "Addressing requested changes"
            if state.last_review_verdict == "REQUEST_CHANGES"
            else "Continuing implementation"
        )

    if run_ctx.stop_flag.exists():
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="CODER",
            outcome="stopped",
            error="Run stopped by manual stop request before launching Coder.",
            activity="Stopped by request — awaiting the supervisor",
            event_note="Stopped before Coder launch",
        )

    inv_id = f"coder-{uuid.uuid4().hex[:10]}"
    inv_dir = paths.run_dir / inv_id
    inv_dir.mkdir(parents=True, exist_ok=True)

    req = InvocationRequest(
        role="CODER",
        config=state.coder,
        prompt=prompt,
        cwd=paths.scratch_dir,
        records_dir=paths.records_dir,
        internal_dir=paths.internal_dir,
        original_project=Path(state.original_project),
        invocation_dir=inv_dir,
        stop_flag=run_ctx.stop_flag,
        workspace_dir=paths.workspace_dir,
        session_id=state.coder_session_id,
        prior_coder_turns=state.coder_turns_completed,
        timeout_seconds=state.invocation_timeout,
        git_bin_dir=git_exe.parent,
    )
    active_info = run_ctx.active_record(phase="running", actor="CODER", invocation_id=inv_id)

    result, handoff = _invoke_and_guard(
        paths,
        state,
        status,
        run_ctx,
        req=req,
        active_info=active_info,
        activity=activity,
        event_note=f"Launched Coder ({inv_id})",
        invoke_fn=invoke_fn,
        restore_on_failure=True,
    )
    if handoff is not None or result is None:
        return handoff

    # Verify persistent coder session identity (never silently start a fresh conversation).
    if state.coder_session_id is None:
        if not result.session_id or not result.session_id.strip():
            return _finish_run_handoff(
                paths,
                state,
                status,
                actor="CODER",
                outcome="failed",
                error="Coder invocation completed without returning a session identifier.",
                activity="Failed — missing coder session ID",
                needs_restore=True,
            )
    elif result.session_id != state.coder_session_id:
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="CODER",
            outcome="failed",
            error=(
                f"Coder session identity mismatch on resume: expected {state.coder_session_id!r}, "
                f"observed {result.session_id!r}."
            ),
            activity="Failed — coder session mismatch",
            needs_restore=True,
        )

    state.coder_session_id = result.session_id
    state.coder_turns_completed += 1

    try:
        parsed = parse_decision("CODER", result.final_text)
    except DecisionParseError as exc:
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="CODER",
            outcome="failed",
            error=f"Invalid Coder response: {exc}",
            activity="Failed — invalid coder response",
            needs_restore=True,
        )

    if parsed.decision == "ESCALATE":
        append_discussion(
            paths,
            f"Coder · escalation (draft on {short_sha(state.latest_recoverable_commit)})",
            parsed.report_text,
        )
        state.coder_discussion_offset = len(read_discussion(paths))
        # Preserve unfinished workspace edits on planned escalation.
        state.needs_restore = False
        state.next_actor = "CODER"
        state.last_question_text = parsed.body_text
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="CODER",
            outcome="escalated",
            error=None,
            activity="Escalated by Coder — awaiting the supervisor",
            event_note="Coder escalated for clarification",
        )

    # Valid SUBMIT: capture exact snapshot before advancing to REVIEWER.
    state.active_invocation = run_ctx.active_record(phase="committing", actor="CODER")
    save_state(paths, state)

    try:
        sub = capture_submission(
            paths.git_dir,
            paths.workspace_dir,
            state.latest_recoverable_commit,
            f"Task submission {state.submission_count + 1}",
            git_exe=git_exe,
        )
    except GitError as exc:
        # Never send the previous snapshot for review as if it contained new work.
        report_file = inv_dir / "uncommitted_coder_report.md"
        atomic_write_text(report_file, parsed.report_text + "\n")
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="CODER",
            outcome="failed",
            error=(
                f"Coder returned SUBMIT, but preserving the submission snapshot failed: {exc}. "
                f"Draft preserved in {paths.workspace_dir}; report saved at {report_file}."
            ),
            activity="Failed — could not save submission",
            needs_restore=True,
        )

    if sub.changed:
        state.previous_submission = state.current_submission or state.base_commit
        state.current_submission = sub.commit
    else:
        state.current_submission = sub.commit
        state.previous_submission = sub.commit

    state.submission_count += 1
    tag = f"{short_sha(sub.commit)}, unchanged" if not sub.changed else short_sha(sub.commit)
    append_discussion(
        paths,
        f"Coder · submission {state.submission_count} ({tag})",
        parsed.report_text,
    )
    state.coder_discussion_offset = len(read_discussion(paths))
    state.last_actor = "CODER"
    state.needs_restore = False
    state.next_actor = "REVIEWER"
    state.last_question_text = None

    if run_ctx.stop_flag.exists():
        # Completed submission is safely committed; exit cleanly without launching Reviewer.
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="CODER",
            outcome="stopped",
            error="Run stopped by manual stop request after preserving coder submission.",
            activity="Stopped by request — awaiting the supervisor",
            event_note=f"Saved submission {short_sha(sub.commit)} then stopped by request",
        )

    state.active_invocation = run_ctx.active_record(phase="preparing", actor="REVIEWER")
    state.last_outcome = "running"
    state.last_error = None
    save_state(paths, state)
    status.update(
        state,
        activity=f"Submission {short_sha(sub.commit)} captured — preparing review",
        active_participant=None,
        event_note=f"Coder submitted {short_sha(sub.commit)}" + (" (unchanged)" if not sub.changed else ""),
    )
    return None


def _run_reviewer_turn(
    paths: TaskPaths,
    state: TaskState,
    status: StatusWriter,
    run_ctx: _RunContext,
    *,
    invoke_fn: InvokeFn,
    git_exe: Path,
) -> dict[str, Any] | None:
    if not state.current_submission:
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="REVIEWER",
            outcome="failed",
            error="Cannot launch reviewer: no completed submission exists.",
            activity="Failed — missing submission",
        )

    submission_commit = state.current_submission
    comparison_commit = state.previous_submission or state.base_commit

    # Prepare pinned checkout and diff BEFORE charging a review round.
    state.active_invocation = run_ctx.active_record(
        phase="preparing", actor="REVIEWER", submission=submission_commit
    )
    save_state(paths, state)

    try:
        _reset_scratch_dir(paths)
        diff_text = compute_diff(paths.git_dir, comparison_commit, submission_commit, git_exe=git_exe)
        atomic_write_text(paths.diff_file, diff_text)
        checkout = prepare_review_checkout(
            paths.git_dir,
            submission_commit=submission_commit,
            comparison_commit=comparison_commit,
            base_commit=state.base_commit,
            review_dir=paths.review_dir,
            task_root=paths.root,
            git_exe=git_exe,
        )
        round_number = state.reviews_used + 1
        prompt = build_reviewer_prompt(
            paths,
            state,
            round_number=round_number,
            specification=paths.spec_file.read_text(encoding="utf-8"),
            discussion=read_discussion(paths),
            submission_commit=submission_commit,
            comparison_commit=comparison_commit,
            diff_text=diff_text,
        )
    except (GitError, OSError, StateError) as exc:
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="REVIEWER",
            outcome="failed",
            error=f"Review preparation failed (no review round spent): {exc}",
            activity="Failed — review preparation error",
        )

    # Check stop request BEFORE charging a review round.
    if run_ctx.stop_flag.exists():
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="REVIEWER",
            outcome="stopped",
            error="Run stopped by manual stop request before launching review (no round spent).",
            activity="Stopped by request — awaiting the supervisor",
            event_note="Stopped before Reviewer launch",
        )

    inv_id = f"review-{round_number}-{uuid.uuid4().hex[:8]}"
    inv_dir = paths.run_dir / inv_id
    inv_dir.mkdir(parents=True, exist_ok=True)

    # Charge one review round durably right before launching the reviewer (G5).
    state.reviews_used = round_number
    active_info = run_ctx.active_record(
        phase="running",
        actor="REVIEWER",
        invocation_id=inv_id,
        round_number=round_number,
        submission=submission_commit,
    )
    req = InvocationRequest(
        role="REVIEWER",
        config=state.reviewer,
        prompt=prompt,
        cwd=paths.scratch_dir,
        records_dir=paths.records_dir,
        internal_dir=paths.internal_dir,
        original_project=Path(state.original_project),
        invocation_dir=inv_dir,
        stop_flag=run_ctx.stop_flag,
        review_dir=paths.review_dir,
        session_id=None,  # Reviewers ALWAYS start a fresh conversation (G4).
        timeout_seconds=state.invocation_timeout,
        git_bin_dir=git_exe.parent,
    )

    result, handoff = _invoke_and_guard(
        paths,
        state,
        status,
        run_ctx,
        req=req,
        active_info=active_info,
        activity=f"Running review round {round_number} on {short_sha(submission_commit)}",
        event_note=f"Started fresh review round {round_number} on {short_sha(submission_commit)}",
        invoke_fn=invoke_fn,
        restore_on_failure=False,
    )
    if handoff is not None or result is None:
        return handoff

    # Verify the pinned review checkout remained untouched throughout the review (G2/G3/G4).
    integrity_issues = verify_review_checkout_unmodified(checkout, git_exe=git_exe)
    if integrity_issues:
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="REVIEWER",
            outcome="failed",
            error="Review checkout integrity failed after invocation (verdict rejected): "
            + "; ".join(integrity_issues),
            activity="Failed — review checkout modified",
        )

    try:
        parsed = parse_decision("REVIEWER", result.final_text)
    except DecisionParseError as exc:
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="REVIEWER",
            outcome="failed",
            error=f"Invalid Reviewer response (round {round_number} spent): {exc}",
            activity="Failed — invalid reviewer response",
        )

    append_discussion(
        paths,
        f"Reviewer · round {round_number} · submission {short_sha(submission_commit)}",
        parsed.report_text,
    )
    state.last_actor = "REVIEWER"
    state.last_review_verdict = parsed.decision
    state.last_review_submission = submission_commit
    state.last_review_report = parsed.report_text

    if parsed.decision == "APPROVE":
        state.last_question_text = None
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="REVIEWER",
            outcome="approved",
            error=None,
            activity=f"Approved on {short_sha(submission_commit)} — awaiting evaluation by the supervisor",
            event_note=f"Review round {round_number}: APPROVE on {short_sha(submission_commit)}",
        )

    if parsed.decision == "ESCALATE":
        state.next_actor = "REVIEWER"
        state.last_question_text = parsed.body_text
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="REVIEWER",
            outcome="escalated",
            error=None,
            activity="Escalated by Reviewer — awaiting the supervisor",
            event_note=f"Review round {round_number}: ESCALATE on {short_sha(submission_commit)}",
        )

    state.next_actor = "CODER"
    state.last_question_text = None

    if run_ctx.stop_flag.exists():
        return _finish_run_handoff(
            paths,
            state,
            status,
            actor="REVIEWER",
            outcome="stopped",
            error="Run stopped by manual stop request after preserving review findings.",
            activity="Stopped by request — awaiting the supervisor",
            event_note=f"Saved REQUEST_CHANGES on {short_sha(submission_commit)} then stopped",
        )

    state.active_invocation = run_ctx.active_record(phase="preparing", actor="CODER")
    state.last_outcome = "running"
    state.last_error = None
    save_state(paths, state)
    status.update(
        state,
        activity=f"Changes requested on {short_sha(submission_commit)}",
        active_participant=None,
        event_note=f"Review round {round_number}: REQUEST_CHANGES on {short_sha(submission_commit)}",
    )
    return None


def continue_task(
    *,
    task_dir: Path,
    instructions_path: Path | None = None,
    extra_reviews: int = 0,
    reopen: bool = False,
    confirm_terminated: bool = False,
    invoke_fn: InvokeFn = invoke_agent,
    validate_roles: bool = True,
) -> dict[str, Any]:
    """Apply explicit continuation rules, restore workspace if needed, and resume the loop."""
    if extra_reviews < 0:
        raise CoordinatorError("extra_reviews cannot be negative.")
    paths = TaskPaths(root=task_dir.resolve(strict=False))
    state = load_state(paths)

    if state.last_outcome == "accepted":
        raise CoordinatorError("Task has already been accepted and cannot be continued.")

    # Block continuation while an invocation is active or termination is uncertain (G6).
    if state.active_invocation is not None:
        pid = int(state.active_invocation.get("coordinator_pid", 0) or 0)
        if _pid_is_alive(pid):
            raise CoordinatorError(
                f"Cannot continue while coordinator process (PID {pid}) is still active on this task. "
                "Stop the active run and wait for confirmed termination first."
            )
        if not confirm_terminated:
            state.termination_uncertain = True
            save_state(paths, state)
            raise CoordinatorError(
                "Previous run ended unexpectedly during an active invocation (termination uncertain). "
                "Verify no child/test processes remain, then pass --confirm-terminated to authorize continuation."
            )
        was_actor = state.active_invocation.get("actor")
        was_phase = state.active_invocation.get("phase")
        if was_actor == "CODER" and was_phase in ("running", "committing", "processing", None):
            state.needs_restore = True
        state.active_invocation = None
        state.termination_uncertain = False

    if state.termination_uncertain:
        if not confirm_terminated:
            raise CoordinatorError(
                "Previous process termination is uncertain. "
                "Verify no task process is still running, then pass --confirm-terminated to proceed."
            )
        state.termination_uncertain = False

    instruction_text: str | None = None
    if instructions_path is not None:
        inst_file = instructions_path.resolve(strict=False)
        if not inst_file.is_file():
            raise CoordinatorError(f"Instructions file not found: {inst_file}")
        instruction_text = inst_file.read_text(encoding="utf-8").strip()
        if not instruction_text:
            raise CoordinatorError(f"Instructions file is empty: {inst_file}")

    # Enforce outcome-specific continuation rules BEFORE mutating files or state.
    if reopen and state.last_outcome != "approved":
        raise CoordinatorError(
            f"--reopen can only be used on an approved task (current outcome: {state.last_outcome!r})."
        )
    if state.last_outcome == "approved":
        if not reopen:
            raise CoordinatorError(
                "Task is already approved and awaiting the supervisor's evaluation and acceptance. "
                "To return an approved task to the coder for a substantial concern, pass --reopen with --instructions."
            )
        if not instruction_text:
            raise CoordinatorError("Reopening an approved task requires --instructions explaining the objection.")
    elif state.last_outcome == "escalated":
        if not instruction_text:
            raise CoordinatorError(
                f"Task stopped for escalation by {state.last_actor or state.next_actor}. "
                "Provide the supervisor's clarification via --instructions."
            )

    # Budget check applies universally (resolving an escalation never grants a free round).
    projected_limit = state.review_limit + extra_reviews
    if state.reviews_used >= projected_limit:
        raise CoordinatorError(
            f"No review rounds remain ({state.reviews_used}/{projected_limit}). "
            "Grant additional rounds with --extra-reviews N."
        )

    if validate_roles:
        validate_role_config("CODER", state.coder)
        validate_role_config("REVIEWER", state.reviewer)

    git_exe = find_git_executable()
    verify_commit_exists(paths.git_dir, state.base_commit, git_exe=git_exe)
    if state.current_submission:
        verify_commit_exists(paths.git_dir, state.current_submission, git_exe=git_exe)

    restored_to: str | None = None
    if state.needs_restore:
        target = state.latest_recoverable_commit
        restore_workspace_from_commit(
            paths.git_dir,
            target,
            paths.workspace_dir,
            task_root=paths.root,
            staging_parent=paths.run_dir,
            git_exe=git_exe,
        )
        state.needs_restore = False
        restored_to = target

    if extra_reviews > 0:
        state.review_limit = projected_limit

    if state.last_outcome == "approved" and reopen:
        state.next_actor = "CODER"
        heading = f"Supervisor · supervisory reopening ({local_timestamp()})"
    else:
        heading = f"Supervisor · clarification ({local_timestamp()})"

    if instruction_text:
        append_discussion(paths, heading, instruction_text)

    state.last_outcome = None
    state.last_error = None
    save_state(paths, state)

    status = _status_writer_for(paths, state)
    status.update(
        state,
        activity="Continuing task",
        active_participant=None,
        event_note=(
            "Continued by the supervisor"
            + (f" (+{extra_reviews} reviews)" if extra_reviews else "")
            + (f" (restored to {short_sha(restored_to)})" if restored_to else "")
        ),
    )
    return run_coordination_loop(
        paths,
        state,
        status,
        invoke_fn=invoke_fn,
        git_exe=git_exe,
        restored_to_commit=restored_to,
    )


def inspect_task(task_dir: Path) -> dict[str, Any]:
    """Return current task metadata, paths, and safe next actions without modifying state."""
    paths = TaskPaths(root=task_dir.resolve(strict=False))
    if is_finalized_task(paths):
        return {
            "task": str(paths.root),
            "outcome": "accepted",
            "finalized": True,
            "specification": str(paths.final_spec_file),
            "final_evaluation": str(paths.final_evaluation_file),
            "next_actions": ["Task is finalized. No further coordinator action is needed."],
        }
    state = load_state(paths)
    info = build_handoff(paths, state)
    if state.active_invocation is not None:
        pid = int(state.active_invocation.get("coordinator_pid", 0) or 0)
        info["active_invocation"] = {
            **state.active_invocation,
            "coordinator_alive": _pid_is_alive(pid),
        }
    return info


def stop_task(task_dir: Path, *, wait_seconds: float = 10.0) -> dict[str, Any]:
    """Request prompt termination of an active run and distinguish request from confirmation."""
    paths = TaskPaths(root=task_dir.resolve(strict=False))
    if is_finalized_task(paths):
        return {
            "task": str(paths.root),
            "stop_status": "no_active_run",
            "detail": "Task has already been accepted and finalized.",
        }

    state = load_state(paths)
    active = state.active_invocation
    if active is None:
        return {
            "task": str(paths.root),
            "stop_status": "no_active_run",
            "outcome": state.last_outcome,
            "detail": "No active invocation is recorded for this task.",
        }

    stop_flag_str = active.get("stop_flag")
    run_id = active.get("run_id")
    inv_id = active.get("invocation_id")
    coord_pid = int(active.get("coordinator_pid", 0) or 0)
    if not stop_flag_str:
        return {
            "task": str(paths.root),
            "stop_status": "stop_requested_unconfirmed",
            "detail": "Active run record lacks a stop flag path; termination cannot be confirmed.",
        }

    stop_flag = Path(stop_flag_str)
    if stop_flag.parent.is_dir():
        atomic_write_text(stop_flag, f"stop requested at {local_timestamp()}\n")

    deadline = time.monotonic() + max(0.0, wait_seconds)
    saw_dead_pid = False
    while True:
        try:
            current = load_state(paths)
        except StateError:
            if is_finalized_task(paths):
                return {
                    "task": str(paths.root),
                    "stop_status": "already_finished",
                    "outcome": "accepted",
                    "detail": "Task was already accepted and finalized.",
                }
            if saw_dead_pid or time.monotonic() > deadline:
                break
            # Brief Windows file lock or transient read error: keep polling until deadline.
            time.sleep(0.05)
            continue

        cur_active = current.active_invocation
        run_finished = cur_active is None or (
            (run_id is not None and cur_active.get("run_id") != run_id)
            or (run_id is None and inv_id is not None and cur_active.get("invocation_id") != inv_id)
        )
        if run_finished:
            if current.termination_uncertain:
                return {
                    "task": str(paths.root),
                    "stop_status": "stop_requested_unconfirmed",
                    "outcome": current.last_outcome,
                    "termination_uncertain": True,
                    "detail": current.last_error or "Stop reached the run, but child termination was not confirmed.",
                }
            if current.last_outcome == "stopped":
                return {
                    "task": str(paths.root),
                    "stop_status": "stop_confirmed",
                    "outcome": current.last_outcome,
                    "reviews_used": current.reviews_used,
                    "submission": current.current_submission,
                    "detail": "Active run stopped and termination confirmed. Task preserved.",
                }
            return {
                "task": str(paths.root),
                "stop_status": "already_finished",
                "outcome": current.last_outcome,
                "reviews_used": current.reviews_used,
                "submission": current.current_submission,
                "detail": f"Run had already finished with outcome {current.last_outcome!r}.",
            }
        if saw_dead_pid or time.monotonic() > deadline:
            break
        if coord_pid and not _pid_is_alive(coord_pid):
            # Do one final state read after a brief settle pause in case the coordinator
            # finished writing its final state right as the process exited.
            saw_dead_pid = True
            time.sleep(0.05)
            continue
        time.sleep(0.05)

    return {
        "task": str(paths.root),
        "stop_status": "stop_requested_unconfirmed",
        "coordinator_alive": _pid_is_alive(coord_pid) if coord_pid else None,
        "detail": (
            "Stop request was written, but termination has not been confirmed. "
            "Do not restore, continue, or clean up until termination is confirmed."
        ),
    }


def accept_task(
    *,
    task_dir: Path,
    submission: str,
    note_path: Path,
) -> dict[str, Any]:
    """Explicitly accept an exact approved submission, preserve two final docs, and clean up."""
    paths = TaskPaths(root=task_dir.resolve(strict=False))
    state = load_state(paths)

    if state.active_invocation is not None or state.termination_uncertain:
        raise CoordinatorError(
            "Cannot accept or clean up while an invocation is active or termination is uncertain."
        )

    expected_sha = state.last_review_submission
    accepted_at = local_timestamp()

    if state.last_outcome == "accepted":
        # Retrying cleanup after an earlier accept preserved both final documents
        # but failed partway while removing temporary directories.
        if not expected_sha or submission.strip() != expected_sha:
            raise CoordinatorError(
                f"Submission mismatch: requested {submission!r}, "
                f"but the accepted submission is {expected_sha!r}."
            )
        if not (paths.final_spec_file.is_file() and paths.final_evaluation_file.is_file()):
            raise CoordinatorError(
                "Task is marked accepted, but one or both final documents are missing; refusing cleanup."
            )
    else:
        if state.last_outcome != "approved" or state.last_review_verdict != "APPROVE":
            raise CoordinatorError(
                f"Cannot accept task: current outcome is {state.last_outcome!r} "
                f"(latest review verdict: {state.last_review_verdict!r}). Only an approved submission can be accepted."
            )
        if not expected_sha or submission.strip() != expected_sha or state.current_submission != expected_sha:
            raise CoordinatorError(
                f"Submission mismatch: requested {submission!r}, "
                f"but the approved submission is {expected_sha!r} (current: {state.current_submission!r})."
            )

        note_file = note_path.resolve(strict=False)
        if not note_file.is_file():
            raise CoordinatorError(f"Integration and verification note not found: {note_file}")
        note_text = note_file.read_text(encoding="utf-8")
        if not note_text.strip():
            raise CoordinatorError(f"Integration and verification note is empty: {note_file}")

        if not paths.spec_file.is_file():
            raise CoordinatorError(f"Original preserved specification is missing: {paths.spec_file}")
        if not state.last_review_report or not state.last_review_report.strip():
            raise CoordinatorError("Final approved reviewer report is missing from task state.")

        spec_text = paths.spec_file.read_text(encoding="utf-8")
        eval_text = build_final_evaluation_report(
            state,
            integration_note=note_text,
            accepted_at=accepted_at,
        )

        # Step 1: Preserve BOTH final documents safely and verify readback BEFORE mutating state or deleting.
        try:
            atomic_write_text(paths.final_spec_file, spec_text)
            atomic_write_text(paths.final_evaluation_file, eval_text)
            if paths.final_spec_file.read_text(encoding="utf-8") != spec_text:
                raise OSError("Final specification verification readback failed.")
            if paths.final_evaluation_file.read_text(encoding="utf-8") != eval_text:
                raise OSError("Final evaluation report verification readback failed.")
        except OSError as exc:
            raise CoordinatorError(
                f"Failed to preserve final documents; working material left intact: {exc}"
            ) from exc

        # Step 2: Persist `accepted` immediately so `continue --reopen` is blocked
        # and cleanup can be safely retried even if a later directory delete fails.
        state.last_outcome = "accepted"
        state.last_error = None
        save_state(paths, state)

    # Step 3: Clean up ONLY verified, inactive, task-owned subdirectories (`internal` last).
    leftovers: list[str] = []
    for name in TASK_MANAGED_SUBDIRS:
        subdir = paths.root / name
        try:
            safe_rmtree_within(subdir, paths.root)
        except (OSError, StateError) as exc:
            leftovers.append(f"{name}: {exc}")
            break  # Preserve internal/state.json for a cleanup retry.

    # Step 4: Clear the dedicated status note on a best-effort basis.
    _status_writer_for(paths, state).clear()

    return {
        "task": str(paths.root),
        "task_id": state.task_id,
        "outcome": "accepted",
        "submission": expected_sha,
        "accepted_at": accepted_at,
        "specification": str(paths.final_spec_file),
        "final_evaluation": str(paths.final_evaluation_file),
        "cleanup_complete": len(leftovers) == 0,
        "cleanup_remaining": leftovers,
    }
