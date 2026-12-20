"""Task directory layout, durable state record, discussion log, and status note.

Data ownership:
- `records/`  : specification.md, discussion.md, diff.patch (read-only to agents)
- `internal/` : state.json, git/, run/ (owned exclusively by coordinator; write-denied to agents)
- `workspace/`: coder's writable working files (no `.git` inside -> preserves G8 structurally)
- `review/`   : temporary fresh read-only Git checkout for the current review
- `scratch/`  : disposable per-invocation writable cwd and TEMP/TMP

After explicit acceptance, only `specification.md` and `final-evaluation.md`
remain directly inside the task directory.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import time
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
STATUS_MARKER = "<!-- coordinator-status -->"
# Delete `internal` last so `state.json` (marked "accepted") survives if an earlier
# directory removal fails partway through cleanup.
TASK_MANAGED_SUBDIRS = ("workspace", "review", "scratch", "records", "internal")
_WIN_IO_RETRIES = 25
_WIN_IO_RETRY_DELAY = 0.02


class StateError(RuntimeError):
    """Raised when task state or task files cannot be loaded or validated safely."""


@dataclass(frozen=True)
class TaskPaths:
    root: Path

    @property
    def records_dir(self) -> Path:
        return self.root / "records"

    @property
    def spec_file(self) -> Path:
        return self.records_dir / "specification.md"

    @property
    def discussion_file(self) -> Path:
        return self.records_dir / "discussion.md"

    @property
    def diff_file(self) -> Path:
        return self.records_dir / "diff.patch"

    @property
    def internal_dir(self) -> Path:
        return self.root / "internal"

    @property
    def state_file(self) -> Path:
        return self.internal_dir / "state.json"

    @property
    def git_dir(self) -> Path:
        return self.internal_dir / "git"

    @property
    def run_dir(self) -> Path:
        return self.internal_dir / "run"

    @property
    def workspace_dir(self) -> Path:
        return self.root / "workspace"

    @property
    def review_dir(self) -> Path:
        return self.root / "review"

    @property
    def scratch_dir(self) -> Path:
        return self.root / "scratch"

    @property
    def final_spec_file(self) -> Path:
        return self.root / "specification.md"

    @property
    def final_evaluation_file(self) -> Path:
        return self.root / "final-evaluation.md"


@dataclass
class RoleConfig:
    harness: str
    model: str | None = None
    effort: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], label: str) -> "RoleConfig":
        if not isinstance(data, dict):
            raise StateError(f"{label} settings must be a JSON object.")
        harness = data.get("harness")
        if not isinstance(harness, str) or not harness.strip():
            raise StateError(f"{label}.harness must be a non-empty string.")
        model = data.get("model")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise StateError(f"{label}.model must be a non-empty string or null.")
        effort = data.get("effort")
        if effort is not None and (not isinstance(effort, str) or not effort.strip()):
            raise StateError(f"{label}.effort must be a non-empty string or null.")
        return cls(
            harness=harness.strip().lower(),
            model=model.strip() if isinstance(model, str) else None,
            effort=effort.strip() if isinstance(effort, str) else None,
        )


@dataclass
class TaskState:
    task_id: str
    original_project: str
    base_commit: str
    coder: RoleConfig
    reviewer: RoleConfig
    review_limit: int = 5
    reviews_used: int = 0
    invocation_timeout: int | None = None
    status_path: str | None = None

    next_actor: str = "CODER"
    coder_session_id: str | None = None
    coder_turns_completed: int = 0
    coder_discussion_offset: int = 0

    current_submission: str | None = None
    previous_submission: str | None = None
    submission_count: int = 0

    last_outcome: str | None = None
    last_actor: str | None = None
    last_error: str | None = None
    last_review_verdict: str | None = None
    last_review_submission: str | None = None
    last_review_report: str | None = None
    last_question_text: str | None = None

    needs_restore: bool = False
    termination_uncertain: bool = False
    active_invocation: dict[str, Any] | None = None
    last_effective_settings: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    @property
    def reviews_remaining(self) -> int:
        return max(0, self.review_limit - self.reviews_used)

    @property
    def latest_recoverable_commit(self) -> str:
        """Latest completed submission if one exists, otherwise the pinned base."""
        return self.current_submission or self.base_commit

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskState":
        if not isinstance(data, dict):
            raise StateError("state.json must contain a JSON object.")
        if data.get("schema_version") != SCHEMA_VERSION:
            raise StateError(
                f"Unsupported state schema_version: {data.get('schema_version')!r}"
            )
        coder = RoleConfig.from_dict(data.get("coder"), "coder")
        reviewer = RoleConfig.from_dict(data.get("reviewer"), "reviewer")
        next_actor = data.get("next_actor")
        if next_actor not in ("CODER", "REVIEWER"):
            raise StateError(f"Invalid next_actor in state.json: {next_actor!r}")
        review_limit = data.get("review_limit")
        reviews_used = data.get("reviews_used")
        if not isinstance(review_limit, int) or review_limit < 1:
            raise StateError(f"Invalid review_limit in state.json: {review_limit!r}")
        if not isinstance(reviews_used, int) or reviews_used < 0:
            raise StateError(f"Invalid reviews_used in state.json: {reviews_used!r}")

        return cls(
            schema_version=SCHEMA_VERSION,
            task_id=str(data["task_id"]),
            original_project=str(data["original_project"]),
            base_commit=str(data["base_commit"]),
            coder=coder,
            reviewer=reviewer,
            review_limit=review_limit,
            reviews_used=reviews_used,
            invocation_timeout=data.get("invocation_timeout"),
            status_path=data.get("status_path"),
            next_actor=next_actor,
            coder_session_id=data.get("coder_session_id"),
            coder_turns_completed=int(data.get("coder_turns_completed", 0)),
            coder_discussion_offset=max(0, int(data.get("coder_discussion_offset", 0))),
            current_submission=data.get("current_submission"),
            previous_submission=data.get("previous_submission"),
            submission_count=int(data.get("submission_count", 0)),
            last_outcome=data.get("last_outcome"),
            last_actor=data.get("last_actor"),
            last_error=data.get("last_error"),
            last_review_verdict=data.get("last_review_verdict"),
            last_review_submission=data.get("last_review_submission"),
            last_review_report=data.get("last_review_report"),
            last_question_text=data.get("last_question_text"),
            needs_restore=bool(data.get("needs_restore", False)),
            termination_uncertain=bool(data.get("termination_uncertain", False)),
            active_invocation=data.get("active_invocation"),
            last_effective_settings=dict(data.get("last_effective_settings") or {}),
        )


def local_timestamp() -> str:
    """Return an unambiguous local date, time, and UTC offset."""
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def short_sha(sha: str | None) -> str:
    if not sha:
        return "none"
    return sha[:12]


def atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 text via a sibling temporary file, fsync, and atomic replace.

    On Windows, `os.replace` raises `PermissionError` if another process (such as
    `coordinator inspect` or `coordinator stop`) has the destination file open
    for reading at that exact moment. Retry briefly unless the destination itself
    is a directory.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(_WIN_IO_RETRIES):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if path.is_dir() or attempt == _WIN_IO_RETRIES - 1:
                    raise
                time.sleep(_WIN_IO_RETRY_DELAY)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def save_state(paths: TaskPaths, state: TaskState) -> None:
    payload = json.dumps(state.to_dict(), indent=2, sort_keys=False) + "\n"
    atomic_write_text(paths.state_file, payload)


def load_state(paths: TaskPaths) -> TaskState:
    if not paths.state_file.exists():
        if is_finalized_task(paths):
            raise StateError(
                "Task has already been explicitly accepted and cleaned up. "
                "Only specification.md and final-evaluation.md remain."
            )
        raise StateError(f"Task state record not found: {paths.state_file}")
    raw: str | None = None
    last_exc: OSError | None = None
    for attempt in range(_WIN_IO_RETRIES):
        try:
            raw = paths.state_file.read_text(encoding="utf-8")
            break
        except PermissionError as exc:
            last_exc = exc
            if attempt == _WIN_IO_RETRIES - 1:
                break
            time.sleep(_WIN_IO_RETRY_DELAY)
        except OSError as exc:
            raise StateError(f"Could not read task state {paths.state_file}: {exc}") from exc
    if raw is None:
        raise StateError(f"Could not read task state {paths.state_file}: {last_exc}") from last_exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise StateError(f"Could not parse task state {paths.state_file}: {exc}") from exc
    return TaskState.from_dict(data)


def is_finalized_task(paths: TaskPaths) -> bool:
    """A partial deletion of internal/ can remove state before cleanup finishes."""
    if paths.state_file.exists():
        return False
    if not (paths.final_spec_file.is_file() and paths.final_evaluation_file.is_file()):
        return False
    remaining = [p.name for p in paths.root.iterdir() if p.name in TASK_MANAGED_SUBDIRS]
    if remaining:
        raise StateError(
            "Final documents exist but cleanup is incomplete and state is missing. "
            f"Inspect remaining task folders manually: {', '.join(remaining)}"
        )
    return True


def append_discussion(paths: TaskPaths, heading: str, body: str) -> None:
    """Append one completed exchange or supervisor clarification to discussion.md."""
    paths.discussion_file.parent.mkdir(parents=True, exist_ok=True)
    prefix = "\n\n" if paths.discussion_file.exists() and paths.discussion_file.stat().st_size > 0 else ""
    entry = f"{prefix}## {heading}\n\n{body.rstrip()}\n"
    with open(paths.discussion_file, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(entry)
        fh.flush()
        os.fsync(fh.fileno())


def read_discussion(paths: TaskPaths) -> str:
    if not paths.discussion_file.exists():
        return ""
    return paths.discussion_file.read_text(encoding="utf-8")


def _path_is_within(candidate: Path, parent: Path) -> bool:
    try:
        candidate.resolve(strict=False).relative_to(parent.resolve(strict=False))
        return True
    except ValueError:
        return False


def validate_status_path(
    status_path: Path,
    original_project: Path,
    task_root: Path,
    spec_source: Path | None = None,
) -> Path:
    """Ensure the status display destination cannot overwrite protected files."""
    resolved = status_path.resolve(strict=False)
    if _path_is_within(resolved, original_project):
        raise StateError(
            f"status_path {resolved} must not be inside the original project {original_project}."
        )
    if _path_is_within(resolved, task_root):
        raise StateError(
            f"status_path {resolved} must not be inside the task directory {task_root}."
        )
    if spec_source is not None and resolved == spec_source.resolve(strict=False):
        raise StateError(
            f"status_path {resolved} must not overwrite the specification file."
        )
    _check_status_file(resolved)
    return resolved


def _check_status_file(path: Path) -> None:
    """Check ownership only. The note never supplies task state."""
    if _is_reparse_or_symlink(path) or path.resolve() != path.absolute():
        raise StateError(f"Refusing redirected status path: {path}")
    try:
        with path.open("rb") as note:
            marker = STATUS_MARKER.encode("utf-8")
            header = note.read(len(marker) + 3).removeprefix(b"\xef\xbb\xbf")
    except FileNotFoundError:
        return
    except OSError as exc:
        raise StateError(f"Cannot inspect status note {path}: {exc}") from exc
    if header and not header.startswith(marker):
        raise StateError(f"Refusing to overwrite unmarked status note: {path}")


class StatusWriter:
    """Best-effort one-way Markdown status display.

    Status writes are deliberately non-authoritative: if the file is deleted it
    may be recreated on the next event; if writing fails, the run carries on.
    """

    def __init__(self, path: Path | None, task_label: str) -> None:
        self.path = path
        self.task_label = task_label
        self._recent_events: list[str] = []

    def update(
        self,
        state: TaskState,
        *,
        activity: str,
        active_participant: str | None,
        event_note: str | None = None,
    ) -> None:
        if self.path is None:
            return
        stamp = local_timestamp()
        if event_note:
            self._recent_events.append(f"- `{stamp}` — {event_note}")
            self._recent_events = self._recent_events[-8:]

        if state.current_submission:
            sub_display = f"`{short_sha(state.current_submission)}` (`{state.current_submission}`)"
        else:
            sub_display = f"None yet (base `{short_sha(state.base_commit)}`)"

        if state.last_review_verdict and state.last_review_submission:
            latest_review = (
                f"{state.last_review_verdict} on `{short_sha(state.last_review_submission)}`"
            )
        else:
            latest_review = "None completed"

        active_display = active_participant if active_participant else "None"
        lines = [
            STATUS_MARKER,
            f"# {self.task_label}",
            "",
            f"**Activity** — {activity}",
            f"**Active participant** — {active_display}",
            "",
            "| Item | Value |",
            "|---|---|",
            f"| Reviews | {state.reviews_used} spent · {state.reviews_remaining} remaining · {state.review_limit} authorized |",
            f"| Latest submission | {sub_display} |",
            f"| Latest completed review | {latest_review} |",
            f"| Last update | {stamp} |",
        ]
        if state.termination_uncertain:
            lines.extend(["", "> **Warning:** Previous process termination is unconfirmed. Task is blocked until verified."])
        if self._recent_events:
            lines.extend(["", "## Recent events", "", *self._recent_events])

        self._write("\n".join(lines) + "\n")

    def clear(self) -> None:
        self._write(f"{STATUS_MARKER}\n# {self.task_label}\n\nNo active task (accepted at {local_timestamp()}).\n")

    def _write(self, content: str) -> None:
        if self.path is None:
            return
        try:
            _check_status_file(self.path)
            atomic_write_text(self.path, content)
        except (OSError, StateError) as exc:
            print(f"[coordinator] warning: could not update status note {self.path}: {exc}", file=sys.stderr)


def _is_reparse_or_symlink(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def checked_files(root: Path) -> Iterator[Path]:
    """Never descend into a link or silently skip an unreadable directory."""
    if _is_reparse_or_symlink(root):
        raise StateError(f"Unsupported link or junction: {root}")
    pending = [root]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_symlink() or entry.is_junction():
                    raise StateError(f"Unsupported link or junction: {entry.path}")
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                else:
                    yield Path(entry.path)


def _handle_remove_readonly(func: Any, path: str, exc: BaseException) -> None:
    # Git packfiles and objects on Windows are often marked read-only.
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        raise exc


def safe_rmtree_within(target: Path, allowed_parent: Path) -> None:
    """Remove `target` only if it lives strictly inside `allowed_parent` and is not a link.

    Refuses to follow symlinks or Windows junctions so cleanup can never escape
    the task directory into unrelated user work.
    """
    try:
        target.lstat()
    except FileNotFoundError:
        return
    if _is_reparse_or_symlink(target):
        raise StateError(f"Refusing to remove link or junction: {target}")

    resolved_parent = allowed_parent.resolve(strict=True)
    resolved_target = target.resolve(strict=True)
    if resolved_target == resolved_parent:
        raise StateError(f"Refusing to remove parent directory itself: {target}")
    try:
        resolved_target.relative_to(resolved_parent)
    except ValueError as exc:
        raise StateError(
            f"Refusing to remove {resolved_target} outside allowed root {resolved_parent}"
        ) from exc

    # Finish checking the entire tree before deleting anything.
    for _ in checked_files(resolved_target):
        pass

    shutil.rmtree(resolved_target, onexc=_handle_remove_readonly)


def build_final_evaluation_report(
    state: TaskState,
    *,
    integration_note: str,
    accepted_at: str,
) -> str:
    """Construct the durable final evaluation document preserved on acceptance."""
    reviewer_report = (state.last_review_report or "").rstrip()
    return "\n".join(
        [
            f"# Final Evaluation Report — {state.task_id}",
            "",
            "## Task Summary",
            "",
            f"- **Task ID:** `{state.task_id}`",
            f"- **Original project:** `{state.original_project}`",
            f"- **Pinned base commit:** `{state.base_commit}`",
            f"- **Approved submission commit:** `{state.last_review_submission}`",
            f"- **Reviews spent / authorized:** {state.reviews_used} / {state.review_limit}",
            f"- **Coder role:** `{state.coder.harness}`"
            + (f" (model: `{state.coder.model}`)" if state.coder.model else "")
            + (f" (effort: `{state.coder.effort}`)" if state.coder.effort else ""),
            f"- **Reviewer role:** `{state.reviewer.harness}`"
            + (f" (model: `{state.reviewer.model}`)" if state.reviewer.model else "")
            + (f" (effort: `{state.reviewer.effort}`)" if state.reviewer.effort else ""),
            f"- **Accepted at:** {accepted_at}",
            "",
            "## Supervisor's Integration, Verification, and Acceptance Note",
            "",
            integration_note.rstrip(),
            "",
            "## Reviewer's Final Approved Report (Preserved Verbatim)",
            "",
            reviewer_report,
            "",
        ]
    )
