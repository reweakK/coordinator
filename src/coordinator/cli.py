"""Command-line interface for the implementation coordinator.

Writes one machine-readable JSON summary to stdout and concise diagnostics to
stderr. Exit code 0 indicates a clean coordinator handoff or completed action;
exit code 1 indicates operational failure, timeout, unconfirmed stop, or error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .git_ops import GitError
from .harnesses import HarnessError
from .loop import (
    CoordinatorError,
    accept_task,
    continue_task,
    inspect_task,
    start_task,
    stop_task,
)
from .state import RoleConfig, StateError


def _parse_int_setting(name: str, value: Any, *, allow_none: bool = False) -> int | None:
    if value is None:
        if allow_none:
            return None
        raise CoordinatorError(f"{name} must be an integer, not null.")
    if isinstance(value, bool) or not isinstance(value, int):
        raise CoordinatorError(f"{name} must be an integer, got {value!r}.")
    return value


def _load_settings_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CoordinatorError(f"Settings file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CoordinatorError(f"Could not parse settings file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CoordinatorError(f"Settings file {path} must contain a JSON object.")
    return data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coordinator",
        description="Coordinate an independent Coder and Reviewer on an isolated Git copy of a project.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="Create a new task and run until handoff to the supervisor.")
    p_start.add_argument("--project", required=True, type=Path, help="Path to original Git project root.")
    p_start.add_argument("--spec", required=True, type=Path, help="Path to agreed specification Markdown file.")
    p_start.add_argument("--task", required=True, type=Path, help="Dedicated directory for this task (must be new/empty).")
    p_start.add_argument("--settings", required=True, type=Path, help="Path to role settings JSON file.")
    p_start.add_argument("--review-limit", type=int, default=None, help="Override authorized review limit (default: 5).")
    p_start.add_argument("--status-path", type=Path, default=None, help="Override optional Markdown status note path.")
    p_start.add_argument("--timeout", type=int, default=None, help="Override optional per-invocation timeout in seconds.")

    p_inspect = sub.add_parser("inspect", help="Inspect current task records, submission, and safe next actions.")
    p_inspect.add_argument("--task", required=True, type=Path, help="Path to task directory.")

    p_stop = sub.add_parser("stop", help="Request prompt termination of an active run.")
    p_stop.add_argument("--task", required=True, type=Path, help="Path to task directory.")
    p_stop.add_argument("--wait", type=float, default=10.0, help="Seconds to wait for confirmed termination (default: 10).")

    p_cont = sub.add_parser("continue", help="Continue a stopped, escalated, exhausted, or reopened task.")
    p_cont.add_argument("--task", required=True, type=Path, help="Path to task directory.")
    p_cont.add_argument("--instructions", type=Path, default=None, help="Markdown file with the supervisor's clarification or instruction.")
    p_cont.add_argument("--extra-reviews", type=int, default=0, help="Additional review rounds authorized by the supervisor.")
    p_cont.add_argument("--reopen", action="store_true", help="Explicitly return an approved task to the coder with --instructions.")
    p_cont.add_argument(
        "--confirm-terminated",
        action="store_true",
        help="Confirm no previous invocation process remains after uncertain termination.",
    )

    p_accept = sub.add_parser("accept", help="Explicitly accept an approved submission, preserve final docs, and clean up.")
    p_accept.add_argument("--task", required=True, type=Path, help="Path to task directory.")
    p_accept.add_argument("--submission", required=True, help="Exact full 40-character commit ID of the approved submission.")
    p_accept.add_argument("--note", required=True, type=Path, help="Path to the supervisor's integration and verification note.")

    return parser


def _exit_code_for_result(command: str, result: dict[str, Any]) -> int:
    if command in ("start", "continue"):
        outcome = result.get("outcome")
        if outcome in ("approved", "escalated", "review_limit_reached", "stopped"):
            return 0
        return 1
    if command == "stop":
        return 0 if result.get("stop_status") != "stop_requested_unconfirmed" else 1
    if command == "accept":
        return 0 if result.get("cleanup_complete", False) else 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "start":
            settings = _load_settings_file(args.settings)
            coder = RoleConfig.from_dict(settings.get("coder"), "coder")
            reviewer = RoleConfig.from_dict(settings.get("reviewer"), "reviewer")

            review_limit = (
                args.review_limit
                if args.review_limit is not None
                else _parse_int_setting("review_limit", settings.get("review_limit", 5))
            )
            raw_timeout = (
                args.timeout
                if args.timeout is not None
                else settings.get("invocation_timeout", settings.get("timeout"))
            )
            timeout = _parse_int_setting("invocation_timeout", raw_timeout, allow_none=True)

            raw_status = args.status_path
            if raw_status is None and settings.get("status_path"):
                # Resolve relative status_path from the settings file's parent directory.
                sp = Path(settings["status_path"])
                raw_status = sp if sp.is_absolute() else (args.settings.resolve().parent / sp)

            result = start_task(
                original_project=args.project,
                spec_path=args.spec,
                task_dir=args.task,
                coder=coder,
                reviewer=reviewer,
                review_limit=review_limit,
                status_path=raw_status,
                invocation_timeout=timeout,
            )
        elif args.command == "inspect":
            result = inspect_task(args.task)
        elif args.command == "stop":
            result = stop_task(args.task, wait_seconds=args.wait)
        elif args.command == "continue":
            result = continue_task(
                task_dir=args.task,
                instructions_path=args.instructions,
                extra_reviews=args.extra_reviews,
                reopen=args.reopen,
                confirm_terminated=args.confirm_terminated,
            )
        elif args.command == "accept":
            result = accept_task(
                task_dir=args.task,
                submission=args.submission,
                note_path=args.note,
            )
        else:
            raise CoordinatorError(f"Unknown command: {args.command}")
    except (CoordinatorError, StateError, GitError, HarnessError, ValueError, OSError) as exc:
        err = {"outcome": "error", "error": str(exc)}
        print(json.dumps(err, indent=2))
        print(f"[coordinator] error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return _exit_code_for_result(args.command, result)
