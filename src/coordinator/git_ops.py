"""Git isolation, submission capture, fresh review checkouts, and restoration.

Design choice for G8 (protecting saved submissions from subsequent coder edits):
The coordinator keeps its authoritative Git directory (`internal/git`) OUTSIDE
the coder's writable `workspace/`. The coder edits plain working files in
`workspace/` with no `.git` inside it, so neither native file edits nor sandboxed
commands run by the coder can overwrite, prune, or rewrite saved submissions.

For each review, the coordinator clones a fresh, detached, read-only Git
repository (`review/`) from `internal/git` so the reviewer has full Git history
and exact committed files with zero ignored helpers or stray artifacts.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

from .state import StateError, checked_files, safe_rmtree_within

HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class GitError(RuntimeError):
    """Raised when a required Git invariant or command fails."""


@dataclass(frozen=True)
class SubmissionResult:
    commit: str
    changed: bool


@dataclass(frozen=True)
class ReviewCheckout:
    review_dir: Path
    submission_commit: str
    comparison_commit: str
    base_commit: str
    manifest: dict[str, str]


def find_git_executable() -> Path:
    """Locate Git on PATH, via COORDINATOR_GIT, or in standard Windows installs."""
    override = os.environ.get("COORDINATOR_GIT")
    if override:
        candidate = Path(override)
        if candidate.is_file():
            return candidate
        raise GitError(f"COORDINATOR_GIT points to a missing file: {candidate}")

    on_path = shutil.which("git")
    if on_path:
        return Path(on_path)

    if os.name == "nt":
        candidates: list[Path] = []
        for env_var in ("ProgramFiles", "ProgramFiles(x86)"):
            base = os.environ.get(env_var)
            if base:
                candidates.append(Path(base) / "Git" / "cmd" / "git.exe")
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            local_root = Path(local_app)
            candidates.append(local_root / "Programs" / "Git" / "cmd" / "git.exe")
            gh_desktop = local_root / "GitHubDesktop"
            if gh_desktop.is_dir():
                for app_dir in sorted(gh_desktop.glob("app-*"), reverse=True):
                    candidates.append(app_dir / "resources" / "app" / "git" / "cmd" / "git.exe")
        for candidate in candidates:
            if candidate.is_file():
                return candidate

    raise GitError(
        "Git executable not found on PATH (or standard Windows locations). "
        "Install Git or set COORDINATOR_GIT to the full path of git.exe."
    )


def _clean_git_env() -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith("GIT_")
    }
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_ALLOW_PROTOCOL"] = "file"
    # Prevent reading arbitrary user global hooks/aliases that might interfere,
    # while keeping normal local repo operations predictable.
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    return env


def run_git(
    args: list[str],
    *,
    cwd: Path | None = None,
    git_exe: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    exe = git_exe or find_git_executable()
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            [str(exe), *args],
            cwd=str(cwd) if cwd is not None else None,
            env=_clean_git_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
            timeout=120,
        )
    except OSError as exc:
        raise GitError(f"Failed to execute Git ({exe}): {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"Git command timed out: {' '.join(args)}") from exc

    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise GitError(f"Git failed ({' '.join(args)}): {detail}")
    return proc


def resolve_project_base_commit(original_project: Path, *, git_exe: Path | None = None) -> str:
    """Resolve and validate the exact local HEAD commit of `original_project`.

    Never modifies `original_project` and ignores staged, unstaged, ignored,
    and untracked files.
    """
    if not original_project.is_dir():
        raise GitError(f"Original project directory does not exist: {original_project}")

    top_proc = run_git(
        ["-C", str(original_project), "rev-parse", "--show-toplevel"],
        git_exe=git_exe,
        check=False,
    )
    if top_proc.returncode != 0:
        raise GitError(
            f"Original project is not a Git repository: {original_project} "
            f"({top_proc.stderr.strip()})"
        )
    top_resolved = Path(top_proc.stdout.strip()).resolve()
    if top_resolved != original_project.resolve():
        raise GitError(
            f"Original project path ({original_project.resolve()}) must be the Git repository root "
            f"({top_resolved})."
        )

    head_proc = run_git(
        ["-C", str(original_project), "rev-parse", "--verify", "HEAD^{commit}"],
        git_exe=git_exe,
        check=False,
    )
    if head_proc.returncode != 0:
        raise GitError(
            f"Original project has no commits yet ({original_project}). "
            "Create an initial commit for the baseline before delegating."
        )
    sha = head_proc.stdout.strip()
    if not HEX_SHA_RE.match(sha):
        raise GitError(f"Unexpected commit identifier from original project: {sha!r}")
    return sha


def _strip_hooks(git_dir: Path) -> None:
    hooks_dir = git_dir / "hooks"
    if hooks_dir.is_dir():
        shutil.rmtree(hooks_dir, ignore_errors=True)


def _sync_task_ref_and_index(git_dir: Path, commit: str, *, git_exe: Path | None = None) -> None:
    """Point `refs/heads/task`, `HEAD`, and the index cleanly at `commit`."""
    run_git(["--git-dir", str(git_dir), "update-ref", "refs/heads/task", commit], git_exe=git_exe)
    run_git(["--git-dir", str(git_dir), "symbolic-ref", "HEAD", "refs/heads/task"], git_exe=git_exe)
    run_git(["--git-dir", str(git_dir), "read-tree", commit], git_exe=git_exe)


def _check_commit_links(git_dir: Path, commit: str, git_exe: Path | None) -> None:
    # Windows Git may materialize a tracked symlink as a plain text file.
    tree = run_git(["--git-dir", str(git_dir), "ls-tree", "-rz", commit], git_exe=git_exe)
    for entry in tree.stdout.split("\0"):
        if entry.startswith("120000 "):
            path = entry.partition("\t")[2]
            raise GitError(f"Unsupported tracked symlink: {path}")


def _check_workspace_links(workspace: Path) -> None:
    try:
        for _ in checked_files(workspace):
            pass
    except (OSError, StateError) as exc:
        raise GitError(f"Cannot safely use workspace: {exc}") from exc


def _clone_detached_clean(
    git_dir: Path,
    commit: str,
    destination: Path,
    *,
    git_exe: Path | None = None,
) -> None:
    """Shared fresh-checkout procedure used for both review and authorized restoration.

    Cloning freshly from `git_dir` eliminates ignored helpers, untracked files,
    and nested repositories that ordinary `git reset` / `git status` can miss.
    """
    _check_commit_links(git_dir, commit, git_exe)
    run_git(
        [
            "clone",
            "--no-local",
            "--no-hardlinks",
            "--no-checkout",
            "--quiet",
            str(git_dir),
            str(destination),
        ],
        git_exe=git_exe,
    )
    _strip_hooks(destination / ".git")
    run_git(["-C", str(destination), "remote", "remove", "origin"], git_exe=git_exe, check=False)
    run_git(["-C", str(destination), "checkout", "-q", "--detach", commit], git_exe=git_exe)
    head = run_git(
        ["-C", str(destination), "rev-parse", "--verify", "HEAD^{commit}"],
        git_exe=git_exe,
    ).stdout.strip()
    if head != commit:
        raise GitError(f"Prepared checkout HEAD mismatch: expected {commit}, got {head}.")
    status = run_git(
        ["--no-optional-locks", "-C", str(destination), "status", "--porcelain", "--ignored"],
        git_exe=git_exe,
    ).stdout.strip()
    if status:
        raise GitError(f"Prepared checkout is not clean:\n{status}")


def init_task_repository(
    original_project: Path,
    base_commit: str,
    git_dir: Path,
    workspace_dir: Path,
    *,
    git_exe: Path | None = None,
) -> None:
    """Create an independent task Git store and populate the coder workspace at `base_commit`.

    Uses `--bare --no-local --no-hardlinks` so the task repository owns its own
    objects with no borrowed object store and no remote back to the original.
    """
    if git_dir.exists():
        raise GitError(f"Task Git directory already exists: {git_dir}")
    if workspace_dir.exists() and any(workspace_dir.iterdir()):
        raise GitError(f"Task workspace is not empty: {workspace_dir}")

    git_dir.parent.mkdir(parents=True, exist_ok=True)
    run_git(
        [
            "clone",
            "--bare",
            "--no-local",
            "--no-hardlinks",
            "--quiet",
            str(original_project),
            str(git_dir),
        ],
        git_exe=git_exe,
    )
    _strip_hooks(git_dir)

    # Remove origin remote so nothing in the task can push to or follow the original.
    run_git(["--git-dir", str(git_dir), "remote", "remove", "origin"], git_exe=git_exe, check=False)

    # Verify the pinned commit is present in our independent object store.
    verify_commit_exists(git_dir, base_commit, git_exe=git_exe)
    _check_commit_links(git_dir, base_commit, git_exe)

    # Keep only the task's own refs (`base` and `task`), avoiding unrelated moving branches.
    refs_proc = run_git(
        ["--git-dir", str(git_dir), "for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes"],
        git_exe=git_exe,
    )
    run_git(["--git-dir", str(git_dir), "update-ref", "refs/heads/base", base_commit], git_exe=git_exe)
    run_git(["--git-dir", str(git_dir), "update-ref", "refs/heads/task", base_commit], git_exe=git_exe)
    run_git(["--git-dir", str(git_dir), "symbolic-ref", "HEAD", "refs/heads/task"], git_exe=git_exe)
    for ref in refs_proc.stdout.splitlines():
        ref = ref.strip()
        if ref and ref not in ("refs/heads/base", "refs/heads/task"):
            run_git(["--git-dir", str(git_dir), "update-ref", "-d", ref], git_exe=git_exe, check=False)

    # Convert to non-bare gitdir (used explicitly with --git-dir and --work-tree).
    run_git(["--git-dir", str(git_dir), "config", "core.bare", "false"], git_exe=git_exe)
    _sync_task_ref_and_index(git_dir, base_commit, git_exe=git_exe)

    # Populate clean working tree in workspace_dir with no `.git` inside it.
    workspace_dir.mkdir(parents=True, exist_ok=True)
    run_git(
        [
            "--git-dir",
            str(git_dir),
            "--work-tree",
            str(workspace_dir),
            "checkout-index",
            "-a",
            "-f",
        ],
        git_exe=git_exe,
    )


def verify_commit_exists(git_dir: Path, sha: str, *, git_exe: Path | None = None) -> None:
    if not HEX_SHA_RE.match(sha):
        raise GitError(f"Invalid full Git commit ID: {sha!r}")
    proc = run_git(
        ["--git-dir", str(git_dir), "rev-parse", "--verify", f"{sha}^{{commit}}"],
        git_exe=git_exe,
        check=False,
    )
    if proc.returncode != 0 or proc.stdout.strip() != sha:
        raise GitError(
            f"Pinned commit {sha} could not be verified in task repository {git_dir}."
        )


def capture_submission(
    git_dir: Path,
    workspace_dir: Path,
    parent_commit: str,
    message: str,
    *,
    git_exe: Path | None = None,
) -> SubmissionResult:
    """Capture workspace changes into `git_dir` as a new commit, or reuse `parent_commit`.

    Respects project `.gitignore` rules, captures additions/modifications/deletions,
    and never leaves a partial commit behind if Git fails.
    """
    verify_commit_exists(git_dir, parent_commit, git_exe=git_exe)
    if not workspace_dir.is_dir():
        raise GitError(f"Coder workspace directory is missing: {workspace_dir}")
    _check_workspace_links(workspace_dir)

    # Reconcile HEAD and index cleanly to parent_commit before staging.
    _sync_task_ref_and_index(git_dir, parent_commit, git_exe=git_exe)

    # Stage all intentional working tree changes (additions, edits, deletions).
    run_git(
        ["--git-dir", str(git_dir), "--work-tree", str(workspace_dir), "add", "-A"],
        git_exe=git_exe,
    )

    diff_check = run_git(
        ["--git-dir", str(git_dir), "diff", "--cached", "--quiet", parent_commit],
        git_exe=git_exe,
        check=False,
    )
    if diff_check.returncode == 0:
        return SubmissionResult(commit=parent_commit, changed=False)
    if diff_check.returncode != 1:
        raise GitError(
            f"Could not determine staged diff against {parent_commit}: {diff_check.stderr.strip()}"
        )

    run_git(
        [
            "-c",
            "user.name=Coordinator",
            "-c",
            "user.email=coordinator@local.invalid",
            "--git-dir",
            str(git_dir),
            "--work-tree",
            str(workspace_dir),
            "commit",
            "--no-verify",
            "-q",
            "-m",
            message,
        ],
        git_exe=git_exe,
    )
    new_sha = run_git(
        ["--git-dir", str(git_dir), "rev-parse", "--verify", "HEAD^{commit}"],
        git_exe=git_exe,
    ).stdout.strip()
    if not HEX_SHA_RE.match(new_sha) or new_sha == parent_commit:
        raise GitError(f"Failed to verify newly created submission commit (got {new_sha!r}).")
    verify_commit_exists(git_dir, new_sha, git_exe=git_exe)
    return SubmissionResult(commit=new_sha, changed=True)


def compute_diff(
    git_dir: Path,
    old_commit: str,
    new_commit: str,
    *,
    git_exe: Path | None = None,
) -> str:
    """Compute the incremental unified diff between two commits in `git_dir`."""
    verify_commit_exists(git_dir, old_commit, git_exe=git_exe)
    verify_commit_exists(git_dir, new_commit, git_exe=git_exe)
    if old_commit == new_commit:
        return ""
    proc = run_git(
        ["--git-dir", str(git_dir), "diff", "--no-ext-diff", old_commit, new_commit],
        git_exe=git_exe,
    )
    return proc.stdout


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_directory_manifest(root: Path) -> dict[str, str]:
    """Compute relative-path -> SHA-256 hashes for all files in `root` (including `.git`)."""
    return {p.relative_to(root).as_posix(): _hash_file(p) for p in checked_files(root)}


def prepare_review_checkout(
    git_dir: Path,
    *,
    submission_commit: str,
    comparison_commit: str,
    base_commit: str,
    review_dir: Path,
    task_root: Path,
    git_exe: Path | None = None,
) -> ReviewCheckout:
    """Create a fresh, verified, detached Git checkout for an independent review.

    Because the checkout is cloned freshly from `git_dir`, ignored helpers and
    untracked workspace artifacts cannot contaminate the tested code.
    """
    verify_commit_exists(git_dir, submission_commit, git_exe=git_exe)
    verify_commit_exists(git_dir, comparison_commit, git_exe=git_exe)
    verify_commit_exists(git_dir, base_commit, git_exe=git_exe)

    safe_rmtree_within(review_dir, task_root)

    _clone_detached_clean(git_dir, submission_commit, review_dir, git_exe=git_exe)

    # Verify history and clean tree from inside the review checkout itself.
    verify_review_checkout_history(
        review_dir,
        submission_commit=submission_commit,
        comparison_commit=comparison_commit,
        base_commit=base_commit,
        git_exe=git_exe,
    )
    manifest = snapshot_directory_manifest(review_dir)
    return ReviewCheckout(
        review_dir=review_dir,
        submission_commit=submission_commit,
        comparison_commit=comparison_commit,
        base_commit=base_commit,
        manifest=manifest,
    )


def verify_review_checkout_history(
    review_dir: Path,
    *,
    submission_commit: str,
    comparison_commit: str,
    base_commit: str,
    git_exe: Path | None = None,
) -> None:
    """Verify HEAD, comparison history, base history, and clean status of `review_dir`."""
    head = run_git(["-C", str(review_dir), "rev-parse", "--verify", "HEAD^{commit}"], git_exe=git_exe).stdout.strip()
    if head != submission_commit:
        raise GitError(
            f"Review checkout HEAD mismatch: expected {submission_commit}, got {head}."
        )
    for label, expected in (("base", base_commit), ("comparison", comparison_commit)):
        got = run_git(
            ["-C", str(review_dir), "rev-parse", "--verify", f"{expected}^{{commit}}"],
            git_exe=git_exe,
        ).stdout.strip()
        if got != expected:
            raise GitError(f"Review checkout cannot resolve {label} commit {expected}.")

    log_proc = run_git(["-C", str(review_dir), "log", "-n", "5", "--format=%H"], git_exe=git_exe)
    if submission_commit not in log_proc.stdout.splitlines():
        raise GitError("Review checkout Git log does not include the pinned submission.")

    status = run_git(
        ["--no-optional-locks", "-C", str(review_dir), "status", "--porcelain", "--ignored"],
        git_exe=git_exe,
    ).stdout.strip()
    if status:
        raise GitError(f"Review checkout is not clean:\n{status}")


def verify_review_checkout_unmodified(
    checkout: ReviewCheckout,
    *,
    git_exe: Path | None = None,
) -> list[str]:
    """Return a list of integrity violations if `review_dir` changed during review."""
    issues: list[str] = []
    if not checkout.review_dir.is_dir():
        return [f"Review checkout directory disappeared: {checkout.review_dir}"]
    # Check all files, including .git/config, before asking Git to use this checkout.
    try:
        after = snapshot_directory_manifest(checkout.review_dir)
    except (OSError, StateError) as exc:
        return [f"Cannot verify review checkout: {exc}"]
    if after != checkout.manifest:
        before_keys = set(checkout.manifest)
        after_keys = set(after)
        added = sorted(after_keys - before_keys)
        removed = sorted(before_keys - after_keys)
        changed = sorted(k for k in (before_keys & after_keys) if checkout.manifest[k] != after[k])
        if added:
            issues.append(f"Files added inside review checkout: {', '.join(added[:5])}")
        if removed:
            issues.append(f"Files removed inside review checkout: {', '.join(removed[:5])}")
        if changed:
            issues.append(f"Files modified inside review checkout: {', '.join(changed[:5])}")
        return issues
    try:
        verify_review_checkout_history(
            checkout.review_dir,
            submission_commit=checkout.submission_commit,
            comparison_commit=checkout.comparison_commit,
            base_commit=checkout.base_commit,
            git_exe=git_exe,
        )
    except GitError as exc:
        issues.append(str(exc))
    return issues


def restore_workspace_from_commit(
    git_dir: Path,
    target_commit: str,
    workspace_dir: Path,
    *,
    task_root: Path,
    staging_parent: Path,
    git_exe: Path | None = None,
) -> None:
    """Prepare and verify a clean replacement of `workspace_dir` from `target_commit`.

    If preparation or verification fails, `workspace_dir` (including any interrupted
    coder draft) is left completely untouched.
    """
    verify_commit_exists(git_dir, target_commit, git_exe=git_exe)
    if os.path.lexists(workspace_dir):
        _check_workspace_links(workspace_dir)
    staging_parent.mkdir(parents=True, exist_ok=True)
    stage_dir = staging_parent / f"restore-{uuid.uuid4().hex[:10]}"

    try:
        # Step 1: Fresh independent clone + checkout of the exact saved commit
        # (verifies HEAD and a completely clean tree before removing `.git`).
        _clone_detached_clean(git_dir, target_commit, stage_dir, git_exe=git_exe)

        # Step 2: Remove `.git` inside the prepared working tree so the coder workspace
        # stays free of Git administration (G8).
        safe_rmtree_within(stage_dir / ".git", stage_dir)
    except BaseException:
        if stage_dir.exists():
            try:
                safe_rmtree_within(stage_dir, staging_parent)
            except Exception:
                pass
        raise

    # Step 4: Only now replace the interrupted workspace, keeping a rollback path
    # if the final rename fails (for example, due to an open file lock on Windows).
    backup_dir = staging_parent / f"old-workspace-{uuid.uuid4().hex[:10]}"
    moved_old = False
    try:
        if workspace_dir.exists():
            os.replace(workspace_dir, backup_dir)
            moved_old = True
        os.replace(stage_dir, workspace_dir)
    except BaseException as exc:
        if moved_old and backup_dir.exists() and not workspace_dir.exists():
            try:
                os.replace(backup_dir, workspace_dir)
            except OSError:
                pass
        if stage_dir.exists():
            try:
                safe_rmtree_within(stage_dir, staging_parent)
            except Exception:
                pass
        raise GitError(
            f"Could not replace workspace {workspace_dir} with verified restoration: {exc}"
        ) from exc

    # Step 5: Reset coordinator's task ref & index to `target_commit`, then discard old draft.
    _sync_task_ref_and_index(git_dir, target_commit, git_exe=git_exe)

    if moved_old and backup_dir.exists():
        safe_rmtree_within(backup_dir, task_root)
