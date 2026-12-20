"""Real Git integration tests covering isolation, submissions, ignored helpers, and restoration."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coordinator.git_ops import (
    GitError,
    capture_submission,
    compute_diff,
    init_task_repository,
    prepare_review_checkout,
    resolve_project_base_commit,
    restore_workspace_from_commit,
    run_git,
    verify_review_checkout_unmodified,
)


def _git_commit_all(repo: Path, message: str) -> str:
    run_git(["-C", str(repo), "add", "-A"])
    run_git(
        [
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-q",
            "-m",
            message,
        ]
    )
    return run_git(["-C", str(repo), "rev-parse", "HEAD"]).stdout.strip()


class GitOpsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="coord-git-test-"))
        self.original = self.tmp / "original"
        self.original.mkdir()
        run_git(["-C", str(self.original), "init", "-q"])

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _seed_original(self) -> str:
        (self.original / ".gitignore").write_text("helper.ignored.py\nignored_nested/\n", encoding="utf-8")
        (self.original / "exporter.py").write_text(
            "def export(rows):\n    return ['name,value'] + [f'{n},{v}' for n, v in rows]\n",
            encoding="utf-8",
        )
        (self.original / "keep.txt").write_text("base\n", encoding="utf-8")
        return _git_commit_all(self.original, "base commit X")

    def test_no_initial_commit_stops_cleanly(self) -> None:
        with self.assertRaises(GitError) as ctx:
            resolve_project_base_commit(self.original)
        self.assertIn("no commits", str(ctx.exception).lower())

    def test_dirty_original_and_moving_branch_stay_isolated(self) -> None:
        base_sha = self._seed_original()

        # Create staged, unstaged, and untracked personal edits in original project.
        (self.original / "keep.txt").write_text("unstaged personal edit\n", encoding="utf-8")
        (self.original / "staged.txt").write_text("staged personal edit\n", encoding="utf-8")
        run_git(["-C", str(self.original), "add", "staged.txt"])
        (self.original / "notes.txt").write_text("untracked personal note\n", encoding="utf-8")

        resolved = resolve_project_base_commit(self.original)
        self.assertEqual(resolved, base_sha)

        task_root = self.tmp / "task"
        git_dir = task_root / "internal" / "git"
        workspace = task_root / "workspace"
        init_task_repository(self.original, resolved, git_dir, workspace)

        # Workspace must reflect committed base X only, with no `.git` inside workspace.
        self.assertFalse((workspace / ".git").exists())
        self.assertEqual((workspace / "keep.txt").read_text(encoding="utf-8"), "base\n")
        self.assertFalse((workspace / "staged.txt").exists())
        self.assertFalse((workspace / "notes.txt").exists())

        # Advance original branch after task start: task base must not move.
        (self.original / "later.txt").write_text("later commit\n", encoding="utf-8")
        run_git(["-C", str(self.original), "add", "later.txt"])
        later_sha = run_git(
            [
                "-C",
                str(self.original),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-q",
                "-m",
                "later on original",
            ]
        )
        self.assertNotEqual(later_sha.stdout.strip(), base_sha)

        # Personal edits in original are completely untouched.
        self.assertEqual((self.original / "keep.txt").read_text(encoding="utf-8"), "unstaged personal edit\n")
        self.assertEqual((self.original / "notes.txt").read_text(encoding="utf-8"), "untracked personal note\n")
        self.assertEqual((workspace / "keep.txt").read_text(encoding="utf-8"), "base\n")
        self.assertFalse((workspace / "later.txt").exists())

    def test_submission_add_edit_delete_unchanged_and_ignored_helper(self) -> None:
        base_sha = self._seed_original()
        task_root = self.tmp / "task"
        git_dir = task_root / "internal" / "git"
        workspace = task_root / "workspace"
        review_dir = task_root / "review"
        staging = task_root / "internal" / "run"
        init_task_repository(self.original, base_sha, git_dir, workspace)

        # Coder adds a file, edits exporter, deletes keep.txt, AND leaves an ignored helper + ignored nested repo.
        (workspace / "exporter.py").write_text(
            "def export(rows):\n    return ['full_name,score'] + [f'{n},{v}' for n, v in rows]\n",
            encoding="utf-8",
        )
        (workspace / "added.py").write_text("VALUE = 42\n", encoding="utf-8")
        (workspace / "keep.txt").unlink()
        (workspace / "helper.ignored.py").write_text("SECRET_FIX = True\n", encoding="utf-8")
        nested = workspace / "ignored_nested"
        nested.mkdir()
        run_git(["-C", str(nested), "init", "-q"])
        (nested / "nested.txt").write_text("nested\n", encoding="utf-8")

        sub_a = capture_submission(git_dir, workspace, base_sha, "Submission 1")
        self.assertTrue(sub_a.changed)
        self.assertNotEqual(sub_a.commit, base_sha)

        # Unchanged submission reuses the exact commit and produces an empty diff.
        sub_a_repeat = capture_submission(git_dir, workspace, sub_a.commit, "Counterargument")
        self.assertFalse(sub_a_repeat.changed)
        self.assertEqual(sub_a_repeat.commit, sub_a.commit)
        self.assertEqual(compute_diff(git_dir, sub_a.commit, sub_a_repeat.commit), "")

        # Review checkout must have additions/edits/deletions, full history, and ZERO ignored helpers.
        checkout = prepare_review_checkout(
            git_dir,
            submission_commit=sub_a.commit,
            comparison_commit=base_sha,
            base_commit=base_sha,
            review_dir=review_dir,
            task_root=task_root,
        )
        self.assertTrue((review_dir / "added.py").is_file())
        self.assertFalse((review_dir / "keep.txt").exists())
        self.assertFalse((review_dir / "helper.ignored.py").exists())
        self.assertFalse((review_dir / "ignored_nested").exists())
        self.assertEqual(verify_review_checkout_unmodified(checkout), [])

        # Tampering with review checkout must be detected immediately (G2/G4).
        (review_dir / "added.py").write_text("VALUE = 999\n", encoding="utf-8")
        with mock.patch("coordinator.git_ops.run_git") as git:
            issues = verify_review_checkout_unmodified(checkout)
            git.assert_not_called()
        self.assertTrue(issues)

        # Restore workspace from sub_a: must discard ignored helper, ignored nested repo, and draft edits.
        (workspace / "draft_edit.py").write_text("half-written\n", encoding="utf-8")
        restore_workspace_from_commit(
            git_dir,
            sub_a.commit,
            workspace,
            task_root=task_root,
            staging_parent=staging,
        )
        self.assertFalse((workspace / "draft_edit.py").exists())
        self.assertFalse((workspace / "helper.ignored.py").exists())
        self.assertFalse((workspace / "ignored_nested").exists())
        self.assertFalse((workspace / ".git").exists())
        self.assertTrue((workspace / "added.py").is_file())
        self.assertFalse((workspace / "keep.txt").exists())

    def test_tracked_symlink_refused_even_when_git_uses_plain_files(self) -> None:
        self._seed_original()
        git = ["-C", str(self.original)]
        # Record the link in Git without needing a Windows symlink privilege.
        blob = run_git([*git, "rev-parse", "HEAD:keep.txt"]).stdout.strip()
        run_git([*git, "update-index", "--add", "--cacheinfo", f"120000,{blob},shortcut"])
        run_git([*git, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "link"])
        base = resolve_project_base_commit(self.original)
        with self.assertRaisesRegex(GitError, "shortcut"):
            init_task_repository(self.original, base, self.tmp / "git", self.tmp / "workspace")
        self.assertFalse((self.tmp / "workspace").exists())

    def test_junction_refused_before_staging_review_or_restore(self) -> None:
        import _winapi

        base = self._seed_original()
        root = self.tmp / "task"
        git_dir = root / "internal" / "git"
        workspace = root / "workspace"
        init_task_repository(self.original, base, git_dir, workspace)
        checkout = prepare_review_checkout(
            git_dir, submission_commit=base, comparison_commit=base, base_commit=base,
            review_dir=root / "review", task_root=root,
        )
        for folder in (workspace, checkout.review_dir):
            package = folder / "package"
            package.mkdir()
            _winapi.CreateJunction(str(package), str(folder / "dependency"))
        with self.assertRaisesRegex(GitError, "dependency"):
            capture_submission(git_dir, workspace, base, "test")
        with self.assertRaisesRegex(GitError, "dependency"):
            restore_workspace_from_commit(
                git_dir, base, workspace, task_root=root, staging_parent=git_dir.parent / "run",
            )
        self.assertTrue((workspace / "dependency").is_junction())
        with mock.patch("coordinator.git_ops.run_git") as git:
            self.assertIn("dependency", str(verify_review_checkout_unmodified(checkout)))
            git.assert_not_called()

    def test_restoration_failure_preserves_interrupted_draft(self) -> None:
        base_sha = self._seed_original()
        task_root = self.tmp / "task"
        git_dir = task_root / "internal" / "git"
        workspace = task_root / "workspace"
        staging = task_root / "internal" / "run"
        init_task_repository(self.original, base_sha, git_dir, workspace)

        (workspace / "draft.py").write_text("important interrupted draft\n", encoding="utf-8")
        bad_commit = "0" * 40
        with self.assertRaises(GitError):
            restore_workspace_from_commit(
                git_dir,
                bad_commit,
                workspace,
                task_root=task_root,
                staging_parent=staging,
            )
        # Interrupted draft must remain untouched on preparation failure.
        self.assertEqual((workspace / "draft.py").read_text(encoding="utf-8"), "important interrupted draft\n")


if __name__ == "__main__":
    unittest.main()
