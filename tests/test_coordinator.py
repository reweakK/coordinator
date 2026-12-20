"""Comprehensive acceptance tests for the coordination loop and all eight guarantees."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from coordinator.git_ops import GitError, run_git
from coordinator.harnesses import InvocationRequest, InvocationResult, _build_child_env
from coordinator.loop import (
    CoordinatorError,
    accept_task,
    continue_task,
    inspect_task,
    start_task,
    stop_task,
)
from coordinator.state import RoleConfig, StateError, StatusWriter, TaskPaths, load_state, safe_rmtree_within, save_state


def _commit_all(repo: Path, msg: str) -> str:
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
            msg,
        ]
    )
    return run_git(["-C", str(repo), "rev-parse", "HEAD"]).stdout.strip()


class CoordinatorAcceptanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="coord-accept-test-"))
        self.project = self.tmp / "orders"
        self.project.mkdir()
        run_git(["-C", str(self.project), "init", "-q"])
        (self.project / ".gitignore").write_text("helper.ignored.py\n", encoding="utf-8")
        (self.project / "exporter.py").write_text(
            "def export(rows):\n    return ['name,value'] + [f'{n},{v}' for n, v in rows]\n",
            encoding="utf-8",
        )
        (self.project / "check.py").write_text(
            "import os, sys\n"
            "import exporter\n"
            "rows = [('Example, Alex', 42)]\n"
            "if os.path.exists('helper.ignored.py'):\n"
            "    print('HELPER_PRESENT')\n"
            "    sys.exit(0)\n"
            "out = exporter.export(rows)\n"
            "assert out == ['full_name,score', '\"Example, Alex\",42'], f'Bad output: {out!r}'\n",
            encoding="utf-8",
        )
        self.base_sha = _commit_all(self.project, "base commit X")
        # Dirty user note outside X that must survive every test untouched.
        (self.project / "personal-notes.txt").write_text("do not touch\n", encoding="utf-8")

        self.spec = self.tmp / "export-spec.md"
        self.spec.write_text(
            "# CSV Export\nUse header `full_name,score` and preserve embedded commas.\n",
            encoding="utf-8",
        )
        self.status_note = self.tmp / "csv-progress.md"
        self.coder_cfg = RoleConfig(harness="codex", model="test-coder", effort="low")
        self.reviewer_cfg = RoleConfig(harness="antigravity", model="test-reviewer", effort="low")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _start(self, task_dir: Path, fake_fn, *, review_limit: int = 5, status_path: Path | None = None):
        return start_task(
            original_project=self.project,
            spec_path=self.spec,
            task_dir=task_dir,
            coder=self.coder_cfg,
            reviewer=self.reviewer_cfg,
            review_limit=review_limit,
            status_path=status_path,
            invoke_fn=fake_fn,
            validate_roles=False,
        )

    def test_worked_csv_example_through_escalation_approval_and_acceptance(self) -> None:
        task_dir = self.tmp / "tasks" / "csv"
        turn = 0

        def fake_agent(req: InvocationRequest) -> InvocationResult:
            nonlocal turn
            turn += 1
            if turn == 1:
                self.assertEqual(req.role, "CODER")
                self.assertIsNone(req.session_id)
                (req.workspace_dir / "exporter.py").write_text(
                    "def export(rows):\n    return ['full_name,points'] + [f'{n},{v}' for n, v in rows]\n",
                    encoding="utf-8",
                )
                return InvocationResult(completed=True, session_id="coder-1", final_text="Draft 1.\n\nSUBMIT", exit_code=0)
            if turn == 2:
                self.assertEqual(req.role, "REVIEWER")
                self.assertIsNone(req.session_id)
                # Verify real Git history is readable inside reviewer environment.
                rev_env = _build_child_env(req)
                git_in_env = shutil.which("git", path=rev_env.get("PATH", ""))
                self.assertIsNotNone(git_in_env, "git must be discoverable on reviewer PATH")
                log_proc = subprocess.run(
                    [git_in_env, "-C", str(req.review_dir), "log", "--format=%H"],
                    env=rev_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(log_proc.returncode, 0, log_proc.stderr)
                self.assertIn(self.base_sha, log_proc.stdout)
                return InvocationResult(
                    completed=True,
                    session_id="rev-1",
                    final_text="Wrong header full_name,points.\n\nREQUEST_CHANGES",
                    exit_code=0,
                )
            if turn == 3:
                self.assertEqual(req.role, "CODER")
                self.assertEqual(req.session_id, "coder-1")
                (req.workspace_dir / "exporter.py").write_text(
                    "def export(rows):\n    return ['full_name,score'] + [f'{n},{v}' for n, v in rows]\n",
                    encoding="utf-8",
                )
                return InvocationResult(completed=True, session_id="coder-1", final_text="Fixed header.\n\nSUBMIT", exit_code=0)
            if turn == 4:
                self.assertEqual(req.role, "REVIEWER")
                self.assertIsNone(req.session_id)
                return InvocationResult(
                    completed=True,
                    session_id="rev-2",
                    final_text="Example, Alex becomes three fields.\n\nREQUEST_CHANGES",
                    exit_code=0,
                )
            if turn == 5:
                self.assertEqual(req.role, "CODER")
                self.assertEqual(req.session_id, "coder-1")
                (req.workspace_dir / "draft_note.tmp").write_text("in-progress\n", encoding="utf-8")
                return InvocationResult(
                    completed=True,
                    session_id="coder-1",
                    final_text="Use stdlib csv.writer?\n\nESCALATE",
                    exit_code=0,
                )
            if turn == 6:
                self.assertEqual(req.role, "CODER")
                self.assertEqual(req.session_id, "coder-1")
                self.assertTrue((req.workspace_dir / "draft_note.tmp").is_file())
                self.assertIn("Yes, use csv.writer", req.prompt)
                (req.workspace_dir / "draft_note.tmp").unlink()
                (req.workspace_dir / "exporter.py").write_text(
                    "import csv, io\n"
                    "def export(rows):\n"
                    "    buf = io.StringIO()\n"
                    "    w = csv.writer(buf, lineterminator='\\n')\n"
                    "    w.writerow(['full_name', 'score'])\n"
                    "    w.writerows(rows)\n"
                    "    return buf.getvalue().splitlines()\n",
                    encoding="utf-8",
                )
                return InvocationResult(completed=True, session_id="coder-1", final_text="Fixed quoting.\n\nSUBMIT", exit_code=0)
            if turn == 7:
                self.assertEqual(req.role, "REVIEWER")
                self.assertIsNone(req.session_id)
                self.assertIn("Yes, use csv.writer", req.prompt)
                check = subprocess.run(
                    [sys.executable, str(req.review_dir / "check.py")],
                    cwd=str(req.review_dir),
                    env=_build_child_env(req),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(check.returncode, 0, check.stderr)
                return InvocationResult(
                    completed=True,
                    session_id="rev-3",
                    final_text="Verified header and comma quoting.\n\n**APPROVE**",
                    exit_code=0,
                )
            raise AssertionError(f"Unexpected turn {turn}")

        h1 = self._start(task_dir, fake_agent, review_limit=5, status_path=self.status_note)
        self.assertEqual(h1["outcome"], "escalated")
        self.assertEqual(h1["participant"], "CODER")
        self.assertEqual(h1["reviews_used"], 2)
        self.assertFalse(h1["needs_restore"])

        # Continuing coder escalation without instructions must be refused.
        with self.assertRaises(CoordinatorError):
            continue_task(task_dir=task_dir, invoke_fn=fake_agent, validate_roles=False)

        clar = self.tmp / "clar.md"
        clar.write_text("Yes, use csv.writer with standard double-quote escaping.\n", encoding="utf-8")
        h2 = continue_task(task_dir=task_dir, instructions_path=clar, invoke_fn=fake_agent, validate_roles=False)
        self.assertEqual(h2["outcome"], "approved")
        self.assertEqual(h2["reviews_used"], 3)
        approved_sha = h2["submission"]

        # Ordinary continue on approved task refuses; accept with wrong SHA refuses.
        with self.assertRaises(CoordinatorError):
            continue_task(task_dir=task_dir, invoke_fn=fake_agent, validate_roles=False)
        note = self.tmp / "integration.md"
        note.write_text("Squash-merged into orders; full checks passed.\n", encoding="utf-8")
        with self.assertRaises(CoordinatorError):
            accept_task(task_dir=task_dir, submission="0" * 40, note_path=note)

        # Explicit acceptance preserves ONLY specification.md and final-evaluation.md.
        acc = accept_task(task_dir=task_dir, submission=approved_sha, note_path=note)
        self.assertEqual(acc["outcome"], "accepted")
        self.assertTrue(acc["cleanup_complete"])
        self.assertEqual(sorted(p.name for p in task_dir.iterdir()), ["final-evaluation.md", "specification.md"])
        self.assertEqual((self.project / "personal-notes.txt").read_text(encoding="utf-8"), "do not touch\n")
        self.assertTrue(inspect_task(task_dir)["finalized"])

    def test_ignored_helper_passes_in_workspace_but_fails_in_review_and_after_restore(self) -> None:
        task_dir = self.tmp / "tasks" / "ignored-helper"
        observed_review_rc: list[int] = []
        turn = 0

        def fake_agent(req: InvocationRequest) -> InvocationResult:
            nonlocal turn
            turn += 1
            if turn == 1:
                # Broken exporter + ignored helper that masks the defect inside workspace.
                (req.workspace_dir / "exporter.py").write_text(
                    "def export(rows):\n    return ['full_name,score'] + [f'{n},{v}' for n, v in rows]\n",
                    encoding="utf-8",
                )
                (req.workspace_dir / "helper.ignored.py").write_text("# hides bug\n", encoding="utf-8")
                ws_run = subprocess.run([sys.executable, "check.py"], cwd=str(req.workspace_dir))
                self.assertEqual(ws_run.returncode, 0)
                return InvocationResult(completed=True, session_id="c1", final_text="Passed locally.\n\nSUBMIT", exit_code=0)
            if turn == 2:
                # Reviewer runs check.py in fresh checkout -> MUST fail because ignored helper is absent!
                rev_run = subprocess.run(
                    [sys.executable, "check.py"],
                    cwd=str(req.review_dir),
                    env=_build_child_env(req),
                    capture_output=True,
                )
                observed_review_rc.append(rev_run.returncode)
                return InvocationResult(completed=True, session_id="r1", final_text="Failed on committed code.\n\nREQUEST_CHANGES", exit_code=0)
            if turn == 3:
                # Coder fails mid-correction while ignored helper still exists in workspace.
                return InvocationResult(completed=False, exit_code=1, diagnostics="simulated crash")
            if turn == 4:
                # After authorized continuation & restoration, ignored helper MUST be gone and check.py MUST fail.
                self.assertFalse((req.workspace_dir / "helper.ignored.py").exists())
                restored_run = subprocess.run([sys.executable, "check.py"], cwd=str(req.workspace_dir), capture_output=True)
                self.assertNotEqual(restored_run.returncode, 0)
                self.assertIn("restored to commit", req.prompt)
                return InvocationResult(completed=True, session_id="c1", final_text="Need clarification.\n\nESCALATE", exit_code=0)
            raise AssertionError(f"Unexpected turn {turn}")

        h1 = self._start(task_dir, fake_agent)
        self.assertEqual(h1["outcome"], "failed")
        self.assertTrue(h1["needs_restore"])
        self.assertEqual(observed_review_rc, [1])
        # Draft helper stays intact until authorized continuation.
        self.assertTrue((TaskPaths(task_dir).workspace_dir / "helper.ignored.py").is_file())

        h2 = continue_task(task_dir=task_dir, invoke_fn=fake_agent, validate_roles=False)
        self.assertEqual(h2["outcome"], "escalated")
        self.assertEqual(h2["reviews_used"], 1)

    def test_reviewer_escalation_preserves_submission_and_comparison_and_charges_round(self) -> None:
        task_dir = self.tmp / "tasks" / "rev-escalate"
        review_prompts: list[str] = []
        turn = 0

        def fake_agent(req: InvocationRequest) -> InvocationResult:
            nonlocal turn
            turn += 1
            if turn == 1:
                (req.workspace_dir / "exporter.py").write_text("# changed\n", encoding="utf-8")
                return InvocationResult(completed=True, session_id="c1", final_text="Submitted.\n\nSUBMIT", exit_code=0)
            if turn == 2:
                review_prompts.append(req.prompt)
                return InvocationResult(completed=True, session_id="r1", final_text="Should decimals keep 3 places?\n\nESCALATE", exit_code=0)
            if turn == 3:
                self.assertEqual(req.role, "REVIEWER")
                self.assertIsNone(req.session_id)
                review_prompts.append(req.prompt)
                return InvocationResult(completed=True, session_id="r2", final_text="Matches clarified rule.\n\nAPPROVE", exit_code=0)
            raise AssertionError(f"Unexpected turn {turn}")

        h1 = self._start(task_dir, fake_agent, review_limit=2)
        self.assertEqual(h1["outcome"], "escalated")
        self.assertEqual(h1["participant"], "REVIEWER")
        self.assertEqual(h1["next_actor"], "REVIEWER")
        self.assertEqual(h1["reviews_used"], 1)
        sub_a = h1["submission"]

        clar = self.tmp / "rev-clar.md"
        clar.write_text("Keep exact 3 decimal places.\n", encoding="utf-8")
        h2 = continue_task(task_dir=task_dir, instructions_path=clar, invoke_fn=fake_agent, validate_roles=False)
        self.assertEqual(h2["outcome"], "approved")
        self.assertEqual(h2["reviews_used"], 2)
        self.assertEqual(h2["submission"], sub_a)
        self.assertIn("Keep exact 3 decimal places", review_prompts[1])
        self.assertIn(f"Comparison commit for latest diff: `{self.base_sha}`", review_prompts[0])
        self.assertIn(f"Comparison commit for latest diff: `{self.base_sha}`", review_prompts[1])

    def test_counterargument_without_edits_reuses_commit_with_empty_diff_and_spends_round(self) -> None:
        task_dir = self.tmp / "tasks" / "counterarg"
        turn = 0
        diffs_seen: list[str] = []

        def fake_agent(req: InvocationRequest) -> InvocationResult:
            nonlocal turn
            turn += 1
            if turn == 1:
                (req.workspace_dir / "exporter.py").write_text("# v1\n", encoding="utf-8")
                return InvocationResult(completed=True, session_id="c1", final_text="First submit.\n\nSUBMIT", exit_code=0)
            if turn == 2:
                diffs_seen.append((req.records_dir / "diff.patch").read_text(encoding="utf-8"))
                return InvocationResult(completed=True, session_id="r1", final_text="Please check edge case.\n\nREQUEST_CHANGES", exit_code=0)
            if turn == 3:
                # No file edits at all — pure reasoned counterargument!
                return InvocationResult(completed=True, session_id="c1", final_text="Already handled; no code change needed.\n\nSUBMIT", exit_code=0)
            if turn == 4:
                diffs_seen.append((req.records_dir / "diff.patch").read_text(encoding="utf-8"))
                return InvocationResult(completed=True, session_id="r2", final_text="Convincing evidence.\n\nAPPROVE", exit_code=0)
            raise AssertionError(f"Unexpected turn {turn}")

        h = self._start(task_dir, fake_agent, review_limit=3)
        self.assertEqual(h["outcome"], "approved")
        self.assertEqual(h["reviews_used"], 2)
        self.assertNotEqual(diffs_seen[0].strip(), "")
        self.assertEqual(diffs_seen[1], "")
        self.assertEqual(h["submission"], h["previous_submission"])

    def test_final_round_honours_approve_escalate_and_request_changes_without_extra_work(self) -> None:
        for verdict, expected_outcome in [
            ("APPROVE", "approved"),
            ("ESCALATE", "escalated"),
            ("REQUEST_CHANGES", "review_limit_reached"),
        ]:
            with self.subTest(verdict=verdict):
                task_dir = self.tmp / "tasks" / f"final-{verdict.lower()}"
                calls: list[str] = []

                def fake_agent(req: InvocationRequest, v: str = verdict) -> InvocationResult:
                    calls.append(req.role)
                    if req.role == "CODER":
                        (req.workspace_dir / "exporter.py").write_text(f"# {v}\n", encoding="utf-8")
                        return InvocationResult(completed=True, session_id="c1", final_text="Ready.\n\nSUBMIT", exit_code=0)
                    return InvocationResult(completed=True, session_id="r1", final_text=f"Verdict {v}.\n\n{v}", exit_code=0)

                h = self._start(task_dir, fake_agent, review_limit=1)
                self.assertEqual(h["outcome"], expected_outcome)
                self.assertEqual(h["reviews_used"], 1)
                self.assertEqual(calls, ["CODER", "REVIEWER"])

                if verdict == "ESCALATE":
                    # Resolving an escalation on an empty budget must require --extra-reviews!
                    clar = self.tmp / f"clar-{verdict}.md"
                    clar.write_text("Clarification.\n", encoding="utf-8")
                    with self.assertRaises(CoordinatorError):
                        continue_task(task_dir=task_dir, instructions_path=clar, invoke_fn=fake_agent, validate_roles=False)

                if verdict == "REQUEST_CHANGES":
                    # Granting extra reviews continues the existing task and coder session.
                    def round2_agent(req: InvocationRequest) -> InvocationResult:
                        if req.role == "CODER":
                            self.assertEqual(req.session_id, "c1")
                            (req.workspace_dir / "exporter.py").write_text("# fixed\n", encoding="utf-8")
                            return InvocationResult(completed=True, session_id="c1", final_text="Fixed.\n\nSUBMIT", exit_code=0)
                        return InvocationResult(completed=True, session_id="r2", final_text="Looks good.\n\nAPPROVE", exit_code=0)

                    with self.assertRaises(CoordinatorError):
                        continue_task(task_dir=task_dir, invoke_fn=round2_agent, validate_roles=False)
                    h2 = continue_task(task_dir=task_dir, extra_reviews=1, invoke_fn=round2_agent, validate_roles=False)
                    self.assertEqual(h2["outcome"], "approved")
                    self.assertEqual(h2["reviews_used"], 2)
                    self.assertEqual(h2["review_limit"], 2)

    def test_failed_interrupted_and_tampered_review_cannot_approve_and_spend_round(self) -> None:
        scenarios = [
            ("interrupted_late_approve", InvocationResult(completed=False, interrupted=True, final_text="Ok.\n\nAPPROVE")),
            ("failed_with_approve_text", InvocationResult(completed=False, exit_code=1, final_text="Ok.\n\nAPPROVE")),
            ("timed_out_approve", InvocationResult(completed=False, timed_out=True, final_text="Ok.\n\nAPPROVE")),
            ("tampered_review_checkout", None),
        ]
        for label, forced_result in scenarios:
            with self.subTest(label=label):
                task_dir = self.tmp / "tasks" / label

                def fake_agent(req: InvocationRequest, res=forced_result, lbl=label) -> InvocationResult:
                    if req.role == "CODER":
                        (req.workspace_dir / "exporter.py").write_text(f"# {lbl}\n", encoding="utf-8")
                        return InvocationResult(completed=True, session_id="c1", final_text="Done.\n\nSUBMIT", exit_code=0)
                    if lbl == "tampered_review_checkout":
                        # Rogue reviewer modifies the read-only checkout and attempts to APPROVE!
                        (req.review_dir / "exporter.py").write_text("# TAMPERED\n", encoding="utf-8")
                        return InvocationResult(completed=True, session_id="r1", final_text="Looks great.\n\nAPPROVE", exit_code=0)
                    return res

                h = self._start(task_dir, fake_agent, review_limit=3)
                self.assertNotEqual(h["outcome"], "approved")
                self.assertIsNone(h["last_review_verdict"])
                self.assertEqual(h["reviews_used"], 1)

    def test_failed_coder_before_first_commit_and_session_mismatch_stop_safely(self) -> None:
        # 1. Fail BEFORE first commit -> draft stays until authorized continue -> restores base_commit.
        task_dir = self.tmp / "tasks" / "fail-before-commit"
        turn = 0

        def fake_agent(req: InvocationRequest) -> InvocationResult:
            nonlocal turn
            turn += 1
            if turn == 1:
                (req.workspace_dir / "draft.txt").write_text("unfinished\n", encoding="utf-8")
                return InvocationResult(completed=False, exit_code=1, diagnostics="network down")
            if turn == 2:
                self.assertFalse((req.workspace_dir / "draft.txt").exists())
                (req.workspace_dir / "exporter.py").write_text("# good\n", encoding="utf-8")
                return InvocationResult(completed=True, session_id="c1", final_text="Clean.\n\nSUBMIT", exit_code=0)
            if turn == 3:
                return InvocationResult(completed=True, session_id="r1", final_text="Change something.\n\nREQUEST_CHANGES", exit_code=0)
            if turn == 4:
                # Wrong session ID on resume MUST stop safely!
                return InvocationResult(completed=True, session_id="c-WRONG", final_text="Oops.\n\nSUBMIT", exit_code=0)
            raise AssertionError(f"Unexpected turn {turn}")

        h1 = self._start(task_dir, fake_agent, review_limit=3)
        self.assertEqual(h1["outcome"], "failed")
        self.assertTrue(h1["needs_restore"])
        self.assertTrue((TaskPaths(task_dir).workspace_dir / "draft.txt").is_file())

        h2 = continue_task(task_dir=task_dir, invoke_fn=fake_agent, validate_roles=False)
        self.assertEqual(h2["outcome"], "failed")
        self.assertIn("session identity mismatch", h2["error"].lower())
        self.assertEqual(h2["reviews_used"], 1)

    def test_submission_capture_failure_never_reviews_previous_snapshot(self) -> None:
        task_dir = self.tmp / "tasks" / "capture-fail"
        calls: list[str] = []

        def fake_agent(req: InvocationRequest) -> InvocationResult:
            calls.append(req.role)
            (req.workspace_dir / "exporter.py").write_text("# new draft\n", encoding="utf-8")
            return InvocationResult(completed=True, session_id="c1", final_text="Ready.\n\nSUBMIT", exit_code=0)

        with mock.patch("coordinator.loop.capture_submission", side_effect=GitError("disk full")):
            h = self._start(task_dir, fake_agent, review_limit=3)

        self.assertEqual(h["outcome"], "failed")
        self.assertEqual(h["next_actor"], "CODER")
        self.assertEqual(h["reviews_used"], 0)
        self.assertEqual(calls, ["CODER"])
        self.assertEqual((TaskPaths(task_dir).workspace_dir / "exporter.py").read_text(encoding="utf-8"), "# new draft\n")

    def test_uncertain_termination_blocks_continue_restore_and_accept(self) -> None:
        task_dir = self.tmp / "tasks" / "uncertain"

        def fake_agent(req: InvocationRequest) -> InvocationResult:
            (req.workspace_dir / "draft.txt").write_text("do not delete while running\n", encoding="utf-8")
            return InvocationResult(
                completed=False,
                interrupted=True,
                termination_confirmed=False,
                diagnostics="job still had 1 active process",
            )

        h = self._start(task_dir, fake_agent, review_limit=3)
        self.assertEqual(h["outcome"], "failed")
        self.assertTrue(h["termination_uncertain"])
        self.assertTrue((TaskPaths(task_dir).workspace_dir / "draft.txt").is_file())

        # Continuation is blocked until --confirm-terminated is supplied.
        with self.assertRaises(CoordinatorError):
            continue_task(task_dir=task_dir, invoke_fn=fake_agent, validate_roles=False)
        # Draft is still untouched.
        self.assertTrue((TaskPaths(task_dir).workspace_dir / "draft.txt").is_file())

        # With explicit --confirm-terminated, continuation proceeds and restores workspace cleanly.
        def recover_agent(req: InvocationRequest) -> InvocationResult:
            if req.role == "CODER":
                self.assertFalse((req.workspace_dir / "draft.txt").exists())
                (req.workspace_dir / "exporter.py").write_text("# recovered\n", encoding="utf-8")
                return InvocationResult(completed=True, session_id="c1", final_text="Recovered.\n\nSUBMIT", exit_code=0)
            return InvocationResult(completed=True, session_id="r1", final_text="Good.\n\nAPPROVE", exit_code=0)

        h2 = continue_task(
            task_dir=task_dir,
            confirm_terminated=True,
            invoke_fn=recover_agent,
            validate_roles=False,
        )
        self.assertEqual(h2["outcome"], "approved")

    def test_unexpected_invocation_error_blocks_restore(self) -> None:
        paths = TaskPaths(self.tmp / "invocation-error")

        def fail(req):
            (req.workspace_dir / "draft.txt").write_text("unfinished", encoding="utf-8")
            raise OSError("lost contact with process")

        result = self._start(paths.root, fail)
        self.assertEqual(result["outcome"], "failed")
        self.assertTrue(result["termination_uncertain"])
        with self.assertRaises(CoordinatorError):
            continue_task(task_dir=paths.root, invoke_fn=fail, validate_roles=False)
        self.assertTrue((paths.workspace_dir / "draft.txt").is_file())

    def test_replaced_status_note_survives_updates_and_clear(self) -> None:
        paths = TaskPaths(self.tmp / "status")
        self._start(paths.root, lambda r: InvocationResult(completed=False), status_path=self.status_note)
        state = load_state(paths)
        writer = StatusWriter(self.status_note, "status")
        for content in (b"My personal note", b"\xff\xfeA\x00"):
            with self.subTest(content=content), mock.patch("sys.stderr"):
                self.status_note.write_bytes(content)
                writer.update(state, activity="Running", active_participant=None)
                self.assertEqual(self.status_note.read_bytes(), content)
                writer.clear()
                self.assertEqual(self.status_note.read_bytes(), content)

    def test_status_note_safety_deletion_and_unwritable_destination(self) -> None:
        # 1. Refuses overwriting an unrelated non-empty Markdown note.
        unrelated = self.tmp / "my-diary.md"
        unrelated.write_text("# Personal note\nDo not overwrite me!\n", encoding="utf-8")
        with self.assertRaises(StateError):
            self._start(self.tmp / "tasks" / "bad-status-1", lambda r: None, status_path=unrelated)
        self.assertIn("Do not overwrite me!", unrelated.read_text(encoding="utf-8"))

        # 2. Refuses status path inside original project or task directory.
        with self.assertRaises(StateError):
            self._start(
                self.tmp / "tasks" / "bad-status-2",
                lambda r: None,
                status_path=self.project / "status.md",
            )

        # 3. Deleting status note or making it unwritable mid-run never breaks the task.
        status_file = self.tmp / "live-status.md"
        task_dir = self.tmp / "tasks" / "resilient-status"

        def fake_agent(req: InvocationRequest) -> InvocationResult:
            if req.role == "CODER":
                # Delete status note mid-run; coordinator should recreate it on next event.
                if status_file.exists():
                    status_file.unlink()
                (req.workspace_dir / "exporter.py").write_text("# ok\n", encoding="utf-8")
                return InvocationResult(completed=True, session_id="c1", final_text="Done.\n\nSUBMIT", exit_code=0)
            # Replace status file with a directory so writing fails with OSError!
            if status_file.exists():
                status_file.unlink()
            status_file.mkdir(exist_ok=True)
            return InvocationResult(completed=True, session_id="r1", final_text="Verified.\n\nAPPROVE", exit_code=0)

        h = self._start(task_dir, fake_agent, status_path=status_file)
        self.assertEqual(h["outcome"], "approved")

    def test_supervisory_reopen_and_failed_final_report_preserves_task(self) -> None:
        task_dir = self.tmp / "tasks" / "reopen-and-accept"
        turn = 0

        def fake_agent(req: InvocationRequest) -> InvocationResult:
            nonlocal turn
            turn += 1
            if req.role == "CODER":
                (req.workspace_dir / "exporter.py").write_text(f"# v{turn}\n", encoding="utf-8")
                return InvocationResult(completed=True, session_id="c1", final_text=f"Submitted v{turn}.\n\nSUBMIT", exit_code=0)
            return InvocationResult(completed=True, session_id=f"r{turn}", final_text=f"Approved v{turn}.\n\nAPPROVE", exit_code=0)

        h1 = self._start(task_dir, fake_agent, review_limit=3)
        self.assertEqual(h1["outcome"], "approved")
        first_approved = h1["submission"]

        # Supervisory reopen returns to the same coder with the supervisor's objection.
        objection = self.tmp / "objection.md"
        objection.write_text("Substantial concern: also support UTF-8 BOM stripping.\n", encoding="utf-8")
        h2 = continue_task(
            task_dir=task_dir,
            instructions_path=objection,
            reopen=True,
            invoke_fn=fake_agent,
            validate_roles=False,
        )
        self.assertEqual(h2["outcome"], "approved")
        self.assertNotEqual(h2["submission"], first_approved)
        self.assertEqual(h2["reviews_used"], 2)

        # Simulate failure preserving final-evaluation.md (create directory at target path):
        # working material MUST remain completely intact!
        paths = TaskPaths(task_dir)
        paths.final_evaluation_file.mkdir()
        note = self.tmp / "accept-note.md"
        note.write_text("Integrated as squashed commit.\n", encoding="utf-8")
        with self.assertRaises(CoordinatorError):
            accept_task(task_dir=task_dir, submission=h2["submission"], note_path=note)
        self.assertTrue(paths.state_file.is_file())
        self.assertTrue(paths.git_dir.is_dir())
        self.assertTrue(paths.spec_file.is_file())

    def test_windows_concurrent_state_reads_and_writes_do_not_crash_and_stop_retries_reads(self) -> None:
        # Bug 1 regression: hammer load_state() concurrently while save_state() replaces state.json.
        task_dir = self.tmp / "tasks" / "concurrent-state"

        def quick_agent(req: InvocationRequest) -> InvocationResult:
            if req.role == "CODER":
                (req.workspace_dir / "exporter.py").write_text("# v1\n", encoding="utf-8")
                return InvocationResult(completed=True, session_id="c1", final_text="Done.\n\nSUBMIT", exit_code=0)
            return InvocationResult(completed=True, session_id="r1", final_text="Ok.\n\nAPPROVE", exit_code=0)

        self._start(task_dir, quick_agent, review_limit=2)
        paths = TaskPaths(task_dir)
        state = load_state(paths)

        stop_reader = threading.Event()
        reader_errors: list[Exception] = []

        def reader_hammer() -> None:
            while not stop_reader.is_set():
                try:
                    load_state(paths)
                except Exception as exc:
                    reader_errors.append(exc)

        t = threading.Thread(target=reader_hammer, daemon=True)
        t.start()
        try:
            for i in range(60):
                state.submission_count = i + 1
                save_state(paths, state)
        finally:
            stop_reader.set()
            t.join(timeout=3.0)

        self.assertEqual(reader_errors, [], f"Concurrent read errors: {reader_errors[:3]}")

        # Also verify stop_task does not give up on a transient StateError while polling.
        stop_flag = paths.run_dir / "run-transient.stop"
        state.active_invocation = {
            "run_id": "run-transient",
            "coordinator_pid": os.getpid(),
            "stop_flag": str(stop_flag),
            "actor": "CODER",
            "phase": "running",
        }
        state.last_outcome = "running"
        save_state(paths, state)

        stopped_state = load_state(paths)
        stopped_state.active_invocation = None
        stopped_state.last_outcome = "stopped"

        real_load = load_state
        call_count = 0

        def flaky_load(p: TaskPaths):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return real_load(p)
            if call_count in (2, 3):
                raise StateError("simulated transient Windows sharing violation")
            return stopped_state

        with mock.patch("coordinator.loop.load_state", side_effect=flaky_load):
            stop_res = stop_task(task_dir, wait_seconds=2.0)
        self.assertEqual(stop_res["stop_status"], "stop_confirmed")
        self.assertTrue(stop_flag.is_file())

    def test_stop_between_turns_preserves_submission_and_prevents_reviewer_launch(self) -> None:
        # Bug 2 regression: stop arriving right as coder finishes (before commit / review)
        # must preserve the submission cleanly and never launch the reviewer.
        task_dir = self.tmp / "tasks" / "stop-between-turns"
        roles_launched: list[str] = []
        stop_result_box: list[dict] = []

        def fake_agent(req: InvocationRequest) -> InvocationResult:
            roles_launched.append(req.role)
            if req.role == "CODER":
                (req.workspace_dir / "exporter.py").write_text("# committed before stop\n", encoding="utf-8")

                # Trigger `stop_task` concurrently right as coder is finishing (before git commit).
                def call_stop() -> None:
                    stop_result_box.append(stop_task(task_dir, wait_seconds=5.0))

                t = threading.Thread(target=call_stop, daemon=True)
                t.start()
                # Wait briefly so stop_task writes the run-wide stop.flag before we return.
                deadline = time.monotonic() + 3.0
                while not req.stop_flag.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                return InvocationResult(completed=True, session_id="c1", final_text="Clean submit.\n\nSUBMIT", exit_code=0)
            raise AssertionError("Reviewer must NOT be launched after stop was requested!")

        h = self._start(task_dir, fake_agent, review_limit=3)
        # Wait for concurrent stop_task thread to finish observing the stopped state.
        deadline = time.monotonic() + 5.0
        while not stop_result_box and time.monotonic() < deadline:
            time.sleep(0.02)

        self.assertEqual(roles_launched, ["CODER"])
        self.assertEqual(h["outcome"], "stopped")
        self.assertEqual(h["reviews_used"], 0)
        self.assertEqual(h["next_actor"], "REVIEWER")
        self.assertFalse(h["needs_restore"])
        self.assertIsNotNone(h["submission"])
        self.assertEqual(len(stop_result_box), 1)
        self.assertEqual(stop_result_box[0]["stop_status"], "stop_confirmed")

    def test_reviewer_escalation_clarification_reaches_coder_after_request_changes(self) -> None:
        # Bug 4 regression: Reviewer escalates -> the supervisor answers -> next Reviewer requests changes
        # -> Coder must receive BOTH the supervisor's clarification AND the reviewer's REQUEST_CHANGES.
        task_dir = self.tmp / "tasks" / "rev-esc-then-rc"
        coder_resume_prompts: list[str] = []
        turn = 0

        def fake_agent(req: InvocationRequest) -> InvocationResult:
            nonlocal turn
            turn += 1
            if turn == 1:
                (req.workspace_dir / "exporter.py").write_text("# v1\n", encoding="utf-8")
                return InvocationResult(completed=True, session_id="c1", final_text="Initial submit.\n\nSUBMIT", exit_code=0)
            if turn == 2:
                return InvocationResult(completed=True, session_id="r1", final_text="Should amounts keep 3 decimals?\n\nESCALATE", exit_code=0)
            if turn == 3:
                self.assertIn("Always keep 3 decimals", req.prompt)
                return InvocationResult(completed=True, session_id="r2", final_text="Format amounts to 3 decimal places per clarification.\n\nREQUEST_CHANGES", exit_code=0)
            if turn == 4:
                self.assertEqual(req.role, "CODER")
                self.assertEqual(req.session_id, "c1")
                coder_resume_prompts.append(req.prompt)
                (req.workspace_dir / "exporter.py").write_text("# v2 with 3 decimals\n", encoding="utf-8")
                return InvocationResult(completed=True, session_id="c1", final_text="Updated formatting to 3 decimals.\n\nSUBMIT", exit_code=0)
            if turn == 5:
                return InvocationResult(completed=True, session_id="r3", final_text="Verified 3 decimals.\n\nAPPROVE", exit_code=0)
            raise AssertionError(f"Unexpected turn {turn}")

        h1 = self._start(task_dir, fake_agent, review_limit=4)
        self.assertEqual(h1["outcome"], "escalated")
        self.assertEqual(h1["participant"], "REVIEWER")

        clar = self.tmp / "clar-bug4.md"
        clar.write_text("Always keep 3 decimals including trailing zeros.\n", encoding="utf-8")
        h2 = continue_task(task_dir=task_dir, instructions_path=clar, invoke_fn=fake_agent, validate_roles=False)
        self.assertEqual(h2["outcome"], "approved")
        self.assertEqual(len(coder_resume_prompts), 1)
        self.assertIn("Always keep 3 decimals", coder_resume_prompts[0])
        self.assertIn("Format amounts to 3 decimal places", coder_resume_prompts[0])

    def test_inspect_distinguishes_healthy_running_task_from_crashed_task(self) -> None:
        # Bug 5 regression: alive PID -> healthy running (not termination_uncertain);
        # dead PID -> termination_uncertain with --confirm-terminated guidance.
        task_dir = self.tmp / "tasks" / "inspect-running"

        def quick_agent(req: InvocationRequest) -> InvocationResult:
            if req.role == "CODER":
                (req.workspace_dir / "exporter.py").write_text("# v1\n", encoding="utf-8")
                return InvocationResult(completed=True, session_id="c1", final_text="Done.\n\nSUBMIT", exit_code=0)
            return InvocationResult(completed=True, session_id="r1", final_text="Ok.\n\nAPPROVE", exit_code=0)

        self._start(task_dir, quick_agent, review_limit=2)
        paths = TaskPaths(task_dir)
        state = load_state(paths)

        # Simulate healthy live run (current process PID is alive).
        state.active_invocation = {
            "run_id": "run-live",
            "coordinator_pid": os.getpid(),
            "stop_flag": str(paths.run_dir / "run-live.stop"),
            "actor": "REVIEWER",
            "phase": "running",
        }
        state.last_outcome = "running"
        save_state(paths, state)

        live_info = inspect_task(task_dir)
        self.assertEqual(live_info["outcome"], "running")
        self.assertTrue(live_info["running"])
        self.assertFalse(live_info["termination_uncertain"])
        actions_text = "\n".join(live_info["next_actions"])
        self.assertIn("coordinator stop", actions_text)
        self.assertNotIn("--confirm-terminated", actions_text)

        # Simulate crashed run (PID no longer alive).
        with mock.patch("coordinator.loop._pid_is_alive", return_value=False):
            dead_info = inspect_task(task_dir)
        self.assertFalse(dead_info["running"])
        self.assertTrue(dead_info["termination_uncertain"])
        self.assertIn("--confirm-terminated", "\n".join(dead_info["next_actions"]))

    def test_open_workspace_file_preserves_cleanup_retry(self) -> None:
        paths = TaskPaths(self.tmp / "locked")

        def agent(req):
            decision = "SUBMIT" if req.role == "CODER" else "APPROVE"
            return InvocationResult(completed=True, session_id="c1", final_text=f"Done.\n{decision}")

        approved = self._start(paths.root, agent)
        note = self.tmp / "note.md"
        note.write_text("Integrated and verified.", encoding="utf-8")
        args = dict(task_dir=paths.root, submission=approved["submission"], note_path=note)
        with (paths.workspace_dir / "exporter.py").open("rb"):
            self.assertFalse(accept_task(**args)["cleanup_complete"])
        self.assertTrue(paths.state_file.is_file())
        self.assertFalse(inspect_task(paths.root)["cleanup_complete"])
        self.assertTrue(accept_task(**args)["cleanup_complete"])
        self.assertTrue(inspect_task(paths.root)["finalized"])
        # A partial removal of internal/ can leave files behind after losing state.
        paths.internal_dir.mkdir()
        with self.assertRaisesRegex(StateError, "internal"):
            inspect_task(paths.root)

    def test_accept_partial_cleanup_failure_marks_accepted_blocks_reopen_and_is_retryable(self) -> None:
        # Bug 6 regression: if cleanup removes records/ but fails on internal/,
        # state.json must already be marked "accepted", continue --reopen must be
        # blocked, and retrying accept must finish removing internal/.
        task_dir = self.tmp / "tasks" / "accept-partial-cleanup"

        def quick_agent(req: InvocationRequest) -> InvocationResult:
            if req.role == "CODER":
                (req.workspace_dir / "exporter.py").write_text("# v1\n", encoding="utf-8")
                return InvocationResult(completed=True, session_id="c1", final_text="Done.\n\nSUBMIT", exit_code=0)
            return InvocationResult(completed=True, session_id="r1", final_text="Verified.\n\nAPPROVE", exit_code=0)

        h = self._start(task_dir, quick_agent, review_limit=2)
        approved_sha = h["submission"]
        paths = TaskPaths(task_dir)
        note = self.tmp / "accept-note-bug6.md"
        note.write_text("Integrated cleanly as one squashed commit.\n", encoding="utf-8")

        real_rmtree = safe_rmtree_within

        def fail_on_internal(target: Path, allowed_parent: Path) -> None:
            if target.name == "internal":
                raise OSError("Simulated Windows file lock inside internal/")
            real_rmtree(target, allowed_parent)

        with mock.patch("coordinator.loop.safe_rmtree_within", side_effect=fail_on_internal):
            first_accept = accept_task(task_dir=task_dir, submission=approved_sha, note_path=note)

        self.assertEqual(first_accept["outcome"], "accepted")
        self.assertFalse(first_accept["cleanup_complete"])
        self.assertTrue(any("internal" in item for item in first_accept["cleanup_remaining"]))
        # Both final documents exist; records/ was deleted; internal/state.json survived and says "accepted".
        self.assertTrue(paths.final_spec_file.is_file())
        self.assertTrue(paths.final_evaluation_file.is_file())
        self.assertFalse(paths.records_dir.exists())
        self.assertEqual(load_state(paths).last_outcome, "accepted")

        # Reopening or continuing an already-accepted task MUST be blocked!
        objection = self.tmp / "late-objection.md"
        objection.write_text("Too late.\n", encoding="utf-8")
        with self.assertRaises(CoordinatorError):
            continue_task(task_dir=task_dir, instructions_path=objection, reopen=True, invoke_fn=quick_agent, validate_roles=False)

        # inspect shows accepted with incomplete cleanup and retry guidance.
        insp = inspect_task(task_dir)
        self.assertEqual(insp["outcome"], "accepted")
        self.assertFalse(insp["cleanup_complete"])

        # Once the Windows lock clears, retrying accept completes cleanup cleanly.
        retry_accept = accept_task(task_dir=task_dir, submission=approved_sha, note_path=note)
        self.assertEqual(retry_accept["outcome"], "accepted")
        self.assertTrue(retry_accept["cleanup_complete"])
        self.assertEqual(sorted(p.name for p in task_dir.iterdir()), ["final-evaluation.md", "specification.md"])


if __name__ == "__main__":
    unittest.main()
