"""Tests for Codex, Antigravity, and Mistral Vibe harness integrations.

Includes:
- Command-line and sandbox/permission configuration checks.
- Native settings validation and Vibe unattended safety refusal (G1/G4/G8).
- Synthetic altered, truncated and interrupted streams, plus optional offline recordings.
- Zero model quota consumed.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coordinator.decision import parse_decision
from coordinator.harnesses import (
    HarnessError,
    InvocationRequest,
    _build_child_env,
    _finalize_invocation,
    build_antigravity_command,
    build_antigravity_settings,
    build_codex_command,
    build_vibe_command,
    parse_antigravity_output,
    parse_codex_output,
    parse_vibe_output,
    validate_role_config,
)
from coordinator.proc import ProcessResult
from coordinator.state import RoleConfig

# Raw CLI output can contain private prompts and paths. Only read an explicit fixture directory.
_capture_path = os.environ.get("COORDINATOR_TEST_CAPTURES")
CAPTURE_ROOT = Path(_capture_path) if _capture_path else None


class HarnessConfigAndCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="coord-harness-test-"))
        self.task = self.tmp / "task"
        self.records = self.task / "records"
        self.internal = self.task / "internal"
        self.workspace = self.task / "workspace"
        self.review = self.task / "review"
        self.scratch = self.task / "scratch"
        self.inv = self.internal / "run" / "inv-1"
        self.original = self.tmp / "original"
        for d in (self.records, self.internal, self.workspace, self.review, self.scratch, self.inv, self.original):
            d.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _req(self, role: str, harness: str, *, session_id: str | None = None, prompt: str = "Do work.") -> InvocationRequest:
        return InvocationRequest(
            role=role,
            config=RoleConfig(harness=harness, model="sample-model", effort="low"),
            prompt=prompt,
            cwd=self.scratch,
            records_dir=self.records,
            internal_dir=self.internal,
            original_project=self.original,
            invocation_dir=self.inv,
            stop_flag=self.inv / "stop.flag",
            workspace_dir=self.workspace if role == "CODER" else None,
            review_dir=self.review if role == "REVIEWER" else None,
            session_id=session_id,
        )

    def test_vibe_unattended_execution_is_refused_with_clear_reason(self) -> None:
        for role in ("CODER", "REVIEWER"):
            with self.assertRaises(HarnessError) as ctx:
                validate_role_config(role, RoleConfig(harness="vibe"), check_executable=False)
            self.assertIn("OS-level", str(ctx.exception))
            self.assertIn("G1/G4/G8", str(ctx.exception))

    def test_antigravity_rejects_invalid_effort_vocabulary(self) -> None:
        with self.assertRaises(HarnessError) as ctx:
            validate_role_config(
                "REVIEWER",
                RoleConfig(harness="antigravity", model="m", effort="turbo"),
                check_executable=False,
            )
        self.assertIn("Supported native values", str(ctx.exception))

    def test_codex_coder_and_reviewer_commands_separate_write_scope_and_resume(self) -> None:
        exe = Path("C:/fake/codex.exe")
        last_msg = self.inv / "last.txt"

        coder_cmd = build_codex_command(exe, self._req("CODER", "codex"), last_message_path=last_msg)
        self.assertIn("--add-dir", coder_cmd)
        self.assertIn(str(self.workspace.resolve()), coder_cmd)
        self.assertNotIn("--ephemeral", coder_cmd)
        self.assertEqual(coder_cmd[-1], "-")

        resumed_cmd = build_codex_command(
            exe, self._req("CODER", "codex", session_id="thr-123"), last_message_path=last_msg
        )
        self.assertEqual(resumed_cmd[-3:], ["resume", "thr-123", "-"])

        reviewer_cmd = build_codex_command(exe, self._req("REVIEWER", "codex"), last_message_path=last_msg)
        self.assertNotIn("--add-dir", reviewer_cmd)
        self.assertIn("--ephemeral", reviewer_cmd)
        self.assertEqual(reviewer_cmd[-1], "-")

    def test_antigravity_settings_enforce_role_boundaries_and_large_prompt_file(self) -> None:
        exe = Path("C:/fake/agy.exe")

        coder_settings = build_antigravity_settings(self._req("CODER", "antigravity"))
        self.assertTrue(coder_settings["enableTerminalSandbox"])
        self.assertEqual(coder_settings["toolPermission"], "proceed-in-sandbox")
        self.assertFalse(coder_settings["allowNonWorkspaceAccess"])
        self.assertIn(f"write_file({self.workspace.resolve()})", coder_settings["permissions"]["allow"])
        self.assertIn(f"write_file({self.scratch.resolve()})", coder_settings["permissions"]["allow"])
        self.assertIn(f"write_file({self.original.resolve()})", coder_settings["permissions"]["deny"])
        self.assertIn(f"write_file({self.internal.resolve()})", coder_settings["permissions"]["deny"])
        self.assertIn(f"write_file({self.records.resolve()})", coder_settings["permissions"]["deny"])

        reviewer_settings = build_antigravity_settings(self._req("REVIEWER", "antigravity"))
        self.assertIn(f"read_file({self.review.resolve()})", reviewer_settings["permissions"]["allow"])
        self.assertIn(f"write_file({self.review.resolve()})", reviewer_settings["permissions"]["deny"])
        self.assertIn(f"write_file({self.workspace.resolve()})", reviewer_settings["permissions"]["deny"])

        # Every Antigravity prompt (even short multiline text) is written to a read-only
        # prompt file with a single-line `--print` directive so Windows `.cmd` wrappers
        # never truncate arguments at the first newline.
        short_multiline = "# Role: Reviewer\nLine 2: spec\nLine 3: diff\n"
        cmd = build_antigravity_command(
            exe,
            self._req("REVIEWER", "antigravity", prompt=short_multiline),
            settings_path=self.inv / "agy-settings.json",
        )
        self.assertTrue((self.records / "current_input.md").is_file())
        self.assertEqual((self.records / "current_input.md").read_text(encoding="utf-8"), short_multiline)
        self.assertNotIn("\n", cmd[-1])
        self.assertNotIn("\r", cmd[-1])
        self.assertIn("current_input.md", cmd[-1])

    def test_antigravity_grants_readonly_git_install_root_and_prepends_path(self) -> None:
        # Simulate a bundled Git installation layout (e.g. GitHub Desktop's resources/app/git).
        git_root = self.tmp / "GitHubDesktop" / "app-4.0.0" / "resources" / "app" / "git"
        git_cmd = git_root / "cmd"
        (git_root / "ucrt64").mkdir(parents=True)
        git_cmd.mkdir(parents=True)

        req = InvocationRequest(
            role="REVIEWER",
            config=RoleConfig(harness="antigravity", model="sample-model", effort="low"),
            prompt="Review.",
            cwd=self.scratch,
            records_dir=self.records,
            internal_dir=self.internal,
            original_project=self.original,
            invocation_dir=self.inv,
            stop_flag=self.inv / "stop.flag",
            review_dir=self.review,
            git_bin_dir=git_cmd,
        )
        settings = build_antigravity_settings(req)
        self.assertIn(f"read_file({git_root.resolve()})", settings["permissions"]["allow"])
        self.assertIn(f"write_file({git_root.resolve()})", settings["permissions"]["deny"])
        self.assertNotIn(f"write_file({git_root.resolve()})", settings["permissions"]["allow"])

        env = _build_child_env(req)
        first_path_entry = env["PATH"].split(";")[0] if ";" in env["PATH"] else env["PATH"].split(":")[0]
        self.assertEqual(Path(first_path_entry).resolve(), git_cmd.resolve())

    def test_vibe_command_uses_prompt_file_and_omits_model_on_resume(self) -> None:
        exe = Path("C:/fake/vibe.exe")
        prompt_file = self.inv / "prompt.md"
        export_dir = self.inv / "export"

        fresh_cmd = build_vibe_command(
            exe, self._req("CODER", "vibe"), prompt_file=prompt_file, export_dir=export_dir
        )
        self.assertIn("--prompt-file", fresh_cmd)
        self.assertIn("--model", fresh_cmd)
        self.assertIn("--thinking", fresh_cmd)

        resumed_cmd = build_vibe_command(
            exe, self._req("CODER", "vibe", session_id="vibe-C"), prompt_file=prompt_file, export_dir=export_dir
        )
        self.assertIn("--resume", resumed_cmd)
        self.assertNotIn("--model", resumed_cmd)
        self.assertNotIn("--thinking", resumed_cmd)

    def test_child_env_strips_only_coordinator_src_and_sets_reviewer_git_locks(self) -> None:
        coord_src = Path(__file__).resolve().parents[1] / "src"
        user_lib = self.tmp / "user-lib"
        user_lib.mkdir()
        with mock.patch.dict(
            os.environ,
            {"PYTHONPATH": os.pathsep.join([str(coord_src), str(user_lib)])},
            clear=False,
        ):
            rev_env = _build_child_env(self._req("REVIEWER", "codex"))
            coder_env = _build_child_env(self._req("CODER", "codex"))

        self.assertEqual(rev_env.get("PYTHONPATH"), str(user_lib))
        self.assertEqual(rev_env.get("GIT_OPTIONAL_LOCKS"), "0")
        self.assertNotIn("GIT_OPTIONAL_LOCKS", coder_env)

        with mock.patch.dict(os.environ, {"PYTHONPATH": str(coord_src)}, clear=False):
            cleaned = _build_child_env(self._req("CODER", "codex"))
        self.assertNotIn("PYTHONPATH", cleaned)


class NativeParserSafetyTests(unittest.TestCase):
    def test_codex_rejects_missing_turn_completed_mismatch_and_wrong_session(self) -> None:
        good = "\n".join(
            [
                json.dumps({"type": "thread.started", "thread_id": "t-1"}),
                json.dumps({"type": "turn.started"}),
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "i0",
                            "type": "agent_message",
                            "text": "Checked everything.\n\nAPPROVE",
                            "phase": "final_answer",
                        },
                    }
                ),
                json.dumps({"type": "turn.completed"}),
            ]
        )
        parsed = parse_codex_output(good, expected_session_id="t-1")
        self.assertEqual(parsed.session_id, "t-1")
        self.assertEqual(parse_decision("REVIEWER", parsed.final_text).decision, "APPROVE")

        # Missing terminal turn.completed
        truncated = "\n".join(good.splitlines()[:-1])
        with self.assertRaises(HarnessError):
            parse_codex_output(truncated)

        # Wrong resumed session ID
        with self.assertRaises(HarnessError):
            parse_codex_output(good, expected_session_id="t-other")

        # Disagreement with `-o` last-message file
        with tempfile.TemporaryDirectory() as td:
            lm = Path(td) / "last.txt"
            lm.write_text("Different message\nREQUEST_CHANGES\n", encoding="utf-8")
            with self.assertRaises(HarnessError):
                parse_codex_output(good, last_message_path=lm)

    def test_antigravity_ignores_done_step_without_terminal_success_result(self) -> None:
        only_step = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 1,
                    "state": "DONE",
                    "step_type": "agent_response",
                    "response": "Looks good\n\nAPPROVE",
                },
            }
        )
        with self.assertRaises(HarnessError):
            parse_antigravity_output(only_step)

        error_result = json.dumps(
            {
                "event": "result",
                "result": {
                    "conversation_id": "c-1",
                    "status": "ERROR",
                    "response": "Looks good\n\nAPPROVE",
                },
            }
        )
        with self.assertRaises(HarnessError):
            parse_antigravity_output(error_result)

        good = json.dumps(
            {
                "event": "result",
                "result": {
                    "conversation_id": "c-1",
                    "status": "SUCCESS",
                    "response": "Verified.\n\nAPPROVE\n",
                },
            }
        )
        parsed = parse_antigravity_output(good, expected_session_id="c-1")
        self.assertEqual(parsed.session_id, "c-1")
        self.assertEqual(parse_decision("REVIEWER", parsed.final_text).decision, "APPROVE")

        with self.assertRaises(HarnessError):
            parse_antigravity_output(good, expected_session_id="c-other")

    def test_vibe_replayed_history_rejects_stale_turn_and_unlinked_answer(self) -> None:
        history = [
            {"id": "u1", "sessionId": "s1", "turnId": "t1", "role": "user", "source": "turn_start"},
            {
                "id": "a1",
                "sessionId": "s1",
                "turnId": "t1",
                "inputEntryId": "u1",
                "type": "message",
                "role": "assistant",
                "generationStatus": "completed",
                "outcome": {"type": "committed"},
                "content": [{"type": "text", "text": "Old turn.\n\nAPPROVE"}],
            },
            {"id": "u2", "sessionId": "s1", "turnId": "t2", "role": "user", "source": "turn_start"},
            {
                "id": "a2",
                "sessionId": "s1",
                "turnId": "t2",
                "inputEntryId": "u2",
                "type": "message",
                "role": "assistant",
                "generationStatus": "completed",
                "outcome": {"type": "committed"},
                "content": [{"type": "text", "text": "New review.\n\nREQUEST_CHANGES"}],
            },
        ]
        # Valid turn 2 returns REQUEST_CHANGES, never old APPROVE
        parsed = parse_vibe_output(json.dumps(history), expected_user_turns=2, expected_session_id="s1")
        self.assertEqual(parse_decision("REVIEWER", parsed.final_text).decision, "REQUEST_CHANGES")

        # Turn 2 missing assistant reply -> STOP (never reuse old APPROVE)
        with self.assertRaises(HarnessError):
            parse_vibe_output(json.dumps(history[:3]), expected_user_turns=2, expected_session_id="s1")

        # Turn 2 missing new user input altogether -> STOP
        with self.assertRaises(HarnessError):
            parse_vibe_output(json.dumps(history[:2]), expected_user_turns=2, expected_session_id="s1")

        # Mismatched inputEntryId -> STOP
        bad_link = copy.deepcopy(history)
        bad_link[-1]["inputEntryId"] = "u1"
        with self.assertRaises(HarnessError):
            parse_vibe_output(json.dumps(bad_link), expected_user_turns=2, expected_session_id="s1")

    def test_finalize_invocation_rejects_approve_on_failure_incomplete_stop_or_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stdout_path = root / "stdout.raw"
            stderr_path = root / "stderr.raw"
            stderr_path.write_text("", encoding="utf-8")
            valid_approve_stream = json.dumps(
                {
                    "event": "result",
                    "result": {
                        "conversation_id": "conv-1",
                        "status": "SUCCESS",
                        "response": "Everything passed.\n\nAPPROVE\n",
                    },
                }
            )
            stdout_path.write_text(valid_approve_stream + "\n", encoding="utf-8")

            # Clean control succeeds and returns APPROVE.
            clean = _finalize_invocation(
                ProcessResult(
                    started=True,
                    exit_code=0,
                    stdout_path=stdout_path,
                    stderr_path=stderr_path,
                    interrupted=False,
                    timed_out=False,
                    termination_confirmed=True,
                    stream_complete=True,
                ),
                parse_antigravity_output,
            )
            self.assertTrue(clean.completed)
            self.assertEqual(parse_decision("REVIEWER", clean.final_text).decision, "APPROVE")

            # Every abnormal outcome MUST reject the stdout APPROVE payload.
            bad_cases = [
                ("nonzero_exit", dict(exit_code=1, interrupted=False, timed_out=False, termination_confirmed=True, stream_complete=True)),
                ("stream_incomplete", dict(exit_code=0, interrupted=False, timed_out=False, termination_confirmed=True, stream_complete=False)),
                ("interrupted", dict(exit_code=0, interrupted=True, timed_out=False, termination_confirmed=True, stream_complete=True)),
                ("timed_out", dict(exit_code=0, interrupted=False, timed_out=True, termination_confirmed=True, stream_complete=True)),
                ("termination_unconfirmed", dict(exit_code=0, interrupted=False, timed_out=False, termination_confirmed=False, stream_complete=True)),
            ]
            for label, kwargs in bad_cases:
                with self.subTest(case=label):
                    res = _finalize_invocation(
                        ProcessResult(
                            started=True,
                            stdout_path=stdout_path,
                            stderr_path=stderr_path,
                            **kwargs,
                        ),
                        parse_antigravity_output,
                    )
                    self.assertFalse(res.completed)
                    self.assertIsNone(res.final_text)

    def test_tool_output_approve_does_not_override_request_changes_in_codex_and_antigravity(self) -> None:
        codex_stream = "\n".join(
            [
                json.dumps({"type": "thread.started", "thread_id": "t-tool"}),
                json.dumps({"type": "turn.started"}),
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "i1",
                            "type": "command_execution",
                            "command": "python test.py",
                            "aggregated_output": "test helper printed:\nAPPROVE\n",
                            "exit_code": 1,
                            "status": "completed",
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "i2",
                            "type": "agent_message",
                            "text": "Test output printed APPROVE, but the assertion failed.\n\nREQUEST_CHANGES",
                            "phase": "final_answer",
                        },
                    }
                ),
                json.dumps({"type": "turn.completed"}),
            ]
        )
        codex_parsed = parse_codex_output(codex_stream)
        self.assertEqual(parse_decision("REVIEWER", codex_parsed.final_text).decision, "REQUEST_CHANGES")

        agy_stream = "\n".join(
            [
                json.dumps(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 1,
                            "state": "DONE",
                            "step_type": "tool",
                            "tool_name": "run_command",
                            "tool_info": {
                                "name": "run_command",
                                "output": "Command output:\nAPPROVE\n",
                            },
                        },
                    }
                ),
                json.dumps(
                    {
                        "event": "result",
                        "result": {
                            "conversation_id": "c-tool",
                            "status": "SUCCESS",
                            "response": "Tool printed APPROVE as a diagnostic; comma escaping is still broken.\n\nREQUEST_CHANGES\n",
                        },
                    }
                ),
            ]
        )
        agy_parsed = parse_antigravity_output(agy_stream)
        self.assertEqual(parse_decision("REVIEWER", agy_parsed.final_text).decision, "REQUEST_CHANGES")

    @unittest.skipUnless(CAPTURE_ROOT is not None and CAPTURE_ROOT.is_dir(), "Optional CLI recordings not provided.")
    def test_replay_against_optional_recordings(self) -> None:
        assert CAPTURE_ROOT is not None
        # First recording set includes Antigravity output and Codex excerpts. These are
        # sanitized excerpts that omitted `turn.started`, so confirm strict refusal
        # without `turn.started` and exact decision parsing once `turn.started` is present.
        runs_01 = json.loads((CAPTURE_ROOT / "01" / "captures" / "runs.json").read_text(encoding="utf-8"))["runs"]
        for run in runs_01:
            if run["harness"] == "agy":
                raw = (CAPTURE_ROOT / "01" / "captures" / run["stdoutExcerpt"]).read_text(encoding="utf-8")
                parsed = parse_antigravity_output(raw)
                decision = parse_decision(run["role"].upper(), parsed.final_text).decision
                self.assertEqual(decision, run["expectedDecision"], msg=f"Unexpected decision for {run['id']}")
            elif run["harness"] == "codex":
                raw = (CAPTURE_ROOT / "01" / "captures" / run["stdoutExcerpt"]).read_text(encoding="utf-8")
                with self.assertRaises(HarnessError):
                    parse_codex_output(raw)
                reconstructed = '{"type":"turn.started"}\n' + raw
                parsed = parse_codex_output(reconstructed)
                decision = parse_decision(run["role"].upper(), parsed.final_text).decision
                self.assertEqual(decision, run["expectedDecision"], msg=f"Unexpected decision for {run['id']}")

        # Replay complete turns from all three agent CLIs.
        idx_02 = json.loads((CAPTURE_ROOT / "02" / "captures" / "index.json").read_text(encoding="utf-8"))["runs"]
        for run in idx_02:
            raw = (CAPTURE_ROOT / "02" / "captures" / run["stdout"]).read_text(encoding="utf-8")
            role = run["role"].upper()
            expected_sess = run["session"] if run["explicit_resume"] else None
            if run["case"] == "codex":
                parsed = parse_codex_output(raw, expected_session_id=expected_sess)
            elif run["case"] == "agy":
                parsed = parse_antigravity_output(raw, expected_session_id=expected_sess)
            else:
                expected_turns = 2 if run["turn"] == 4 else 1
                parsed = parse_vibe_output(
                    raw, expected_user_turns=expected_turns, expected_session_id=expected_sess
                )
            self.assertEqual(parsed.session_id, run["session"])
            self.assertEqual(parse_decision(role, parsed.final_text).decision, run["expected"])

        # Interrupted Antigravity streams must fail native completion parsing.
        for name in ("agy-manual", "agy-timed"):
            raw = (CAPTURE_ROOT / "05" / "captures" / name / "stdout.jsonl").read_text(encoding="utf-8")
            with self.assertRaises(HarnessError, msg=f"Interrupted {name} must not parse as complete"):
                parse_antigravity_output(raw)

        # Codex completed escalation excerpts match their `-o final.txt` files
        for name in ("codex-manual", "codex-packaged", "codex-shell"):
            cap_dir = CAPTURE_ROOT / "05" / "captures" / name
            reconstructed = '{"type":"turn.started"}\n' + (cap_dir / "stdout.jsonl").read_text(encoding="utf-8")
            parsed = parse_codex_output(
                reconstructed,
                last_message_path=cap_dir / "final.txt",
            )
            self.assertEqual(parse_decision("REVIEWER", parsed.final_text).decision, "ESCALATE")


if __name__ == "__main__":
    unittest.main()
