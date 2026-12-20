"""End-to-end CLI tests using disposable local `.cmd` harness shims (zero model quota).

Exercises the complete real process pipeline on Windows:
  `python -m coordinator start` -> `harnesses.invoke_agent` -> `proc.run_bounded_process`
  -> Windows Job Object (`_launch.py`) -> separate `python -m coordinator stop` process
  and per-invocation `--timeout`, plus CLI validation refusals.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from coordinator.git_ops import find_git_executable, run_git
from coordinator.state import TaskPaths

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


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


class CliEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="coord-cli-e2e-"))
        self.project = self.tmp / "proj"
        self.project.mkdir()
        run_git(["-C", str(self.project), "init", "-q"])
        (self.project / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        self.base_sha = _commit_all(self.project, "base")

        self.spec = self.tmp / "spec.md"
        self.spec.write_text("# Spec\nUpdate VALUE to 2.\n", encoding="utf-8")
        self.git_exe = find_git_executable()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _base_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        env["COORDINATOR_GIT"] = str(self.git_exe)
        if extra:
            env.update(extra)
        return env

    def _make_codex_shim(self, script_body: str) -> Path:
        py_script = self.tmp / f"shim_{abs(hash(script_body)) % 100000}.py"
        py_script.write_text(script_body, encoding="utf-8")
        wrapper = py_script.with_suffix(".cmd")
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{py_script}" %*\r\n', encoding="utf-8")
        return wrapper

    def test_cli_refuses_vibe_and_missing_initial_commit_without_creating_task(self) -> None:
        settings = self.tmp / "vibe-roles.json"
        settings.write_text(
            json.dumps({"coder": {"harness": "vibe"}, "reviewer": {"harness": "codex"}}),
            encoding="utf-8",
        )
        task_dir = self.tmp / "tasks" / "blocked-vibe"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "coordinator",
                "start",
                "--project",
                str(self.project),
                "--spec",
                str(self.spec),
                "--task",
                str(task_dir),
                "--settings",
                str(settings),
            ],
            env=self._base_env(),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 1)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["outcome"], "error")
        self.assertIn("OS-level", payload["error"])
        self.assertFalse(task_dir.exists())

    def test_cli_manual_stop_terminates_active_child_and_prevents_late_writes(self) -> None:
        marker_file = self.tmp / "child-markers.txt"
        # Fake codex shim spawns a child writer that pulses markers every 40ms.
        shim = self._make_codex_shim(
            f"""
import subprocess, sys, time
marker = {str(marker_file)!r}
child_code = (
    "import sys, time\\n"
    "for i in range(500):\\n"
    "    with open(sys.argv[1], 'a', encoding='utf-8') as f:\\n"
    "        f.write(f'{{i}}\\\\n'); f.flush()\\n"
    "    time.sleep(0.04)\\n"
)
p = subprocess.Popen([sys.executable, "-c", child_code, marker])
p.wait()
# Even if it ever reached here, it would emit a fake SUBMIT/APPROVE.
print('{{"type":"thread.started","thread_id":"t1"}}')
print('{{"type":"turn.started"}}')
print('{{"type":"item.completed","item":{{"id":"i0","type":"agent_message","text":"Late\\nSUBMIT","phase":"final_answer"}}}}')
print('{{"type":"turn.completed"}}')
"""
        )
        settings = self.tmp / "roles.json"
        settings.write_text(
            json.dumps(
                {
                    "coder": {"harness": "codex", "model": "mock-coder", "effort": "low"},
                    "reviewer": {"harness": "codex", "model": "mock-rev", "effort": "low"},
                    "review_limit": 3,
                }
            ),
            encoding="utf-8",
        )
        task_dir = self.tmp / "tasks" / "manual-stop-e2e"
        env = self._base_env({"COORDINATOR_CODEX": str(shim)})

        runner = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "coordinator",
                "start",
                "--project",
                str(self.project),
                "--spec",
                str(self.spec),
                "--task",
                str(task_dir),
                "--settings",
                str(settings),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        try:
            # Wait until the child is confirmed actively writing markers.
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if marker_file.is_file() and len(marker_file.read_text(encoding="utf-8").splitlines()) >= 3:
                    break
                time.sleep(0.05)
            self.assertTrue(marker_file.is_file(), "Child writer never started!")
            self.assertGreaterEqual(len(marker_file.read_text(encoding="utf-8").splitlines()), 3)

            # Bug 5 E2E check: `coordinator inspect` on a healthy running task must NOT claim uncertainty.
            insp_proc = subprocess.run(
                [sys.executable, "-m", "coordinator", "inspect", "--task", str(task_dir)],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(insp_proc.returncode, 0, insp_proc.stderr)
            insp_payload = json.loads(insp_proc.stdout)
            self.assertEqual(insp_payload["outcome"], "running")
            self.assertTrue(insp_payload["running"])
            self.assertFalse(insp_payload["termination_uncertain"])
            self.assertIn("coordinator stop", "\n".join(insp_payload["next_actions"]))
            self.assertNotIn("--confirm-terminated", "\n".join(insp_payload["next_actions"]))

            # Issue `coordinator stop` from an independent process.
            stop_proc = subprocess.run(
                [sys.executable, "-m", "coordinator", "stop", "--task", str(task_dir), "--wait", "10"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(stop_proc.returncode, 0, stop_proc.stderr)
            stop_payload = json.loads(stop_proc.stdout)
            self.assertEqual(stop_payload["stop_status"], "stop_confirmed")

            out, err = runner.communicate(timeout=10)
            self.assertEqual(runner.returncode, 0, err)
            run_payload = json.loads(out)
            self.assertEqual(run_payload["outcome"], "stopped")
            self.assertFalse(run_payload["termination_uncertain"])
            self.assertTrue(run_payload["needs_restore"])
            self.assertIsNone(run_payload["submission"])

            # Verify zero late writes after confirmed stop.
            lines_at_stop = marker_file.read_text(encoding="utf-8").splitlines()
            time.sleep(0.35)
            self.assertEqual(lines_at_stop, marker_file.read_text(encoding="utf-8").splitlines())
        finally:
            if runner.poll() is None:
                runner.kill()
                runner.wait(timeout=5)

    def test_cli_timeout_interrupts_slow_invocation_cleanly(self) -> None:
        shim = self._make_codex_shim("import time\ntime.sleep(30)\n")
        settings = self.tmp / "timeout-roles.json"
        settings.write_text(
            json.dumps(
                {
                    "coder": {"harness": "codex"},
                    "reviewer": {"harness": "codex"},
                    "review_limit": 2,
                }
            ),
            encoding="utf-8",
        )
        task_dir = self.tmp / "tasks" / "timeout-e2e"
        env = self._base_env({"COORDINATOR_CODEX": str(shim)})

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "coordinator",
                "start",
                "--project",
                str(self.project),
                "--spec",
                str(self.spec),
                "--task",
                str(task_dir),
                "--settings",
                str(settings),
                "--timeout",
                "1",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 1)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["outcome"], "timeout")
        self.assertFalse(payload["termination_uncertain"])
        self.assertTrue(payload["needs_restore"])
        self.assertTrue(TaskPaths(task_dir).state_file.is_file())

    def test_cli_mixed_codex_coder_and_antigravity_reviewer_full_cycle_to_accept(self) -> None:
        # Codex shim: reads prompt on stdin, finds workspace from --add-dir, writes app.py,
        # emits authentic Codex JSONL + `-o` last-message file.
        codex_shim = self._make_codex_shim(
            r"""
import json, sys
from pathlib import Path

args = sys.argv[1:]
prompt = sys.stdin.read()
ws = Path(args[args.index("--add-dir") + 1])
last_msg = Path(args[args.index("-o") + 1])
is_resume = "resume" in args

if not is_resume:
    (ws / "app.py").write_text("VALUE = 999\n", encoding="utf-8")
    text = "Set VALUE = 999 in app.py.\n\nSUBMIT"
else:
    sess = args[args.index("resume") + 1]
    assert sess == "codex-thread-42", f"Unexpected session: {sess}"
    assert "VALUE must be 2" in prompt
    (ws / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    text = "Corrected VALUE = 2 per reviewer feedback.\n\nSUBMIT"

last_msg.write_text(text, encoding="utf-8")
print(json.dumps({"type": "thread.started", "thread_id": "codex-thread-42"}))
print(json.dumps({"type": "turn.started"}))
print(json.dumps({"type": "item.completed", "item": {"id": "i0", "type": "agent_message", "text": text, "phase": "final_answer"}}))
print(json.dumps({"type": "turn.completed"}))
"""
        )

        # Antigravity shim: runs through a real `.cmd` wrapper on Windows, verifies `--print`
        # is a single line with zero newlines, reads the full multiline prompt from
        # `records/current_input.md` (verifying spec + discussion + diff), and returns
        # authentic stream-json terminal results.
        agy_shim = self._make_codex_shim(
            r"""
import json, re, sys
from pathlib import Path

args = sys.argv[1:]
settings_path = Path(args[args.index("--settings") + 1])
settings = json.loads(settings_path.read_text(encoding="utf-8"))
assert settings["enableTerminalSandbox"] is True
assert settings["toolPermission"] == "proceed-in-sandbox"
assert settings["allowNonWorkspaceAccess"] is False

# Verify Bug 3 fix: --print must be single-line and point to readable current_input.md.
print_arg = args[args.index("--print") + 1]
assert "\n" not in print_arg and "\r" not in print_arg, f"Multiline --print arg: {print_arg!r}"
match = re.search(r"in (.+?current_input\.md)", print_arg)
assert match, f"Prompt file path missing from --print arg: {print_arg!r}"
prompt_file = Path(match.group(1))
assert prompt_file.is_file(), f"Prompt file missing: {prompt_file}"
full_prompt = prompt_file.read_text(encoding="utf-8")
assert "Update VALUE to 2." in full_prompt, "Spec missing from prompt file!"
assert "## Complete Public Discussion" in full_prompt, "Discussion section missing!"
assert "## Latest Incremental Diff" in full_prompt, "Diff section missing!"

# Extract read-only review directory from allow rules.
review_dir = None
for rule in settings["permissions"]["allow"]:
    if rule.startswith("read_file(") and rule.endswith(")") and "review" in rule:
        review_dir = Path(rule[len("read_file("):-1])
assert review_dir is not None and (review_dir / "app.py").is_file()
content = (review_dir / "app.py").read_text(encoding="utf-8").strip()

if content == "VALUE = 2":
    resp = "Verified VALUE = 2 in pinned review checkout.\n\nAPPROVE\n"
    conv = "agy-rev-2"
else:
    resp = f"Found `{content}`, but VALUE must be 2.\n\nREQUEST_CHANGES\n"
    conv = "agy-rev-1"

print(json.dumps({"event": "init", "init": {"conversation_id": conv, "model": "mock-agy", "sandbox": True}}))
print(json.dumps({"event": "result", "result": {"conversation_id": conv, "status": "SUCCESS", "response": resp, "num_turns": 1}}))
"""
        )

        settings = self.tmp / "mixed-roles.json"
        settings.write_text(
            json.dumps(
                {
                    "coder": {"harness": "codex", "model": "mock-codex", "effort": "low"},
                    "reviewer": {"harness": "antigravity", "model": "mock-agy", "effort": "low"},
                    "review_limit": 5,
                }
            ),
            encoding="utf-8",
        )
        task_dir = self.tmp / "tasks" / "mixed-e2e"
        env = self._base_env(
            {"COORDINATOR_CODEX": str(codex_shim), "COORDINATOR_AGY": str(agy_shim)}
        )

        start_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "coordinator",
                "start",
                "--project",
                str(self.project),
                "--spec",
                str(self.spec),
                "--task",
                str(task_dir),
                "--settings",
                str(settings),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(start_proc.returncode, 0, start_proc.stderr + "\n" + start_proc.stdout)
        start_payload = json.loads(start_proc.stdout)
        self.assertEqual(start_payload["outcome"], "approved")
        self.assertEqual(start_payload["reviews_used"], 2)
        approved_sha = start_payload["submission"]
        self.assertEqual(start_payload["effective_settings"]["reviewer"]["model"], "mock-agy")
        # Bug 3 cleanup check: temp prompt file must be deleted after the Antigravity turn finishes.
        self.assertFalse((TaskPaths(task_dir).records_dir / "current_input.md").exists())

        note = self.tmp / "accept.md"
        note.write_text("Squash-merged VALUE = 2 and verified.\n", encoding="utf-8")
        acc_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "coordinator",
                "accept",
                "--task",
                str(task_dir),
                "--submission",
                approved_sha,
                "--note",
                str(note),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(acc_proc.returncode, 0, acc_proc.stderr + "\n" + acc_proc.stdout)
        acc_payload = json.loads(acc_proc.stdout)
        self.assertEqual(acc_payload["outcome"], "accepted")
        self.assertTrue(acc_payload["cleanup_complete"])
        self.assertEqual(sorted(p.name for p in task_dir.iterdir()), ["final-evaluation.md", "specification.md"])

    def test_cli_rejects_null_or_bool_settings_and_misplaced_reopen(self) -> None:
        bad_configs = [
            ("null_review_limit", {"coder": {"harness": "codex"}, "reviewer": {"harness": "codex"}, "review_limit": None}),
            ("bool_review_limit", {"coder": {"harness": "codex"}, "reviewer": {"harness": "codex"}, "review_limit": True}),
            ("bool_timeout", {"coder": {"harness": "codex"}, "reviewer": {"harness": "codex"}, "invocation_timeout": True}),
        ]
        for label, cfg in bad_configs:
            with self.subTest(case=label):
                settings = self.tmp / f"{label}.json"
                settings.write_text(json.dumps(cfg), encoding="utf-8")
                task_dir = self.tmp / "tasks" / label
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "coordinator",
                        "start",
                        "--project",
                        str(self.project),
                        "--spec",
                        str(self.spec),
                        "--task",
                        str(task_dir),
                        "--settings",
                        str(settings),
                    ],
                    env=self._base_env(),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 1)
                payload = json.loads(proc.stdout)
                self.assertEqual(payload["outcome"], "error")
                self.assertFalse(task_dir.exists())

        # Misplaced --reopen on an escalated (non-approved) task must return a JSON error.
        escalating_shim = self._make_codex_shim(
            r"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
sys.stdin.read()
last_msg = Path(args[args.index("-o") + 1])
text = "Need clarification before coding.\n\nESCALATE"
last_msg.write_text(text, encoding="utf-8")
print(json.dumps({"type": "thread.started", "thread_id": "t-esc"}))
print(json.dumps({"type": "turn.started"}))
print(json.dumps({"type": "item.completed", "item": {"id": "i0", "type": "agent_message", "text": text, "phase": "final_answer"}}))
print(json.dumps({"type": "turn.completed"}))
"""
        )
        esc_settings = self.tmp / "esc-roles.json"
        esc_settings.write_text(
            json.dumps({"coder": {"harness": "codex"}, "reviewer": {"harness": "codex"}, "review_limit": 2}),
            encoding="utf-8",
        )
        esc_task = self.tmp / "tasks" / "misplaced-reopen"
        env = self._base_env({"COORDINATOR_CODEX": str(escalating_shim)})
        start_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "coordinator",
                "start",
                "--project",
                str(self.project),
                "--spec",
                str(self.spec),
                "--task",
                str(esc_task),
                "--settings",
                str(esc_settings),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(start_proc.returncode, 0, start_proc.stderr)
        self.assertEqual(json.loads(start_proc.stdout)["outcome"], "escalated")

        clar = self.tmp / "clar.md"
        clar.write_text("Clarification text.\n", encoding="utf-8")
        reopen_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "coordinator",
                "continue",
                "--task",
                str(esc_task),
                "--reopen",
                "--instructions",
                str(clar),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(reopen_proc.returncode, 1)
        reopen_payload = json.loads(reopen_proc.stdout)
        self.assertEqual(reopen_payload["outcome"], "error")
        self.assertIn("--reopen", reopen_payload["error"])


if __name__ == "__main__":
    unittest.main()
