"""Real Windows Job Object tests for manual stop, timeout, and child-tree containment."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from coordinator.proc import INTERRUPTED_EXIT_CODE, run_bounded_process

# Helper script that spawns a nested grandchild writing timestamped markers into scratch.
_PARENT_SPAWNS_WRITER = r"""
import subprocess, sys, time
marker_file = sys.argv[1]
child_code = (
    "import sys, time\n"
    "p = sys.argv[1]\n"
    "for i in range(500):\n"
    "    with open(p, 'a', encoding='utf-8') as f:\n"
    "        f.write(f'{i}\\n')\n"
    "        f.flush()\n"
    "    time.sleep(0.05)\n"
)
child = subprocess.Popen([sys.executable, "-c", child_code, marker_file])
child.wait()
"""


class BoundedProcessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="coord-proc-test-"))
        self.scratch = self.tmp / "scratch"
        self.scratch.mkdir()
        self.inv_dir = self.tmp / "inv"
        self.inv_dir.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_clean_completion_with_stdin_and_unicode(self) -> None:
        stop_flag = self.inv_dir / "stop.flag"
        code = "import sys; data = sys.stdin.read(); print('GOT:' + data.strip()); sys.stderr.write('diag\\n')"
        res = run_bounded_process(
            [sys.executable, "-c", code],
            cwd=self.scratch,
            env=os.environ,
            invocation_dir=self.inv_dir,
            stop_flag=stop_flag,
            stdin_text="Example, Alex — €42\n",
            timeout_seconds=10.0,
        )
        self.assertTrue(res.started)
        self.assertEqual(res.exit_code, 0)
        self.assertFalse(res.interrupted)
        self.assertFalse(res.timed_out)
        self.assertTrue(res.termination_confirmed)
        self.assertTrue(res.stream_complete)
        self.assertEqual(res.read_stdout().strip(), "GOT:Example, Alex — €42")
        self.assertEqual(res.read_stderr().strip(), "diag")

    def test_job_query_error_after_launch_is_not_confirmed(self) -> None:
        with mock.patch("coordinator.proc._job_remaining_process_count", side_effect=OSError("query failed")):
            result = run_bounded_process(
                [sys.executable, "-c", "pass"], cwd=self.scratch, env=os.environ,
                invocation_dir=self.inv_dir, stop_flag=self.inv_dir / "stop.flag", timeout_seconds=5,
            )
        self.assertFalse(result.termination_confirmed)
        self.assertIn("query failed", result.diagnostics)

    def test_manual_stop_terminates_grandchild_and_prevents_late_writes(self) -> None:
        stop_flag = self.inv_dir / "stop.flag"
        marker = self.scratch / "markers.txt"

        def trigger_stop_after_markers() -> None:
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                if marker.is_file() and len(marker.read_text(encoding="utf-8").splitlines()) >= 3:
                    stop_flag.write_text("stop now\n", encoding="utf-8")
                    return
                time.sleep(0.03)

        stopper = threading.Thread(target=trigger_stop_after_markers, daemon=True)
        stopper.start()

        res = run_bounded_process(
            [sys.executable, "-c", _PARENT_SPAWNS_WRITER, str(marker)],
            cwd=self.scratch,
            env=os.environ,
            invocation_dir=self.inv_dir,
            stop_flag=stop_flag,
            timeout_seconds=15.0,
        )
        stopper.join(timeout=2.0)

        self.assertTrue(res.started)
        self.assertTrue(res.interrupted)
        self.assertFalse(res.timed_out)
        self.assertTrue(res.termination_confirmed)
        if os.name == "nt":
            self.assertEqual(res.exit_code, INTERRUPTED_EXIT_CODE)

        # Confirm the grandchild actually ran before stop AND stopped writing afterward.
        lines_at_stop = marker.read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(lines_at_stop), 3)
        time.sleep(0.35)
        lines_later = marker.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines_at_stop, lines_later, "Late writes occurred after confirmed stop!")

    def test_timeout_uses_same_job_termination_and_stops_grandchild(self) -> None:
        stop_flag = self.inv_dir / "stop.flag"
        marker = self.scratch / "timeout-markers.txt"

        res = run_bounded_process(
            [sys.executable, "-c", _PARENT_SPAWNS_WRITER, str(marker)],
            cwd=self.scratch,
            env=os.environ,
            invocation_dir=self.inv_dir,
            stop_flag=stop_flag,
            timeout_seconds=0.6,
        )
        self.assertTrue(res.started)
        self.assertFalse(res.interrupted)
        self.assertTrue(res.timed_out)
        self.assertTrue(res.termination_confirmed)
        if os.name == "nt":
            self.assertEqual(res.exit_code, INTERRUPTED_EXIT_CODE)

        self.assertTrue(marker.is_file())
        lines_at_timeout = marker.read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(lines_at_timeout), 1)
        time.sleep(0.35)
        lines_later = marker.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines_at_timeout, lines_later, "Late writes occurred after timeout!")

    def test_lingering_grandchild_after_root_exit_is_terminated_by_job(self) -> None:
        stop_flag = self.inv_dir / "stop.flag"
        marker = self.scratch / "linger-markers.txt"
        spawner = r"""
import subprocess, sys, time
marker = sys.argv[1]
child = (
    "import sys, time\n"
    "for i in range(500):\n"
    "    with open(sys.argv[1], 'a', encoding='utf-8') as f:\n"
    "        f.write(f'{i}\\n'); f.flush()\n"
    "    time.sleep(0.04)\n"
)
# Spawn grandchild and exit immediately without waiting for it.
subprocess.Popen([sys.executable, "-c", child, marker], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.2)
"""
        res = run_bounded_process(
            [sys.executable, "-c", spawner, str(marker)],
            cwd=self.scratch,
            env=os.environ,
            invocation_dir=self.inv_dir,
            stop_flag=stop_flag,
            timeout_seconds=10.0,
        )
        self.assertTrue(res.started)
        self.assertEqual(res.exit_code, 0)
        self.assertTrue(res.termination_confirmed)
        self.assertTrue(marker.is_file())
        lines_after = marker.read_text(encoding="utf-8").splitlines()
        time.sleep(0.35)
        self.assertEqual(lines_after, marker.read_text(encoding="utf-8").splitlines())


if __name__ == "__main__":
    unittest.main()
