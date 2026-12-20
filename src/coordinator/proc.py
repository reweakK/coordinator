"""Bounded local subprocess execution with Windows Job Object containment.

Both manual stop requests (via `stop_flag`) and optional per-invocation timeouts
use the exact same termination and verification procedure:
1. Assign a gated launcher to a private unnamed Windows Job Object before it
   starts the target CLI, so the CLI and all child processes inherit membership.
2. Drain stdout and stderr concurrently to invocation-owned files.
3. On manual stop or timeout, check whether the process already finished; if not,
   call `TerminateJobObject(job, 55)` and verify via `QueryInformationJobObject`
   that zero processes remain in the job and all pipes reached EOF.
4. If termination cannot be confirmed, report `termination_confirmed=False` so
   the coordinator blocks restoration, restart, and cleanup (G6).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

INTERRUPTED_EXIT_CODE = 55
_LAUNCH_SCRIPT = Path(__file__).with_name("_launch.py")


@dataclass(frozen=True)
class ProcessResult:
    started: bool
    exit_code: int | None
    stdout_path: Path
    stderr_path: Path
    interrupted: bool
    timed_out: bool
    termination_confirmed: bool
    stream_complete: bool
    diagnostics: str = ""

    def read_stdout(self) -> str:
        if not self.stdout_path.is_file():
            return ""
        return self.stdout_path.read_text(encoding="utf-8", errors="replace")

    def read_stderr(self) -> str:
        if not self.stderr_path.is_file():
            return ""
        return self.stderr_path.read_text(encoding="utf-8", errors="replace")


# --- Windows Job Object bindings (kept strictly local to this module) ---

if os.name == "nt":
    from ctypes import wintypes

    _JobObjectBasicProcessIdList = 3
    _JobObjectExtendedLimitInformation = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _ERROR_MORE_DATA = 234

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _JOBOBJECT_BASIC_PROCESS_ID_LIST(ctypes.Structure):
        _fields_ = [
            ("NumberOfAssignedProcesses", wintypes.DWORD),
            ("NumberOfProcessIdsInList", wintypes.DWORD),
            ("ProcessIdList", ctypes.c_size_t * 256),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    _kernel32.CreateEventW.argtypes = [
        wintypes.LPVOID,
        wintypes.BOOL,
        wintypes.BOOL,
        wintypes.LPCWSTR,
    ]
    _kernel32.CreateEventW.restype = wintypes.HANDLE
    _kernel32.SetEvent.argtypes = [wintypes.HANDLE]
    _kernel32.SetEvent.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL


def _create_windows_job() -> int:
    job = _kernel32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(f"CreateJobObjectW failed (error {ctypes.get_last_error()})")
    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = _kernel32.SetInformationJobObject(
        job,
        _JobObjectExtendedLimitInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        err = ctypes.get_last_error()
        _kernel32.CloseHandle(job)
        raise OSError(f"SetInformationJobObject failed (error {err})")
    return int(job)


def _job_remaining_process_count(job: int) -> int | None:
    """Return number of processes currently in `job`, or None if query failed."""
    buf = _JOBOBJECT_BASIC_PROCESS_ID_LIST()
    ret_len = wintypes.DWORD(0)
    ok = _kernel32.QueryInformationJobObject(
        job,
        _JobObjectBasicProcessIdList,
        ctypes.byref(buf),
        ctypes.sizeof(buf),
        ctypes.byref(ret_len),
    )
    if not ok:
        err = ctypes.get_last_error()
        if err == _ERROR_MORE_DATA:
            return max(1, int(buf.NumberOfAssignedProcesses))
        return None
    return int(buf.NumberOfAssignedProcesses)


def _drain_stream(stream: object, target_path: Path, error_box: list[str]) -> None:
    try:
        with open(target_path, "wb") as out:
            while True:
                chunk = stream.read(8192)  # type: ignore[attr-defined]
                if not chunk:
                    break
                out.write(chunk)
            out.flush()
    except OSError as exc:
        error_box.append(str(exc))
    finally:
        try:
            stream.close()  # type: ignore[attr-defined]
        except OSError:
            pass


def _feed_stdin(stream: object, payload: bytes) -> None:
    try:
        stream.write(payload)  # type: ignore[attr-defined]
        stream.flush()  # type: ignore[attr-defined]
    except OSError:
        # Target exited before reading all stdin; handled via process exit status.
        pass
    finally:
        try:
            stream.close()  # type: ignore[attr-defined]
        except OSError:
            pass


def run_bounded_process(
    cmd: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    invocation_dir: Path,
    stop_flag: Path,
    stdin_text: str | None = None,
    timeout_seconds: float | None = None,
    poll_interval: float = 0.04,
    termination_wait_seconds: float = 5.0,
) -> ProcessResult:
    """Run `cmd` inside an isolated Windows Job Object with stop & timeout support."""
    if os.name != "nt":
        raise RuntimeError("Implementation coordinator currently supports Windows only.")

    invocation_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = invocation_dir / "stdout.raw"
    stderr_path = invocation_dir / "stderr.raw"
    stdout_path.write_bytes(b"")
    stderr_path.write_bytes(b"")

    return _run_windows_job_process(
        cmd,
        cwd=cwd,
        env=env,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        stop_flag=stop_flag,
        stdin_text=stdin_text,
        timeout_seconds=timeout_seconds,
        poll_interval=poll_interval,
        termination_wait_seconds=termination_wait_seconds,
    )


def _run_windows_job_process(
    cmd: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    stdout_path: Path,
    stderr_path: Path,
    stop_flag: Path,
    stdin_text: str | None,
    timeout_seconds: float | None,
    poll_interval: float,
    termination_wait_seconds: float,
) -> ProcessResult:
    try:
        job = _create_windows_job()
    except OSError as exc:
        return ProcessResult(
            started=False,
            exit_code=None,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            interrupted=False,
            timed_out=False,
            termination_confirmed=True,
            stream_complete=False,
            diagnostics=f"Could not create Windows Job Object for containment: {exc}",
        )

    event_name = f"Local\\CoordinatorGate-{os.getpid()}-{uuid.uuid4().hex}"
    gate_event = _kernel32.CreateEventW(None, True, False, event_name)
    if not gate_event:
        err = ctypes.get_last_error()
        _kernel32.CloseHandle(job)
        return ProcessResult(
            started=False,
            exit_code=None,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            interrupted=False,
            timed_out=False,
            termination_confirmed=True,
            stream_complete=False,
            diagnostics=f"CreateEventW failed for process gate (error {err})",
        )

    proc: subprocess.Popen[bytes] | None = None
    out_errors: list[str] = []
    err_errors: list[str] = []
    out_thread: threading.Thread | None = None
    err_thread: threading.Thread | None = None
    in_thread: threading.Thread | None = None

    try:
        gate_cmd = [sys.executable, str(_LAUNCH_SCRIPT), event_name, *cmd]
        proc = subprocess.Popen(
            gate_cmd,
            cwd=str(cwd),
            env=dict(env),
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

        # Assign the waiting gate launcher to the Job Object BEFORE releasing it
        # so the target CLI and every grandchild inherit job membership immediately.
        assigned = _kernel32.AssignProcessToJobObject(job, int(proc._handle))  # type: ignore[attr-defined]
        if not assigned:
            err = ctypes.get_last_error()
            proc.kill()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass
            return ProcessResult(
                started=False,
                exit_code=None,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                interrupted=False,
                timed_out=False,
                termination_confirmed=proc.poll() is not None,
                stream_complete=False,
                diagnostics=(
                    f"AssignProcessToJobObject failed (error {err}). "
                    "Refusing to launch agent outside a verified Job Object."
                ),
            )

        out_thread = threading.Thread(
            target=_drain_stream, args=(proc.stdout, stdout_path, out_errors), daemon=True
        )
        err_thread = threading.Thread(
            target=_drain_stream, args=(proc.stderr, stderr_path, err_errors), daemon=True
        )
        out_thread.start()
        err_thread.start()

        if stdin_text is not None and proc.stdin is not None:
            in_thread = threading.Thread(
                target=_feed_stdin, args=(proc.stdin, stdin_text.encode("utf-8")), daemon=True
            )
            in_thread.start()

        # Release the gate so `_launch.py` spawns the real command inside the Job.
        if not _kernel32.SetEvent(gate_event):
            err = ctypes.get_last_error()
            _kernel32.TerminateJobObject(job, INTERRUPTED_EXIT_CODE)
            return ProcessResult(
                started=False,
                exit_code=None,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                interrupted=False,
                timed_out=False,
                termination_confirmed=_confirm_windows_job_empty(job, proc, termination_wait_seconds),
                stream_complete=False,
                diagnostics=f"SetEvent failed while releasing process gate (error {err})",
            )

        start_mono = time.monotonic()
        interrupted = False
        timed_out = False

        while True:
            rc = proc.poll()
            if rc is not None:
                break
            if stop_flag.exists():
                # Re-check poll right before terminating so an already-finished
                # process is distinguished from an interrupted one.
                if proc.poll() is not None:
                    break
                interrupted = True
                break
            if timeout_seconds is not None and (time.monotonic() - start_mono) >= timeout_seconds:
                if proc.poll() is not None:
                    break
                timed_out = True
                break
            time.sleep(poll_interval)

        diag_parts: list[str] = []
        termination_confirmed = True

        if interrupted or timed_out:
            ok = _kernel32.TerminateJobObject(job, INTERRUPTED_EXIT_CODE)
            if not ok:
                err = ctypes.get_last_error()
                diag_parts.append(f"TerminateJobObject failed (error {err})")
            termination_confirmed = _confirm_windows_job_empty(
                job, proc, termination_wait_seconds
            )
            if not termination_confirmed:
                diag_parts.append("Job Object was not confirmed empty after termination request.")
        else:
            # Even after the root process exits normally, check that no detached
            # job member is still running inside the job (e.g. lingering test child).
            remaining = _job_remaining_process_count(job)
            if remaining is None:
                termination_confirmed = False
                diag_parts.append("Could not query Job Object after root exit.")
            elif remaining > 0:
                _kernel32.TerminateJobObject(job, INTERRUPTED_EXIT_CODE)
                termination_confirmed = _confirm_windows_job_empty(
                    job, proc, termination_wait_seconds
                )
                if not termination_confirmed:
                    diag_parts.append(
                        f"Lingering child processes remained in Job Object after exit ({remaining})."
                    )

        out_thread.join(timeout=termination_wait_seconds)
        err_thread.join(timeout=termination_wait_seconds)
        if in_thread is not None:
            in_thread.join(timeout=1.0)

        pipes_closed = (not out_thread.is_alive()) and (not err_thread.is_alive())
        if not pipes_closed:
            termination_confirmed = False
            diag_parts.append("Output pipes did not reach EOF; a child process may still be alive.")

        stream_complete = pipes_closed and not out_errors and not err_errors
        if out_errors:
            diag_parts.append(f"stdout capture error: {'; '.join(out_errors)}")
        if err_errors:
            diag_parts.append(f"stderr capture error: {'; '.join(err_errors)}")

        return ProcessResult(
            started=True,
            exit_code=proc.poll(),
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            interrupted=interrupted,
            timed_out=timed_out,
            termination_confirmed=termination_confirmed,
            stream_complete=stream_complete,
            diagnostics=" ".join(diag_parts),
        )
    except OSError as exc:
        return ProcessResult(
            started=proc is not None,
            exit_code=None,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            interrupted=False,
            timed_out=False,
            termination_confirmed=proc is None,
            stream_complete=False,
            diagnostics=f"Process launch or monitoring failed: {exc}",
        )
    finally:
        _kernel32.CloseHandle(gate_event)
        _kernel32.CloseHandle(job)


def _confirm_windows_job_empty(
    job: int, proc: subprocess.Popen[bytes], wait_seconds: float
) -> bool:
    deadline = time.monotonic() + max(0.2, wait_seconds)
    while time.monotonic() <= deadline:
        rc = proc.poll()
        remaining = _job_remaining_process_count(job)
        if rc is not None and remaining == 0:
            return True
        time.sleep(0.03)
    return proc.poll() is not None and _job_remaining_process_count(job) == 0
