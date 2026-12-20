"""Tiny gated child launcher used by `proc.py` on Windows.

Runs as a standalone script (no package imports required, so `PYTHONPATH` never
needs to leak into agent environments). It waits on a named Windows manual-reset
event until the parent has assigned this process to a private Job Object, then
spawns the target CLI directly so every descendant inherits Job membership from
instruction zero.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from ctypes import wintypes

SYNCHRONIZE = 0x00100000
WAIT_OBJECT_0 = 0x00000000
GATE_TIMEOUT_MS = 15_000


def _wait_for_gate(event_name: str) -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.OpenEventW.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenEventW(SYNCHRONIZE, False, event_name)
    if not handle:
        err = ctypes.get_last_error()
        sys.stderr.write(f"[coordinator._launch] OpenEventW failed (error {err})\n")
        sys.exit(97)
    try:
        res = kernel32.WaitForSingleObject(handle, GATE_TIMEOUT_MS)
        if res != WAIT_OBJECT_0:
            sys.stderr.write(f"[coordinator._launch] Gate wait failed (result {res})\n")
            sys.exit(98)
    finally:
        kernel32.CloseHandle(handle)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        sys.stderr.write("[coordinator._launch] Missing event name or command\n")
        return 96
    event_name = argv[0]
    cmd = argv[1:]
    _wait_for_gate(event_name)
    try:
        proc = subprocess.Popen(cmd)
        return proc.wait()
    except OSError as exc:
        sys.stderr.write(f"[coordinator._launch] Failed to spawn {cmd[0]!r}: {exc}\n")
        return 127


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
