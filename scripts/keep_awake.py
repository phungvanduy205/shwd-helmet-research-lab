"""Keep Windows awake only while this project's workflow holds its process lock."""
import ctypes
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    if os.name != "nt":
        return
    import msvcrt
    lease = ROOT / "runs/workflow.lock"
    if not lease.exists():
        return
    kernel = ctypes.windll.kernel32
    if not kernel.SetThreadExecutionState(0x80000001):
        raise OSError("Cannot request temporary training wake state")
    try:
        while True:
            with lease.open("r+b") as handle:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    pass
                else:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    break
            state = json.loads((ROOT / "runs/workflow.json").read_text(encoding="utf-8"))
            if state.get("state") in ("completed", "failed"):
                break
            time.sleep(30)
    finally:
        kernel.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
