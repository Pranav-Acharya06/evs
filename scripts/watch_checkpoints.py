"""Mirror checkpoints for an already-running Windows training process."""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from checkpoint_sync import CheckpointMirror


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel.WaitForSingleObject.restype = ctypes.c_uint32
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x00100000, False, args.pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    mirror = CheckpointMirror([ROOT, ROOT / "weights"])
    try:
        while True:
            active = kernel.WaitForSingleObject(handle, 0) == 0x00000102
            try:
                mirror.sync(args.source)
            except Exception as exc:
                print(f"Checkpoint not ready; keeping previous copies: {exc}", flush=True)
                if not active:
                    raise
            if not active:
                break
            time.sleep(2)
    finally:
        kernel.CloseHandle(handle)


if __name__ == "__main__":
    main()
