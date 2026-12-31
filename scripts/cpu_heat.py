"""Load the CPU to raise its temperature (e.g. so CPU-temp-controlled case fans spin up during GPU training).

Each worker sets itself to IDLE priority, so it only uses CPU time nothing else wants: training and
its data loading run at normal priority and pre-empt these workers.
Usage: python scripts/cpu_heat.py [--workers 22] [--minutes 90]
"""
import argparse
import os
import sys
import time
from multiprocessing import Process

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


def set_idle_priority():
    if sys.platform == "win32":
        import ctypes
        IDLE_PRIORITY_CLASS = 0x40
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), IDLE_PRIORITY_CLASS)
    else:
        os.nice(19)


def burn(deadline: float):
    set_idle_priority()
    import numpy as np  # matmuls use the wide vector units, which heats the cores more than a plain loop

    a = np.random.rand(256, 256)
    while time.time() < deadline:
        for _ in range(50):
            a = a @ a
            a /= np.abs(a).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--minutes", type=float, default=90)
    args = ap.parse_args()
    set_idle_priority()
    deadline = time.time() + args.minutes * 60
    procs = [Process(target=burn, args=(deadline,), daemon=True) for _ in range(args.workers)]
    for p in procs:
        p.start()
    print(f"{args.workers} idle-priority workers running for {args.minutes} min", flush=True)
    try:
        for p in procs:
            p.join()
    except KeyboardInterrupt:
        pass
    print("done", flush=True)


if __name__ == "__main__":
    main()
