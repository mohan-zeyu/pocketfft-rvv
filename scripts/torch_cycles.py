#!/usr/bin/env python3
"""Estimated cycles of whole calls in the distribution's PyTorch, with its own FFT and with the engine; run by scripts/torch_distro.sh cycles.

    torch_cycles.py <fft_plugin.so> <output.csv> <core> ...

One run for each core and each set of kernels makes all the calls, see scripts/torch_calls.py.  Q_RV is a script that starts QEMU with the
paths of the distribution, PYTHON_RV its Python.  JOBS: processes at a time.
"""

import concurrent.futures
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "plugins"))
import rvvcost  # noqa: E402

#        name in the table                                             repetitions
CALLS = [
    ("`torch.fft.fft(x)`, 1,024 points, `complex64`", 500),
    ("`torch.fft.rfft(x)`, 128 x 400, `float32`", 20),
    ("`torch.stft(x, 400, 160)`, 80,000 samples", 5),
    ("`torch.fft.fft2(x)`, 256 x 256, `complex64`", 8),
    ("`torch.fft.rfft2(x, dim=(1, 2))`, 4 x 14 x 14 x 384", 8),
    ("`torch.fft.irfft2(x)`, 4 x 32 x 64 x 64", 4),
]


def main():
    library, output, cores = sys.argv[1], sys.argv[2], sys.argv[3:]
    script = os.path.join(ROOT, "scripts", "torch_calls.py")
    jobs = [(core, kernels) for core in cores for kernels in ("distro", "engine")]

    def run(job):
        core, kernels = job
        r = rvvcost.run(
            core,
            [
                os.environ["PYTHON_RV"],
                script,
                "-" if kernels == "distro" else library,
                *[n for _, n in CALLS],
            ],
            marks=1,
        )
        if len(r["marks"]) != 2 * len(CALLS):
            raise RuntimeError(f"{job}: {len(r['marks'])} marks, {r['output']}")
        print(core, kernels, "done", flush=True)
        return r["marks"]

    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("JOBS", os.cpu_count()))) as pool:
        got = dict(zip(jobs, pool.map(run, jobs)))
    with open(output, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["call", "kernels", "core", "cycles", "instructions", "dram_bytes"])
        for i, (name, n) in enumerate(CALLS):
            for core in cores:
                for kernels in ("distro", "engine"):
                    a, b = got[core, kernels][2 * i : 2 * i + 2]
                    w.writerow(
                        [name, kernels, core]
                        + [
                            round((b[k] - a[k]) / n)
                            for k in ("cycles.serial", "insns.total", "mem.dram")
                        ]
                    )
    print("wrote", output)


if __name__ == "__main__":
    main()
