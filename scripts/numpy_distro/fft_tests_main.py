#!/usr/bin/env python3
"""Run NumPy's own FFT test-suite (numpy/fft/tests) in this interpreter and state exactly which
extension module was under test.

Executed by run_tests.sh with the riscv64 CPython of the distribution sysroot under qemu-user.
Lines starting with "ND_" are parsed by run_tests.sh; everything else is ordinary pytest output.
"""

import hashlib
import os
import sys


def say(*a):
    print(*a, flush=True)


def main(argv):
    import numpy

    say("ND_PYTHON", sys.version.replace("\n", " "))
    say("ND_NUMPY", numpy.__version__, numpy.__file__)
    try:
        with open("/proc/cpuinfo") as f:
            isa = [l.split(":", 1)[1].strip() for l in f if l.startswith("isa")]
        say("ND_CPU_ISA", isa[0] if isa else "unknown")
    except OSError:
        say("ND_CPU_ISA", "unavailable")

    import numpy.fft._pocketfft_umath as ext

    with open(ext.__file__, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    say("ND_MODULE_FILE", ext.__file__)
    say("ND_MODULE_SHA256", digest)
    # the dynamic loader's view: which file is mapped for the extension in this very process
    try:
        with open("/proc/self/maps") as f:
            mapped = sorted({l.split()[-1] for l in f if "_pocketfft_umath" in l})
        say("ND_MODULE_MAPPED", " ".join(mapped) if mapped else "none")
    except OSError:
        say("ND_MODULE_MAPPED", "unavailable")

    import numpy.fft.tests as tests

    say("ND_TESTS_DIR", os.path.dirname(tests.__file__))

    import pytest

    class Tally:
        def __init__(self):
            self.n = {
                "passed": 0,
                "failed": 0,
                "skipped": 0,
                "error": 0,
                "xfailed": 0,
                "xpassed": 0,
            }

        def pytest_runtest_logreport(self, report):
            xf = hasattr(report, "wasxfail")
            if report.when == "call":
                if report.passed:
                    self.n["xpassed" if xf else "passed"] += 1
                elif report.failed:
                    self.n["failed"] += 1
                elif report.skipped:
                    self.n["xfailed" if xf else "skipped"] += 1
            elif report.failed:  # setup / teardown error
                self.n["error"] += 1
            elif report.when == "setup" and report.skipped:
                self.n["xfailed" if xf else "skipped"] += 1

    tally = Tally()
    args = ["-p", "no:cacheprovider", "-v", "-rA", "--pyargs"] + (argv or ["numpy.fft.tests"])
    say("ND_PYTEST_ARGS", " ".join(args))
    rc = int(pytest.main(args, plugins=[tally]))
    say("ND_RESULT", " ".join("%s=%d" % kv for kv in tally.n.items()), "pytest_exit=%d" % rc)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
