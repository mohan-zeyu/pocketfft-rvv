#!/usr/bin/env python3
"""np_fft_count.py - workload for counting the instructions of real numpy.fft calls, and for comparing
the outputs of two builds of NumPy's FFT extension module.

  np_fft_count.py run CASE N REPS      call the transform REPS times (the process is run under QEMU with the
                                       libinsn plugin by run_counts.sh; the per-call cost is obtained as
                                       (insns(REPS=N) - insns(REPS=1)) / (N - 1), which cancels interpreter
                                       start-up, imports and input generation)
  np_fft_count.py dump OUT.npz         outputs of every case and length, for the comparison below
  np_fft_count.py compare REF.npz NEW.npz LABEL [CSV]
                                       max |new - ref| / max |ref| per case; exit status 1 if a double-precision
                                       case exceeds 1e-12 or a single-precision case exceeds 1e-5

Cases (n = transform length):
  fft     np.fft.fft(x)            x complex128, shape (n,)
  rfft    np.fft.rfft(x)           x float64,    shape (n,)
  irfft   np.fft.irfft(X, n)       X complex128, shape (n//2+1,)
  fft2d   np.fft.fft(x, axis=-1)   x complex128, shape (64, n)      (run_counts.sh uses n = 1024)
  single-precision cases, used by dump/compare only.  The norm matters: without one, NumPy hands the factor 1 to its forward
  transforms as a Python integer, which selects the loop for double precision, and only the result is single precision.
  fft_c64  np.fft.fft(x, norm="ortho")    x complex64 (from float32 parts), shape (n,)
  rfft_f32 np.fft.rfft(x, norm="ortho")   x float32
  irfft_c64 np.fft.irfft(X, n)            X complex64
"""

import sys

import numpy as np

LENGTHS = (1024, 4096, 65536, 1000, 44100, 4099)
BATCH_ROWS = 64
BATCH_LEN = 1024
DOUBLE_CASES = ("fft", "rfft", "irfft")
SINGLE_CASES = ("fft_c64", "rfft_f32", "irfft_c64")
TOL_DOUBLE = 1e-12
TOL_SINGLE = 1e-5


def make_case(case, n):
    """Return (callable, input). Inputs depend only on (case, n)."""
    rng = np.random.default_rng(12345 + n)
    if case == "fft":
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        return np.fft.fft, (x,)
    if case == "rfft":
        return np.fft.rfft, (rng.standard_normal(n),)
    if case == "irfft":
        m = n // 2 + 1
        x = rng.standard_normal(m) + 1j * rng.standard_normal(m)
        return np.fft.irfft, (x, n)
    if case == "fft2d":
        x = rng.standard_normal((BATCH_ROWS, n)) + 1j * rng.standard_normal((BATCH_ROWS, n))
        return (lambda a: np.fft.fft(a, axis=-1)), (x,)
    if case == "fft_c64":
        x = rng.standard_normal(n).astype(np.float32) + 1j * rng.standard_normal(n).astype(
            np.float32
        )
        return (lambda a: np.fft.fft(a, norm="ortho")), (x.astype(np.complex64),)
    if case == "rfft_f32":
        return (lambda a: np.fft.rfft(a, norm="ortho")), (
            rng.standard_normal(n).astype(np.float32),
        )
    if case == "irfft_c64":
        m = n // 2 + 1
        x = rng.standard_normal(m).astype(np.float32) + 1j * rng.standard_normal(m).astype(
            np.float32
        )
        return np.fft.irfft, (x.astype(np.complex64), n)
    raise SystemExit("unknown case %r" % case)


def cmd_run(case, n, reps):
    import numpy.fft._pocketfft_umath as ext

    f, args = make_case(case, n)
    out = None
    for _ in range(reps):
        out = f(*args)
    # a checksum keeps the work observable; the module path documents what was measured
    print(
        "module=%s case=%s n=%d reps=%d dtype=%s shape=%s checksum=%.17g"
        % (
            ext.__file__,
            case,
            n,
            reps,
            out.dtype,
            "x".join(map(str, out.shape)),
            float(np.abs(out).sum()),
        ),
        flush=True,
    )


def cmd_dump(path):
    import numpy.fft._pocketfft_umath as ext

    res = {}
    for n in LENGTHS:
        for case in DOUBLE_CASES + SINGLE_CASES:
            f, args = make_case(case, n)
            res["%s:%d" % (case, n)] = f(*args)
    f, args = make_case("fft2d", BATCH_LEN)
    res["fft2d:%d" % BATCH_LEN] = f(*args)
    np.savez(path, **res)
    print("module=%s dumped %d arrays to %s" % (ext.__file__, len(res), path), flush=True)


def cmd_compare(ref_path, new_path, label, csv_path=None):
    ref, new = np.load(ref_path), np.load(new_path)
    rows, bad = [], 0
    for key in ref.files:
        a, b = ref[key], new[key]
        case, n = key.split(":")
        single = a.dtype in (np.complex64, np.float32)
        tol = TOL_SINGLE if single else TOL_DOUBLE
        if a.shape != b.shape or a.dtype != b.dtype:
            err, ok = float("nan"), False
        else:
            err = float(
                np.max(np.abs(b.astype(np.complex128) - a.astype(np.complex128)))
                / np.max(np.abs(a))
            )
            ok = err <= tol
        bad += not ok
        rows.append((label, case, int(n), str(a.dtype), err, tol, "ok" if ok else "FAIL"))
    worst_d = max((r[4] for r in rows if r[5] == TOL_DOUBLE), default=0.0)
    worst_s = max((r[4] for r in rows if r[5] == TOL_SINGLE), default=0.0)
    for r in rows:
        print("%s %-9s n=%-6d %-10s max_rel_err=%.3e tol=%g %s" % r)
    print(
        "%s: %d arrays, max relative error double %.3e (limit %g), single %.3e (limit %g), failures %d"
        % (label, len(rows), worst_d, TOL_DOUBLE, worst_s, TOL_SINGLE, bad),
        flush=True,
    )
    if csv_path:
        with open(csv_path, "w") as f:
            f.write("comparison,case,n,dtype,max_rel_err,tolerance,status\n")
            for r in rows:
                f.write("%s,%s,%d,%s,%.3e,%g,%s\n" % r)
    return 1 if bad else 0


def main(argv):
    if len(argv) >= 4 and argv[0] == "run":
        cmd_run(argv[1], int(argv[2]), int(argv[3]))
        return 0
    if len(argv) == 2 and argv[0] == "dump":
        cmd_dump(argv[1])
        return 0
    if len(argv) in (4, 5) and argv[0] == "compare":
        return cmd_compare(*argv[1:])
    sys.stderr.write(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
