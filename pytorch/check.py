#!/usr/bin/env python3
"""Does the extension give the results of PyTorch's own kernels, and does it get along with several threads and with fork()?

    python3 pytorch/check.py ./fft_plugin.so            one line per check; exit status 1 if one fails

The results to compare with are calculated before the extension is loaded. A few seconds, under an emulator some minutes.
"""
import ctypes
import gc
import os
import signal
import sys
import threading
import time
import warnings

import torch

warnings.simplefilter("ignore")
failed = 0


def report(what, ok, more=""):
    global failed
    failed += not ok
    print(f"{'ok    ' if ok else 'FAILED'} {what}{': ' + str(more) if more != '' else ''}", flush=True)


def calls(x):
    """transforms of every kind: complex and real, there and back, one axis and two, the last axis and the first"""
    r, f, n = x.real, torch.fft, 2*x.shape[1]-2 or 1
    return [f.fft(x), f.ifft(x, dim=0, norm="ortho"), f.fft2(x), f.fft(x, dim=0, norm="forward"), f.rfft(r), f.rfft2(r, norm="ortho"), f.rfft(r, dim=0),
            f.irfft(x, n=n), f.irfft(x, n=n+1, norm="forward"), f.irfft2(x, s=(len(x), n)), torch._fft_r2c(r, [0, 1], 0, False)]


def same(a, b):
    return all(torch.equal(p, q) for p, q in zip(a, b))


def contents(t):
    return bytes(memoryview(torch.view_as_real(t).numpy()).cast("B"))


def allocated():
    """bytes in use by this process, or None if this C library does not say"""
    class numbers(ctypes.Structure):
        _fields_ = [(n, ctypes.c_size_t) for n in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()]
    try:
        f = ctypes.CDLL(None).mallinfo2
    except AttributeError:
        return None
    f.restype = numbers
    gc.collect()
    m = f()
    return m.uordblks+m.hblkhd


def children(what, x, number, busy):
    """processes made by fork(), while another thread transforms if busy; each transforms once"""
    want, stop, bad = contents(torch.fft.fft(x)), False, 0

    def work():
        while not stop:
            torch.fft.fft(x)
    t = threading.Thread(target=work, daemon=True)
    if busy:
        t.start()
    for _ in range(number):
        p = os.fork()
        if p == 0:
            code = 1
            try:
                code = int(contents(torch.fft.fft(x)) != want)
            finally:
                os._exit(code)
        end = time.time()+60
        while True:
            q, status = os.waitpid(p, os.WNOHANG)
            if q or time.time() > end:
                break
            time.sleep(0.002)
        if not q:
            os.kill(p, signal.SIGKILL)
            os.waitpid(p, 0)
        bad += not q or status != 0
    stop = True
    if busy:
        t.join()
    report(what, bad == 0 and contents(torch.fft.fft(x)) == want, f"{number} children, {bad} stood still or gave something else")


def main():
    torch.manual_seed(1)
    torch.set_num_threads(4)
    shapes = [(1, 1), (3, 5), (16, 64), (100, 127), (256, 100), (64, 1024)]
    inputs = [torch.randn(s, dtype=t) for s in shapes for t in (torch.complex64, torch.complex128)]
    own = [calls(x) for x in inputs]
    torch.ops.load_library(os.path.abspath(sys.argv[1]))

    worst = {torch.float32: 0., torch.float64: 0.}
    for x, before in zip(inputs, own):
        for a, b in zip(calls(x), before):
            e = float((a-b).abs().max()/b.abs().max()) if a.shape == b.shape and a.dtype == b.dtype else 1.
            worst[x.real.dtype] = max(worst[x.real.dtype], e)
    e = [worst[t]/torch.finfo(t).eps for t in worst]
    report("results of PyTorch's own kernels", max(e) < 20, "largest difference %.1f (float) and %.1f epsilon (double) of the largest number" % tuple(e))

    big = torch.randn(256, 1024, dtype=torch.complex64)
    torch.set_num_threads(1)
    one = calls(big)
    ok = []
    for n in (2, 3, 4, 7):
        torch.set_num_threads(n)
        ok.append(same(calls(big), one))
    report("the same bits with 1, 2, 3, 4 and 7 threads", all(ok))

    # several threads of the program, with more lengths than plans are kept
    lengths = [64, 100, 127, 128, 135, 200, 243, 256, 257, 300, 343, 400, 441, 512, 600, 625, 700, 729, 800, 1000, 1024, 1155]
    xs = [torch.randn(20000//n+1, n, dtype=torch.complex64) for n in lengths]
    torch.set_num_threads(1)
    want = [calls(x) for x in xs]
    torch.set_num_threads(4)
    wrong = []

    def work(k):
        for i in range(len(xs)):
            j = (i*(2*k+3)+k) % len(xs)
            if not same(calls(xs[j]), want[j]):
                wrong.append(lengths[j])
    threads = [threading.Thread(target=work, args=(k,)) for k in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    report("five threads of the program at once", not wrong, wrong or "")

    r = torch.randn(1 << 20)
    r+r                                         # now PyTorch has started its threads
    children("fork()", big, 5, False)
    children("fork() while another thread transforms short lines", torch.randn(1, 64, dtype=torch.complex64), 100, True)
    children("fork() while another thread transforms many lines", big, 20, True)

    before = allocated()
    if before is not None:
        for k in range(20):
            torch.fft.rfft(torch.ones(100003+1009*k))
        more = (allocated()-before)/1e6
        report("memory after 20 long lines of different lengths", more < 5, f"{more:.1f} MB")

    for what, f in (("no axis", lambda: torch._fft_r2c(big.real, [], 0, False)), ("an unknown normalization", lambda: torch._fft_c2c(big, [1], 7, True)),
                    ("an axis that is not there", lambda: torch.fft.fft(big, dim=2))):
        try:
            f()
            report("error for "+what, False, "none")
        except (RuntimeError, IndexError) as e:
            report("error for "+what, True, str(e).split("\n")[0][:80])
    print(f"{failed} failed")
    sys.stdout.flush()
    os._exit(failed != 0)


if __name__ == "__main__":
    main()
