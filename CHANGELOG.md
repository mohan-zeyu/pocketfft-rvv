# Changelog

This is what programs with a copy of pocketfft notice. The interface of upstream is the same in all
versions.

## 2.0 (not released yet)

A new engine. The interface of pocketfft stays as it is.

* **Speed.** The table has the estimated cycles of version 1.1 divided by those of version 2.0, as
  the geometric mean over the calls in [bench/calls.cpp](bench/calls.cpp):

<!-- gen:releases -->
| calls | X60 | C920v2 | X100 | P870 |
| :--- | ---: | ---: | ---: | ---: |
| `numpy.fft`, one line | 2.3 | 1.7 | 2.3 | 1.8 |
| `numpy.fft`, arrays | 2.7 | 1.8 | 2.7 | 2.0 |
| `torch.fft` | 4.2 | 2.6 | 3.9 | 3.4 |
| `scipy.fft`, `scipy.fftpack` | 3.1 | 2.1 | 3.1 | 2.2 |
<!-- /gen -->

* **Vectors for more transforms:** several lines at once, columns and images, cosine, sine and
  Hartley transforms, and short prime lengths.
* **NumPy** hands over 8 or more lines in one call.
* **Results** differ from those of version 1.1 in the last bits.
* **Threads and plans of the program:** the macros `POCKETFFT_THREAD_MAP` and `POCKETFFT_GET_PLAN`
  ([docs/integration.md](docs/integration.md), section 7).
* **An installed PyTorch** can use the engine through an extension ([pytorch/](pytorch/README.md)).
* **Files.** The engine is `pocketfft_rvv.h` and the directory `pocketfft_rvv/`.
  `pocketfft_rvv_real.h` is gone. The form in one file, `dist/pocketfft_hdronly_rvv.h`, keeps its
  name.
* **Size.** The machine code is larger ([docs/performance-report.md](docs/performance-report.md),
  section 4).
* **Version.** The header defines `POCKETFFT_RVV_VERSION_MAJOR`, `_MINOR` and `_PATCH`.

Fixed:

* `r2c` and `c2r` of `long double` returned wrong numbers.
* A processor with the draft V 0.7.1 whose kernel reports V got code for V 1.0. It gets scalar code.
* X[0] of a length with a large prime factor collected rounding errors, as it does in upstream's
  code ([docs/correctness-report.md](docs/correctness-report.md), section 4).
* Vector loads and stores at addresses that are no multiple of the element's size. Arrays inside of
  packed records can have such addresses, and some processors stop there.

## 1.1 (2026-11-28)

* Programs that are compiled without V get the engine, too. They choose at run time.
* Vector code for every factor of a length, and for Bluestein's algorithm.
* Several lines are transformed one by one with vector code.
* The environment variable `POCKETFFT_DISABLE_RVV` switches to scalar code.

## 1.0 (2026-11-08)

* Vector code for one line whose length has the factors 2, 3, 4, 5 and 8, for complex and real
  numbers, in programs that are compiled with V.
