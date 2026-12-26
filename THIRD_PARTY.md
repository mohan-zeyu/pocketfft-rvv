# Work of others

[LICENSE.md](LICENSE.md) holds for the files of this project. This page lists the rest.

## In this repository

| Where | What | From | Licence |
|:---|:---|:---|:---|
| `pocketfft_hdronly.h` | pocketfft, changed by this project | <https://github.com/mreineck/pocketfft>, branch `cpp`, `4d865cb` | BSD-3-Clause: head of the file |
| `upstream/pocketfft_hdronly.upstream.h` | the same, unchanged | the same | the same |
| `dist/` | the header with the engine in one file, and the changes as a patch | made from the above | the same |
| `pocketfft_rvv/roots.h`, `kernel_sin` and `kernel_cos` | the polynomials for sine and cosine | `__kernel_sin` and `__kernel_cos` of [fdlibm](https://www.netlib.org/fdlibm/) | its notice, in the file: free to use, copy, change and distribute if the notice stays |
| `bench/calls.cpp`, section "NumPy" | the loops that call pocketfft, without the interface of a ufunc | `numpy/fft/_pocketfft_umath.cpp` of [NumPy](https://github.com/numpy/numpy) 2.5 | BSD-3-Clause, see below |
| `plugins/costs/` | cycles of each vector instruction on four cores, taken from tables of measurements | <https://camel-cdr.github.io/rvv-bench-results/> | the site names none; the measured numbers are quoted with their source |
| `docs/technical-report/main.pdf` | embedded fonts: Inter, Inconsolata, TeX Gyre Pagella | Ubuntu's packages `fonts-inter`, `fonts-inconsolata`, `fonts-texgyre` | SIL Open Font License 1.1; SIL Open Font License 1.0; GUST Font License |

The loops of NumPy are under the terms of [LICENSE.md](LICENSE.md) as well, with these notices:

```text
This file is part of pocketfft.
Copyright (C) 2004-2018 Max-Planck-Society
Author: Martin Reinecke

Copyright (c) 2005-2025, NumPy Developers.
All rights reserved.
```

and with this wording of the third condition:

```text
Neither the name of the NumPy Developers nor the names of any contributors may be used to endorse or
promote products derived from this software without specific prior written permission.
```

## Used by checks and measurements, not in this repository

`scripts/ubuntu_ports.py` downloads packages of Ubuntu for riscv64. The lists with their SHA256 are
in `scripts/fetch_fftw.py` and `scripts/distro/`.

| What | From | Licence |
|:---|:---|:---|
| FFTW 3.3.10, to compare results | Ubuntu 24.04 | GPL 2 or later |
| Python, NumPy, SciPy, PyTorch and what they need | Ubuntu 25.04 | in each package: `usr/share/doc/<package>/copyright` |
| QEMU's header for plugins, included by `plugins/*.c` | the installed QEMU 11.1.3 | GPL 2 or later: head of `qemu-plugin.h` |
| gem5 26.0, for the timing simulation | <https://www.gem5.org> | BSD-3-Clause: `LICENSE` in its source |

Programs that are linked with FFTW are made for the tests only and are not distributed.
