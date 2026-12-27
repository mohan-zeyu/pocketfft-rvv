# Related work

Other projects have FFTs for RISC-V vectors, too. This document says which ones and how this engine
differs from them. It is a survey of November 2026; later changes are not in it.

| project | state | what has vector code | vector length |
|:---|:---|:---|:---|
| pocketfft, [upstream](https://github.com/mreineck/pocketfft/pull/31) | merged in May 2026 | several lines at once, through the compiler's vector types; one line is scalar | the types have 256 bits |
| [PFFFT](https://github.com/marton78/pffft/pull/110) | merged in October 2026 | one line | four numbers in every vector |
| FFTW, [first](https://github.com/FFTW/fftw3/pull/279), [second](https://github.com/FFTW/fftw3/pull/377) and [third](https://github.com/FFTW/fftw3/pull/408) proposal | not merged; Linux distributions ship scalar code | FFTW's generated kernels | kernels for several fixed lengths |
| [juFFTe](https://github.com/FZJ-JSC/juFFTe) | published in August 2026 | generated kernels, called from Fortran or through a layer like FFTW's | any |
| [NMSIS-DSP](https://github.com/Nuclei-Software/NMSIS) | a library for embedded processors | complex lines of `float` | not checked |

KissFFT has no vector code for RISC-V, and neither has ducc0, the library in SciPy from version 1.18
on.

## How this engine differs

* **It reaches the programs that people use.** On RISC-V, NumPy and PyTorch call pocketfft and none
  of the others, and ITK has filters that call it. The interface stays, so they gain without a
  change of their code.
* **One line and several lines.** Upstream's vector types need several lines side by side. A call of
  `numpy.fft` with one line gets nothing from them.
* **One program for all vector lengths.** With types of a fixed size, the compiler decides how many
  bits of a register it uses. Longer registers then stay partly empty, or the program runs at one
  length only.
* **Choice at run time.** Upstream's vector code and PFFFT's need a program that is compiled with V,
  and such a program stops on a processor without vectors. Debian and Fedora, for example, compile
  without V.

## What others have measured

* The author of upstream's vector code measured two-dimensional transforms on a SpacemiT X100: 1.42
  to 1.93 times as fast as scalar code for `float`, 1.06 to 1.29 times for `double`. One long line
  was 1.11 times as fast.
* The author of PFFFT's code measured 2.0 to 3.0 times for real lines on the same core, and 1.3 to
  1.4 times for complex ones.
* [Seibel et al.](https://arxiv.org/abs/2612.15532) compare three ways to store complex numbers
  between the passes, on five processors. No single one is best everywhere. Separate arrays, as in
  this engine, were 0.92 to 1.6 times as fast as segment loads and stores on four of them. On the
  fifth, a SiFive X280 with registers of 512 bits, they were slower (0.77 to 0.97).
* The authors of juFFTe find that memory limits the speed of long lines on every processor ([arXiv
  2608.28076](https://arxiv.org/abs/2608.28076)). The matrix algorithm of this engine is meant for
  such lines ([design.md](design.md), section 5).
