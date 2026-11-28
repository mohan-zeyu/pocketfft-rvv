# Technical report (LaTeX)

`main.pdf` is the consolidated technical report of pocketfft-RVV, the RISC-V Vector backend of the pocketfft FFT
used by NumPy, PyTorch and ITK. It covers both rounds of the work: the first round (2026-11-08; complex radix
2/3/4/5/8 and real radix 2/3/4/5 passes, twiddles, copies, repacking; numbers measured with clang 23.1.6 and GCC 15.3)
and the second round (2026-11-28; function-level dispatch build mode, radix 7/11/generic, real generic, Bluestein
multiplications, batches through the kernels, NumPy-oracle matrix with guard pages, the distribution-NumPy test, CI;
numbers measured with clang 19.1.1 and GCC 14.2.0). It draws on every document in `docs/` and on the result files in
`results/` and `docs/data/`, and replaces the first-round report of 2026-11-08 (which was written in a different
style; its text, structure, diagrams and data preparation were reused and updated here).

It is styled as a sibling of the gf-complete RVV technical report (same fonts, palette, title page, headers, boxes,
captions and table style; `style.tex` and `tools/style.py` were adapted from that report, not shared with it).

Build from this directory:

```bash
python3 tools/make_figures.py      # results/*, docs/data/* -> figures/*.pdf (matplotlib; PREVIEW=<dir> also writes PNGs)
python3 tools/make_tables.py       # results/*, docs/data/* -> tables/*.tex (incl. tables/numbers.tex, macros used in the text)
latexmk -xelatex main.tex          # needs TeX Live with XeLaTeX, siunitx, tcolorbox, forest; fonts TeX Gyre Pagella (+Math), Inter, Inconsolata
```

Layout: `main.tex` + `style.tex`; `sections/` (text, one file per chapter); `diagrams/` (TikZ; most ported from the
first-round report, the second-round ones new: `buildmodes`, `bf7`, `generic`, `bluestein`, `batched`, `guardpages`,
`verification2`, `numpydistro`, `hw_ab`); `figures/` (generated plots); `tables/` (generated tables); `tools/`
(generators; `data.py` is the access layer to the raw files and mirrors pocketfft's factorisation and the loop-shape
rules of the RVV headers for the pass maps).

Every number in a plot or generated table is read from a file under `../../results/` or `../../docs/data/`. Numbers
that exist only in a repository document (for example the instruction-class histogram of performance-report.md
section 4, or the X60 cycle counts quoted from related-work.md) are typeset as hand-written tables that cite the
document. Requires Python 3 with matplotlib, numpy and fontTools (Inter is converted once to TrueType outlines in
`tools/.fontcache/`, as in the gf-complete report).
