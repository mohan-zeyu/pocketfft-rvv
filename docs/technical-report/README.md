# Technical report (LaTeX)

`main.pdf` is the technical report of pocketfft-RVV, the RISC-V Vector backend of the pocketfft FFT used by NumPy,
PyTorch and ITK: problem, design, verification, performance (QEMU instruction counts), integration (including
Ubuntu's NumPy rebuilt on the header), hardware protocol, limitations and the development steps. 30 pages,
34 figures (13 matplotlib plots, 21 TikZ diagrams), 8 tables. It draws on the documents in `docs/` and on the result
files in `results/`.

It is styled as a sibling of the gf-complete RVV technical report (same fonts, palette, title page, headers, boxes,
captions and table style; `style.tex` and `tools/style.py` were adapted from that report, not shared with it).

Build from this directory:

```bash
python3 tools/make_figures.py      # results/* -> figures/*.pdf (matplotlib; PREVIEW=<dir> also writes PNGs)
python3 tools/make_tables.py       # results/* -> tables/t_lengths_kernel.tex and tables/numbers.tex (macros used in the text)
latexmk -xelatex main.tex          # needs TeX Live with XeLaTeX, siunitx, tcolorbox; fonts TeX Gyre Pagella (+Math), Inter, Inconsolata
```

Layout: `main.tex` + `style.tex`; `sections/` (one file per chapter); `diagrams/` (TikZ); `figures/` (generated
plots); `tables/` (generated LaTeX); `tools/` (generators; `data.py` is the access layer to the raw files and mirrors
pocketfft's factorisation for the pass counts of one plot).

Every number in a plot or generated table is read from a file under `../../results/`. Numbers quoted from a repository
document cite that document. The compilers behind each number are named in the performance chapter's method box and
in the captions: clang 19.1.1 / GCC 14.2.0 and clang 23.1.6 / GCC 15.3. Requires Python 3 with matplotlib, numpy and
fontTools (Inter is converted once to TrueType outlines in `tools/.fontcache/`, as in the gf-complete report).
