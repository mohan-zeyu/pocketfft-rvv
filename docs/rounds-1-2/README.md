# Record of rounds 1 and 2

The engine that these documents describe was replaced in round 3 (`docs/design.md`). They stay as the record of how it was built and measured, unchanged except for their place: they were in `docs/`, and the
measurements they refer to as `results/...` are now in `results/rounds-1-2/`.

| file | formerly | today |
|:---|:---|:---|
| `design.md`, `performance-report.md`, `correctness-report.md` | the same names in `docs/` | new documents of the same names in `docs/` |
| `integration-survey.md` | `docs/integration.md` | `docs/integration.md` is a short guide; the survey has the quoted source code of NumPy, PyTorch, ITK and SciPy |
| `hardware-run-guide.md` | `docs/hardware-run-guide.md` | the short guide of the same name; this one has the sources for boards and kernel interfaces |
| `tests-README.md` | `tests/README.md` | the test program and scripts of round 1, most of which are still in `tests/`, `bench/` and `scripts/` |
| `gen_tables.py`, `data/` | `docs/gen_tables.py`, `docs/data/` | generates the tables of these reports |

Paths such as `/home/user/research` or `/home/user/fft-rvv` existed only on the machine of these rounds. The numbers are instruction counts under QEMU; why that measure was misleading is explained in `docs/design.md`, section 2.
