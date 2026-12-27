# Contributing

## Tools

[README.md](README.md) names the packages for `make check`. Programs are looked for in `PATH`;
`scripts/toolchain.py` lists what it finds, and `scripts/toolchain.py --help` the variables for
others. For an emulator elsewhere, set `QEMU_PREFIX` to its installation, for example
`QEMU_PREFIX=/opt/qemu make check`. The estimates in `results/` come from QEMU 11.1.3, configured
with `--enable-plugins`. `make lint` needs clang-format 18, shellcheck and ruff 0.16.9.

## Build and test

`make` lists the commands. These are the most important ones:

```bash
make check            # what the CI runs, in minutes
make lint             # the style of all files of this project
make check-mistakes   # do the checks notice mistakes in the engine? in about half an hour
make check-all        # the complete checks, in about an hour
```

One check or one failed run is faster, see [tests/README.md](tests/README.md).

## A change of the engine

* `make check` has to pass. A new path through the engine needs a test that reaches it. Show that the
  test works: add a mistake in the new code to `tests/mistakes.toml` and run `tests/mistakes.py` with
  its name. If this program says that the list does not fit the code any more, change the list, too.
* If a change is made for speed, show it for the lengths around it, too. This measures the engine of
  another commit beside the present one:

  ```bash
  plugins/build.sh   # once, needs a QEMU with plugins
  bench/cycles.py --baseline HEAD --only "numpy-fft double"
  bench/instructions.py --baseline HEAD --only "clang-dispatch c2c"
  ```

* Numbers that choose an algorithm or limit a size are in `pocketfft_rvv/tuning.h`, with a name and
  a reason.
* Raise the version in `pocketfft_rvv/config.h` and run `make dist`. The version is part of the name
  of a namespace that keeps different engines in one process apart, so `make dist` insists on it.
  Until a version is released, `scripts/make_single_header.py --same-version` keeps it.
* Say in [CHANGELOG.md](CHANGELOG.md) what a user of the library will notice.

## Style

`make format` formats the C++ and Python files of this project. `pocketfft_hdronly.h` keeps the
style of upstream, so that the difference stays small. A comment says what the code cannot say: a
reason, a unit, a contract. The names of a benchmark, its result file and its columns are the same
words.

## Generated files

| Files | Made from | By |
|:---|:---|:---|
| `dist/` | the headers | `make dist` |
| the tables between `<!-- gen:... -->` and `<!-- /gen -->` in the documents | `results/` | `make tables` |
| `results/*.csv` | measurements | the programs that [results/README.md](results/README.md) names, with `--update` |
| `plugins/costs/` | tables of rvv-bench | `plugins/make_costs.py` |

`make check` fails if the first two are out of date.

## A newer pocketfft

`upstream/pocketfft_hdronly.upstream.h` is upstream's header without any change, and
`dist/pocketfft_hdronly.rvv.patch` has the hooks of this project. To take over a newer version, raise
the version of the engine in `pocketfft_rvv/config.h`, because upstream's classes are in its
namespace, too. Then put the new header in both places and apply the patch:

```bash
cp new/pocketfft_hdronly.h upstream/pocketfft_hdronly.upstream.h
cp new/pocketfft_hdronly.h pocketfft_hdronly.h
patch -p1 < dist/pocketfft_hdronly.rvv.patch
make dist check
```

Write the new revision into [upstream/README.md](upstream/README.md).
