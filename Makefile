# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
#
# The commands of this repository; `make` alone lists them. The scripts that they call do the work
# and have a --help of their own. The library is only headers and needs no build.
#
#   JOBS=n      processes at a time, one for each processor if it is not set
#   UPDATE=1    copy complete and successful results from build/results/ to results/
#   PYTHON=...  the Python whose PyTorch gets the extension

JOBS ?= $(shell nproc)
UPDATE ?=
export PYTHON ?= python3
UPDATE_OPTION := $(if $(UPDATE),--update)

CHECK := tests/run.py -j $(JOBS)
RISCV64 := numpy rows arrays rounding fftw inlining code-size compilers

.DEFAULT_GOAL := help
.NOTPARALLEL:
.PHONY: help check check-riscv64 check-other-architectures check-files check-mistakes check-all bench \
  tables report dist extension lint format clean

help: ## this list
	@echo "make <target> [JOBS=n] [UPDATE=1]"
	@awk -F ':.*## ' '/^[a-z0-9-]+:.*## / { printf "  %-26s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

check: check-files check-riscv64 check-other-architectures ## what the CI runs (minutes)
	tests/mistakes.py -j $(JOBS) --sample

check-riscv64: ## the part of `make check` for riscv64 with an emulator
	scripts/fetch_fftw.py
	$(CHECK) --quick $(RISCV64)

check-other-architectures: ## the part of `make check` for x86-64 and AArch64
	$(CHECK) --quick other-architectures

check-files: ## the driver of the checks, dist/, the numbers in the documents, shared files
	$(CHECK) driver
	tests/test_mistakes.py
	scripts/make_single_header.py --check
	docs/gen_tables.py --check
	docs/technical-report/tools/make_tables.py --check
	cd plugins && sha256sum --check --quiet SHA256SUMS

check-mistakes: ## plant mistakes in copies of the engine, which the checks have to notice
	tests/mistakes.py -j $(JOBS) $(UPDATE_OPTION)

check-all: check-files check-mistakes ## the complete checks (an hour)
	scripts/fetch_fftw.py
	$(CHECK) $(UPDATE_OPTION)

bench: ## estimated cycles, instructions and size of the code (an hour; QEMU with plugins)
	plugins/build.sh
	bench/cycles.py -j $(JOBS) $(UPDATE_OPTION)
	bench/instructions.py -j $(JOBS) $(UPDATE_OPTION)
	bench/architectures.py -j $(JOBS) $(UPDATE_OPTION)
	bench/code_size.py $(UPDATE_OPTION)

tables: ## write the tables in the documents from results/
	docs/gen_tables.py

report: ## write the technical report from results/ (matplotlib, XeLaTeX)
	$(MAKE) -C docs/technical-report

dist: ## write dist/: the library in one file, and as a patch for upstream's
	scripts/make_single_header.py

extension: ## the extension for the PyTorch of this machine, with its test
	mkdir -p build
	pytorch/build.sh build/fft_plugin.so
	$(PYTHON) pytorch/check.py build/fft_plugin.so

lint: ## check the style of all files of this project
	scripts/lint.sh

format: ## format the C++ and Python files of this project
	scripts/lint.sh --format

clean: ## remove build/
	rm -rf build
