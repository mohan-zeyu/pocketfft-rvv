#!/bin/sh
# Build the technical report: derive plot data from ../results, then typeset with tectonic (XeTeX).
set -e
cd "$(dirname "$0")"
python3 -I tools/prepare_data.py
tectonic --keep-logs main.tex
