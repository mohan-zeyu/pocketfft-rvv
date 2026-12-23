#!/usr/bin/env python3
"""Produce the single-file form dist/pocketfft_hdronly_rvv.h (pocketfft_hdronly.h with both parts of pocketfft_rvv.h inlined) and
dist/pocketfft_hdronly.rvv.patch (diff of pocketfft_hdronly.h against the pristine upstream header), for NumPy / PyTorch style
vendoring of one file."""
import pathlib
import subprocess

root = pathlib.Path(__file__).resolve().parent.parent
main = (root / 'pocketfft_hdronly.h').read_text()
backend = (root / 'pocketfft_rvv.h').read_text()

# pocketfft_rvv.h has two parts: the compile-time gate (macros and system headers, wanted at global scope, before the library opens
# its namespaces) and the code (wanted inside pocketfft::detail, before the plan classes that use it).
GATE_END = '#endif // POCKETFFT_RVV_GATE_H\n'
INCLUDE = '#include "pocketfft_rvv.h"\n'
GATE_INCLUDE = '#define POCKETFFT_RVV_GATE_ONLY\n' + INCLUDE + '#undef POCKETFFT_RVV_GATE_ONLY\n'
assert backend.count(GATE_END) == 1 and main.count(GATE_INCLUDE) == 1 and main.count(INCLUDE) == 2
cut = backend.index(GATE_END) + len(GATE_END)


def inlined(part, text):
    return f'// ---- begin inlined pocketfft_rvv.h ({part}) ----\n{text}// ---- end inlined pocketfft_rvv.h ({part}) ----\n'


out = main.replace(GATE_INCLUDE, inlined('gate', backend[:cut])).replace(INCLUDE, inlined('code', backend[cut:]))
assert 'pocketfft_rvv.h"' not in out
(root / 'dist').mkdir(exist_ok=True)
(root / 'dist' / 'pocketfft_hdronly_rvv.h').write_text(out)

# upstream/pocketfft_hdronly.upstream.h is the pristine upstream header (mreineck/pocketfft, branch cpp, 4d865cb)
diff = subprocess.run(['diff', '-u', '--label', 'a/pocketfft_hdronly.h', '--label', 'b/pocketfft_hdronly.h',
                       str(root / 'upstream' / 'pocketfft_hdronly.upstream.h'), str(root / 'pocketfft_hdronly.h')],
                      capture_output=True, text=True).stdout
(root / 'dist' / 'pocketfft_hdronly.rvv.patch').write_text(diff)
print("wrote dist/pocketfft_hdronly_rvv.h (%d lines) and dist/pocketfft_hdronly.rvv.patch (%d lines)" % (out.count('\n'), diff.count('\n')))
