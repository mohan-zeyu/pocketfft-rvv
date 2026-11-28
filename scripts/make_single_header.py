#!/usr/bin/env python3
"""Produce the single-file form dist/pocketfft_hdronly_rvv.h (pocketfft_hdronly.h with pocketfft_rvv.h and
pocketfft_rvv_real.h inlined) and dist/pocketfft_hdronly.rvv.patch (diff of pocketfft_hdronly.h against the
pristine upstream header), for NumPy / PyTorch style vendoring of one file."""
import pathlib
import subprocess

root = pathlib.Path(__file__).resolve().parent.parent
main = (root / 'pocketfft_hdronly.h').read_text()
helper = (root / 'pocketfft_rvv.h').read_text()
real = (root / 'pocketfft_rvv_real.h').read_text().replace('#include "pocketfft_rvv.h"\n', '')

# pocketfft_rvv.h has two parts: the compile-time gate (macros and system headers, wanted at global scope) and
# the kernels (wanted inside namespace detail). The main header includes it three times: gate only, kernels
# inside detail, and once more ahead of the real-transform header (a no-op because of the include guard).
GATE_END = '#endif // POCKETFFT_RVV_GATE_H\n'
cut = helper.index(GATE_END) + len(GATE_END)
gate, kernels = helper[:cut], helper[cut:]

gate_inc = '#define POCKETFFT_RVV_GATE_ONLY\n#include "pocketfft_rvv.h"\n#undef POCKETFFT_RVV_GATE_ONLY\n'
assert main.count(gate_inc) == 1 and main.count('#include "pocketfft_rvv.h"\n') == 3
out = main.replace(gate_inc, '// ---- begin inlined pocketfft_rvv.h (gate) ----\n' + gate + '// ---- end inlined pocketfft_rvv.h (gate) ----\n')
first = out.index('#include "pocketfft_rvv.h"\n')
out = out[:first] + '// ---- begin inlined pocketfft_rvv.h (kernels) ----\n' + kernels + \
      '\n// ---- end inlined pocketfft_rvv.h (kernels) ----\n' + out[first + len('#include "pocketfft_rvv.h"\n'):]
out = out.replace('#include "pocketfft_rvv.h"\n', '')
assert out.count('#include "pocketfft_rvv_real.h"\n') == 1
out = out.replace('#include "pocketfft_rvv_real.h"\n',
                  '// ---- begin inlined pocketfft_rvv_real.h ----\n' + real + '\n// ---- end inlined pocketfft_rvv_real.h ----\n')
(root / 'dist').mkdir(exist_ok=True)
(root / 'dist' / 'pocketfft_hdronly_rvv.h').write_text(out)

# upstream/pocketfft_hdronly.upstream.h is the pristine upstream header (mreineck/pocketfft, branch cpp, 4d865cb)
diff = subprocess.run(['diff', '-u', '--label', 'a/pocketfft_hdronly.h', '--label', 'b/pocketfft_hdronly.h',
                       str(root / 'upstream' / 'pocketfft_hdronly.upstream.h'), str(root / 'pocketfft_hdronly.h')],
                      capture_output=True, text=True).stdout
(root / 'dist' / 'pocketfft_hdronly.rvv.patch').write_text(diff)
print("wrote dist/pocketfft_hdronly_rvv.h (%d lines) and dist/pocketfft_hdronly.rvv.patch (%d lines)" % (out.count('\n'), diff.count('\n')))
