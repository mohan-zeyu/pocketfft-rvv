# pocketfft as it comes from upstream

`pocketfft_hdronly.upstream.h` is `pocketfft_hdronly.h` of <https://github.com/mreineck/pocketfft>,
branch `cpp`, revision `4d865cb`, without any change. It is not for use:

* `make dist` compares it with `pocketfft_hdronly.h` of this repository and writes the difference to
  `dist/pocketfft_hdronly.rvv.patch`;
* `tests/run.py other-architectures` checks that nothing changes for processors without the engine.

[CONTRIBUTING.md](../CONTRIBUTING.md) says how to take over a newer version.
