# Timing simulation with gem5

`bench/cycles.py` adds up costs of instructions and counts cache misses, but has no time for them.
For calls that depend on memory, `run.py` simulates a generic processor with
[gem5](https://www.gem5.org), which waits for its caches and its DRAM. The numbers are for comparing
two versions of the code on the same machine. They do not predict the time on a real one.

| File | Purpose |
|:---|:---|
| `run.py` | makes the programs, runs the simulations and writes `gem5.csv`, `gem5_matrix.csv` and `gem5_width.csv` |
| `machine.py` | the simulated machine: processor in or out of order, two levels of cache, DRAM |
| `hwcap.cpp` | tells the programs that the processor has vectors, which gem5 does not do |

```bash
bench/gem5/run.py --help
GEM5=/path/to/gem5.opt bench/gem5/run.py calls --only 1,65536
```

## The machines

| | in order | out of order |
|:---|:---|:---|
| model of gem5 | `RiscvMinorCPU` | `RiscvO3CPU` |
| resembles | SpacemiT X60 | XuanTie C920v2 |
| vector register | 256 bits | 128 bits |
| clock | 1.6 GHz | 2.6 GHz |
| L1 data cache | 32 KiB, 4 ways | 64 KiB, 4 ways |
| L2 cache | 512 KiB, 16 ways | 2 MiB, 16 ways |
| DRAM | DDR3-1600 | DDR4-2400 |

"Prefetching" adds prefetchers that recognize strides to both caches. "Half the bandwidth" has
LPDDR3-1600 with a bus of 32 bits.

## Building gem5

The results were made with version 26.0 (branch `stable`, commit
`253fdb826cb6fbdffadb59d4e30994d831e18e9f`), built in its source directory with

```bash
scons build/RISCV/gem5.opt
```

This takes more than two hours of processor time. The optional libraries HDF5, tcmalloc and Capstone
were not there and are not needed.
