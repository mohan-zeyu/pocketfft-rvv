# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""A processor with a vector unit, two levels of cache and DRAM, for gem5's system call emulation.

bench/gem5/run.py starts it:

  gem5.opt -d <directory> machine.py [options] -- <program> <arguments>

It ends with the exit status of the program.

The defaults resemble a SpacemiT X60: in order, registers of 256 bits, 32 KiB L1, 512 KiB L2,
1.6 GHz. It is not a model of that core but gem5's generic one with its usual latencies.
"""

import argparse
import sys

import m5
import m5.objects as gem5
from m5.objects.BaseMinorCPU import minorMakeOpClassSet

# What MinorCPU's unit for memory accesses can do by default, and all vector accesses. Without the
# last ones, a program with segment loads (vlseg2) would wait forever.
SCALAR_ACCESSES = ["MemRead", "MemWrite", "FloatMemRead", "FloatMemWrite"]
VECTOR_ACCESSES = [
    *("SimdUnitStrideLoad", "SimdUnitStrideStore"),
    *("SimdUnitStrideMaskLoad", "SimdUnitStrideMaskStore"),
    *("SimdStridedLoad", "SimdStridedStore", "SimdIndexedLoad", "SimdIndexedStore"),
    *("SimdUnitStrideFaultOnlyFirstLoad", "SimdWholeRegisterLoad", "SimdWholeRegisterStore"),
    *("SimdUnitStrideSegmentedLoad", "SimdUnitStrideSegmentedStore"),
    "SimdUnitStrideSegmentedFaultOnlyFirstLoad",
    *("SimdStrideSegmentedLoad", "SimdStrideSegmentedStore"),
]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cpu", choices=("minor", "o3"), default="minor", help="in or out of order"
    )
    parser.add_argument("--vlen", type=int, default=256, help="bits of a vector register")
    parser.add_argument("--l1", default="32KiB", help="size of the L1 data cache")
    parser.add_argument("--l1ways", type=int, default=4)
    parser.add_argument("--l2", default="512KiB")
    parser.add_argument("--mem", default="DDR3_1600_8x8", help="gem5's name of a DRAM")
    parser.add_argument("--clock", default="1.6GHz")
    parser.add_argument(
        "--prefetch", action="store_true", help="prefetchers in both caches that know strides"
    )
    parser.add_argument(
        "--prefetch-next",
        type=int,
        default=0,
        metavar="N",
        help="prefetchers of the next N lines (L2: 2 N) instead",
    )
    parser.add_argument("command", nargs="+", help="program and arguments, after --")
    return parser.parse_args()


def processor(kind: str, vlen: int) -> gem5.BaseCPU:
    cpu = {"minor": gem5.RiscvMinorCPU, "o3": gem5.RiscvO3CPU}[kind]()
    cpu.isa = [gem5.RiscvISA(vlen=vlen, elen=64)]
    if kind == "minor":
        memory = gem5.MinorFU(
            opClasses=minorMakeOpClassSet([*SCALAR_ACCESSES, *VECTOR_ACCESSES]),
            timings=[
                gem5.MinorFUTiming(description="Mem", srcRegsRelativeLats=[1], extraAssumedLat=2)
            ],
            opLat=1,
        )
        integer = [gem5.MinorDefaultIntFU(), gem5.MinorDefaultIntFU()]
        integer += [gem5.MinorDefaultIntMulFU(), gem5.MinorDefaultIntDivFU()]
        vector = [gem5.MinorDefaultFloatSimdFU(), gem5.MinorDefaultPredFU()]
        units = [*integer, *vector, memory, gem5.MinorDefaultMiscFU()]
        cpu.executeFuncUnits = gem5.MinorFUPool(funcUnits=units)
    return cpu


def cache(size: str, ways: int, latency: int, misses: int, targets: int) -> gem5.Cache:
    """misses: how many it can wait for; targets: how many accesses to each of them"""
    return gem5.Cache(
        size=size,
        assoc=ways,
        tag_latency=latency,
        data_latency=latency,
        response_latency=1,
        mshrs=misses,
        tgts_per_mshr=targets,
        write_buffers=8,
    )


def add_prefetchers(args: argparse.Namespace, l1: gem5.Cache, l2: gem5.Cache) -> None:
    if args.prefetch:
        l1.prefetcher = gem5.StridePrefetcher(degree=4, latency=1)
        l2.prefetcher = gem5.StridePrefetcher(degree=8, latency=1)
    if args.prefetch_next:
        l1.prefetcher = gem5.TaggedPrefetcher(degree=args.prefetch_next, latency=1)
        l2.prefetcher = gem5.TaggedPrefetcher(degree=2 * args.prefetch_next, latency=1)


def machine(args: argparse.Namespace) -> gem5.System:
    s = gem5.System(
        clk_domain=gem5.SrcClockDomain(clock=args.clock, voltage_domain=gem5.VoltageDomain()),
        mem_mode="timing",
        mem_ranges=[gem5.AddrRange("1GiB")],
    )
    s.cpu = processor(args.cpu, args.vlen)
    s.cpu.icache = cache("32KiB", ways=4, latency=1, misses=4, targets=8)
    s.cpu.dcache = cache(args.l1, ways=args.l1ways, latency=2, misses=8, targets=8)
    s.l2 = cache(args.l2, ways=16, latency=12, misses=16, targets=12)
    add_prefetchers(args, s.cpu.dcache, s.l2)

    s.l2bus, s.membus = gem5.L2XBar(), gem5.SystemXBar()
    s.cpu.icache.cpu_side, s.cpu.dcache.cpu_side = s.cpu.icache_port, s.cpu.dcache_port
    s.cpu.icache.mem_side = s.l2bus.cpu_side_ports
    s.cpu.dcache.mem_side = s.l2bus.cpu_side_ports
    s.cpu.mmu.connectWalkerPorts(s.l2bus.cpu_side_ports, s.l2bus.cpu_side_ports)
    s.l2.cpu_side, s.l2.mem_side = s.l2bus.mem_side_ports, s.membus.cpu_side_ports
    s.system_port = s.membus.cpu_side_ports
    s.mem_ctrl = gem5.MemCtrl(dram=getattr(gem5, args.mem)(range=s.mem_ranges[0]))
    s.mem_ctrl.port = s.membus.mem_side_ports

    s.workload = gem5.SEWorkload.init_compatible(args.command[0])
    s.cpu.workload = gem5.Process(cmd=args.command)
    s.cpu.createInterruptController()
    s.cpu.createThreads()
    return s


root = gem5.Root(full_system=False, system=machine(parse_arguments()))
m5.instantiate()
end = m5.simulate()
print(f"{end.getCause()}, exit status of the program: {end.getCode()}")
sys.exit(end.getCode())
