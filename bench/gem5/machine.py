"""A processor with vector unit, two cache levels and DRAM for gem5's system call emulation (used by run.py):

    gem5.opt -d OUT machine.py --cpu minor|o3 --vlen 256 --l1 32KiB --l1ways 4 --l2 512KiB --mem DDR3_1600_8x8 [--prefetch | --tagged 2] -- program arguments

The defaults resemble a SpacemiT X60 (in order, VLEN 256, 32 KiB L1D, 512 KiB L2, 1.6 GHz).  Not a model of that core: gem5's generic
MinorCPU with its default latencies.
"""

import argparse

import m5
from m5.objects import *  # noqa: F401,F403

p = argparse.ArgumentParser()
p.add_argument("--cpu", choices=("minor", "o3"), default="minor")
p.add_argument("--vlen", type=int, default=256)
p.add_argument("--l1", default="32KiB")
p.add_argument("--l1ways", type=int, default=4)
p.add_argument("--l2", default="512KiB")
p.add_argument("--l2ways", type=int, default=16)
p.add_argument("--mem", default="DDR3_1600_8x8")
p.add_argument("--clock", default="1.6GHz")
p.add_argument("--prefetch", action="store_true", help="stride prefetchers in both caches")
p.add_argument(
    "--tagged", type=int, default=0, help="next-line prefetchers of this degree in both caches"
)
p.add_argument("command", nargs=argparse.REMAINDER)
a = p.parse_args()
command = [c for c in a.command if c != "--"]

s = System(
    clk_domain=SrcClockDomain(clock=a.clock, voltage_domain=VoltageDomain()),
    mem_mode="timing",
    mem_ranges=[AddrRange("1GiB")],
)
s.cpu = {"minor": RiscvMinorCPU, "o3": RiscvO3CPU}[a.cpu]()
s.cpu.isa = [RiscvISA(vlen=a.vlen, elen=64)]
if a.cpu == "minor":
    # the default pool of functional units has none for segment accesses: a program with vlseg2 would wait for ever
    from m5.objects.BaseMinorCPU import *  # noqa: F401,F403

    vector = """UnitStrideLoad UnitStrideStore UnitStrideMaskLoad UnitStrideMaskStore StridedLoad StridedStore IndexedLoad IndexedStore
        UnitStrideFaultOnlyFirstLoad WholeRegisterLoad WholeRegisterStore UnitStrideSegmentedLoad UnitStrideSegmentedStore
        UnitStrideSegmentedFaultOnlyFirstLoad StrideSegmentedLoad StrideSegmentedStore""".split()

    class MemoryUnit(MinorFU):
        opClasses = minorMakeOpClassSet(
            ["MemRead", "MemWrite", "FloatMemRead", "FloatMemWrite"] + ["Simd" + v for v in vector]
        )
        timings = [MinorFUTiming(description="Mem", srcRegsRelativeLats=[1], extraAssumedLat=2)]
        opLat = 1

    s.cpu.executeFuncUnits = MinorFUPool(
        funcUnits=[
            MinorDefaultIntFU(),
            MinorDefaultIntFU(),
            MinorDefaultIntMulFU(),
            MinorDefaultIntDivFU(),
            MinorDefaultFloatSimdFU(),
            MinorDefaultPredFU(),
            MemoryUnit(),
            MinorDefaultMiscFU(),
        ]
    )


def cache(size, ways, latency, mshrs, targets):
    return Cache(
        size=size,
        assoc=ways,
        tag_latency=latency,
        data_latency=latency,
        response_latency=1,
        mshrs=mshrs,
        tgts_per_mshr=targets,
        write_buffers=8,
    )


s.cpu.icache = cache("32KiB", 4, 1, 4, 8)
s.cpu.dcache = cache(a.l1, a.l1ways, 2, 8, 8)
s.l2 = cache(a.l2, a.l2ways, 12, 16, 12)
if a.prefetch:
    s.cpu.dcache.prefetcher = StridePrefetcher(degree=4, latency=1)
    s.l2.prefetcher = StridePrefetcher(degree=8, latency=1)
if a.tagged:
    s.cpu.dcache.prefetcher = TaggedPrefetcher(degree=a.tagged, latency=1)
    s.l2.prefetcher = TaggedPrefetcher(degree=2 * a.tagged, latency=1)
s.l2bus = L2XBar()
s.membus = SystemXBar()
s.cpu.icache.cpu_side = s.cpu.icache_port
s.cpu.dcache.cpu_side = s.cpu.dcache_port
s.cpu.icache.mem_side = s.l2bus.cpu_side_ports
s.cpu.dcache.mem_side = s.l2bus.cpu_side_ports
s.cpu.mmu.connectWalkerPorts(s.l2bus.cpu_side_ports, s.l2bus.cpu_side_ports)
s.l2.cpu_side = s.l2bus.mem_side_ports
s.l2.mem_side = s.membus.cpu_side_ports
s.system_port = s.membus.cpu_side_ports
s.mem_ctrl = MemCtrl(dram=getattr(m5.objects, a.mem)(range=s.mem_ranges[0]))
s.mem_ctrl.port = s.membus.mem_side_ports
s.workload = SEWorkload.init_compatible(command[0])
s.cpu.workload = Process(cmd=command)
s.cpu.createInterruptController()
s.cpu.createThreads()
Root(full_system=False, system=s)
m5.instantiate()
event = m5.simulate()
print("exit:", event.getCause())
