"""Replay recorded commands into sched_core and check every DECIDE answer.
The vectors come from sim/scripts/make_vectors.py (Python model of the co-processor)."""
import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

VECTORS = os.environ.get("VECTORS", os.path.join(os.path.dirname(__file__), "vec_random", "vectors.txt"))
OPS = {"A": 1, "R": 2, "U": 3, "D": 4, "C": 5}


async def send(dut, op, slot=0, c=0, dd=0, v=0, x=0, cur=0x20, noisy=0, crit=0):
    await FallingEdge(dut.clk)
    while not int(dut.cmd_ready.value):
        await FallingEdge(dut.clk)
    dut.cmd_op.value = op
    dut.cmd_slot.value = slot
    dut.cmd_c.value = c
    dut.cmd_dd.value = dd
    dut.cmd_v.value = v
    dut.cmd_x.value = x & 0xFFFFFFFF
    dut.cmd_cur.value = cur
    dut.cmd_noisy.value = noisy
    dut.cmd_crit.value = crit
    dut.cmd_valid.value = 1
    await FallingEdge(dut.clk)
    dut.cmd_valid.value = 0


async def wait_result(dut):
    while True:
        await FallingEdge(dut.clk)
        if int(dut.res_valid.value):
            return (int(dut.res_slot.value), int(dut.res_none.value),
                    int(dut.res_guard.value), int(dut.res_crit.value), int(dut.res_cycles.value))


@cocotb.test()
async def replay_vectors(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.cmd_valid.value = 0
    dut.cmd_crit.value = 0
    dut.w_we.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0

    lines = open(VECTORS).read().split("\n")
    decisions = mismatches = 0
    cycles = {"guard": [], "scorer": [], "critical": []}
    for line in lines:
        if not line:
            continue
        f = line.split()
        kind, a = f[0], [int(x) for x in f[1:]]
        if kind == "W":
            await FallingEdge(dut.clk)
            dut.w_we.value = 1
            dut.w_addr.value = a[0]
            dut.w_data.value = a[1]
            await FallingEdge(dut.clk)
            dut.w_we.value = 0
        elif kind == "A":
            slot, C, D, v, d = a[:5]
            crit = a[5] if len(a) > 5 else 0
            await send(dut, OPS["A"], slot=slot, c=C, dd=D, v=v, x=d, crit=crit)
        elif kind == "R":
            await send(dut, OPS["R"], slot=a[0])
        elif kind == "U":
            await send(dut, OPS["U"], slot=a[0], x=a[1])
        elif kind == "C":
            await send(dut, OPS["C"])
        elif kind == "D":
            t, cur, noisy, exp_slot, exp_status = a      # status: 0 scorer, 1 guard, 2 critical first
            await send(dut, OPS["D"], x=t, cur=0x20 if cur < 0 else cur, noisy=noisy)
            slot, none, guard, crit, cyc = await wait_result(dut)
            got = -1 if none else slot
            status = 2 if crit else guard
            decisions += 1
            cycles[("scorer", "guard", "critical")[status]].append(cyc)
            if got != exp_slot or status != exp_status:
                mismatches += 1
                dut._log.error("decision %d: got slot %d status %d, expected %d status %d",
                               decisions, got, status, exp_slot, exp_status)
                assert mismatches < 5
    for k, v in cycles.items():
        if v:
            dut._log.info("%s decisions: %d, cycles min %d mean %.1f max %d", k, len(v), min(v), sum(v) / len(v), max(v))
    dut._log.info("%d decisions, %d mismatches", decisions, mismatches)
    assert mismatches == 0
