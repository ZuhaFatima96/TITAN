"""End-to-end test of the FPGA top level through the UART pins (bridge + UART + core).
Uses a fast baud rate (CLKS_PER_BIT=8) so the simulation is quick."""
import os
import struct

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge

BIT = int(os.environ.get("CLKS_PER_BIT", "8"))
VECTORS = os.environ.get("VECTORS", os.path.join(os.path.dirname(__file__), "vec_trained", "vectors.txt"))
MAX_DECISIONS = int(os.environ.get("MAX_DECISIONS", "150"))


async def send_byte(dut, b):
    dut.UART_TXD_IN.value = 0
    await ClockCycles(dut.CLK100MHZ, BIT)
    for i in range(8):
        dut.UART_TXD_IN.value = (b >> i) & 1
        await ClockCycles(dut.CLK100MHZ, BIT)
    dut.UART_TXD_IN.value = 1
    await ClockCycles(dut.CLK100MHZ, BIT)


async def send(dut, data):
    for b in data:
        await send_byte(dut, b)


async def recv_byte(dut, timeout=200000):
    n = 0
    while int(dut.UART_RXD_OUT.value) == 1:
        await RisingEdge(dut.CLK100MHZ)
        n += 1
        assert n < timeout, "no reply on UART"
    await ClockCycles(dut.CLK100MHZ, BIT // 2)
    v = 0
    for i in range(8):
        await ClockCycles(dut.CLK100MHZ, BIT)
        v |= int(dut.UART_RXD_OUT.value) << i
    await ClockCycles(dut.CLK100MHZ, BIT)
    return v


@cocotb.test()
async def uart_end_to_end(dut):
    cocotb.start_soon(Clock(dut.CLK100MHZ, 10, unit="ns").start())
    dut.UART_TXD_IN.value = 1
    dut.CPU_RESETN.value = 0
    await ClockCycles(dut.CLK100MHZ, 10)
    dut.CPU_RESETN.value = 1
    await ClockCycles(dut.CLK100MHZ, 10)

    await send(dut, [0x07])
    assert await recv_byte(dut) == 0xA5, "PING failed"

    decisions = 0
    for line in open(VECTORS):
        f = line.split()
        if not f:
            continue
        k, a = f[0], [int(x) for x in f[1:]]
        if k == "W":
            if a[0] < 256:
                await send(dut, struct.pack("<BBI", 0x06, a[0], a[1]))
            else:
                await send(dut, struct.pack("<BHI", 0x08, a[0], a[1]))
        elif k == "A":
            crit = a[5] if len(a) > 5 else 0
            await send(dut, struct.pack("<BBHHHI", 0x01, a[0] | (crit << 7), *a[1:5]))
        elif k == "R":
            await send(dut, bytes([0x02, a[0]]))
        elif k == "U":
            await send(dut, struct.pack("<BBI", 0x03, *a))
        elif k == "C":
            await send(dut, bytes([0x05]))
        elif k == "D":
            t, cur, noisy, exp_slot, exp_status = a      # status: 0 scorer, 1 guard, 2 critical first
            await send(dut, struct.pack("<BIBB", 0x04, t, 0xFF if cur < 0 else cur, noisy))
            r = [await recv_byte(dut) for _ in range(4)]
            got = -1 if r[0] == 0xFF else r[0]
            status = 2 if (r[1] & 4) else (r[1] & 1)
            assert got == exp_slot and status == exp_status, (decisions, r, exp_slot, exp_status)
            decisions += 1
            if decisions >= MAX_DECISIONS:
                break
    dut._log.info("%d decisions over UART, all match", decisions)
