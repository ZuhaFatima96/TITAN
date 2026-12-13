"""PC side of the hardware-in-the-loop test (Nexys A7 over USB-UART).

Two modes:
  python host.py --port COM5 vectors ../tb/vec_trained/vectors.txt
      Sends a recorded command list (weights + episodes) and checks every DECIDE answer.
  python host.py --port COM5 live --model ../sim/out/model_int.json --episodes 20 [--crit-frac 0.2]
      Runs fresh simulated episodes; at every decision the FPGA chooses the job.
      The same commands go to the Python model of the co-processor, and the answers are compared.
      --crit-frac 0.2 marks 20% of jobs as critical (mixed criticality: critical jobs run first).
Both write a CSV with one row per decision (FPGA answer, expected answer, clock cycles).

Needs: pip install pyserial numpy scipy
On Windows the board shows up as two COM ports; the UART is usually the higher number.
On Linux it is usually /dev/ttyUSB1.
"""
import argparse
import csv
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))


class Board:
    def __init__(self, port, baud=115200):
        import serial
        self.ser = serial.Serial(port, baud, timeout=2)
        time.sleep(0.1)
        self.ser.reset_input_buffer()

    def ping(self):
        self.ser.write(bytes([0x07]))
        r = self.ser.read(1)
        return r == bytes([0xA5])

    def write_weights(self, words):
        for a, w in enumerate(words):
            if a < 256:
                self.ser.write(struct.pack("<BBI", 0x06, a, w & 0xFFFFFFFF))
            else:                                   # only needed for the H = 32 build
                self.ser.write(struct.pack("<BHI", 0x08, a, w & 0xFFFFFFFF))
        self.ser.flush()

    def clear(self):
        self.ser.write(bytes([0x05]))

    def arrive(self, slot, C, D, v, d, crit=0):
        self.ser.write(struct.pack("<BBHHHI", 0x01, slot | (0x80 if crit else 0), C, D, v, d))

    def remove(self, slot):
        self.ser.write(bytes([0x02, slot]))

    def run(self, slot, ticks):
        self.ser.write(struct.pack("<BBI", 0x03, slot, ticks))

    def decide(self, t, cur, noisy):
        self.ser.write(struct.pack("<BIBB", 0x04, t, 0xFF if cur is None else cur, int(noisy)))
        r = self.ser.read(4)
        if len(r) != 4:
            raise TimeoutError("no answer from the board (check port, baud, bitstream)")
        slot, status, cycles = struct.unpack("<BBH", r)
        none = bool(status & 2)
        code = 2 if status & 4 else (status & 1)     # 0 scorer, 1 EDF guard, 2 critical job first
        return (None if none else slot), code, cycles


def mode_vectors(board, path, out_csv):
    rows, bad = [], 0
    with open(path) as f:
        lines = [ln.split() for ln in f if ln.strip()]
    words = [int(x[2]) for x in lines if x[0] == "W"]
    board.write_weights(words)
    for x in lines:
        k, a = x[0], [int(v) for v in x[1:]]
        if k == "A":
            board.arrive(*a)                           # slot, C, D, v, d[, crit]
        elif k == "R":
            board.remove(a[0])
        elif k == "U":
            board.run(*a)
        elif k == "C":
            board.clear()
        elif k == "D":
            t, cur, noisy, exp_slot, exp_status = a
            slot, status, cyc = board.decide(t, None if cur < 0 else cur, noisy)
            got = -1 if slot is None else slot
            ok = (got == exp_slot) and (status == exp_status)
            bad += not ok
            rows.append(dict(t=t, fpga_slot=got, expected_slot=exp_slot, status=status, cycles=cyc, match=int(ok)))
    save(rows, out_csv)
    return rows, bad


def mode_live(board, model_path, episodes, load, out_csv, guard_noisy=False, crit_frac=0.0):
    import numpy as np
    from scripts.make_vectors import load_model
    from titan_sim.data import DELTA, LATENCY
    from titan_sim.export import weight_words
    from titan_sim.hwmodel import CoProc, CoProcPolicy
    from titan_sim.simulator import simulate
    from titan_sim.workload_ext import make_instance_x

    q = load_model(model_path)
    board.write_weights(weight_words(q, guard_noisy))
    rows, bad = [], 0

    class Twin(CoProcPolicy):
        """Same host logic as the simulator's co-processor policy, but every command also goes to the board."""
        def __init__(self, noisy, ep, crit):
            super().__init__(q, noisy, guard_noisy=guard_noisy, crit=crit)
            self.ep = ep
            model = self.hw
            twin = self

            class Both:
                def arrive(self, *a):
                    model.arrive(*a); board.arrive(*a)

                def remove(self, s):
                    model.remove(s); board.remove(s)

                def run(self, s, ticks):
                    model.run(s, ticks); board.run(s, ticks)

                def decide(self, t, cur, noisy):
                    exp_slot, exp_status, info = model.decide(t, cur, noisy)
                    slot, status, cyc = board.decide(t, cur, noisy)
                    ok = (slot == exp_slot) and (status == exp_status)
                    rows.append(dict(episode=twin.ep, t=t, n_pending=info.get("n", 0),
                                     fpga_slot=-1 if slot is None else slot,
                                     expected_slot=-1 if exp_slot is None else exp_slot,
                                     status=status, cycles=cyc, match=int(ok)))
                    return exp_slot, exp_status, info
            self.hw = Both()

    for ep in range(episodes):
        regime = "safe" if ep % 2 == 0 else "noisy"
        inst = make_instance_x(5_000_000 + ep, regime, load, crit_frac=crit_frac)
        board.clear()
        simulate(inst, Twin(regime == "noisy", ep, inst.get("crit")), delta=DELTA, latency=LATENCY)
        print("episode %d (%s): %d decisions so far" % (ep, regime, len(rows)))
    bad = sum(1 - r["match"] for r in rows)
    save(rows, out_csv)
    return rows, bad


def save(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(rows, bad):
    import statistics as st
    print("decisions: %d   mismatches: %d" % (len(rows), bad))
    for g, name in ((1, "EDF guard"), (0, "scorer"), (2, "critical")):
        c = [r["cycles"] for r in rows if r["status"] == g and r["fpga_slot"] >= 0]
        if c:
            print("%-9s: %6d decisions, cycles min %d  median %d  max %d  (%.2f us max at 100 MHz)"
                  % (name, len(c), min(c), st.median(c), max(c), max(c) / 100.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=115200)
    sub = ap.add_subparsers(dest="mode", required=True)
    v = sub.add_parser("vectors")
    v.add_argument("file")
    lv = sub.add_parser("live")
    lv.add_argument("--model", required=True)
    lv.add_argument("--episodes", type=int, default=20)
    lv.add_argument("--load", type=float, default=1.6)
    lv.add_argument("--guard-noisy", type=int, default=0,
                    help="1 = keep the EDF guard on when budgets are estimates (the final model uses 0)")
    lv.add_argument("--crit-frac", type=float, default=0.0,
                    help="share of jobs marked critical (mixed criticality), e.g. 0.2")
    ap.add_argument("--out", default="fpga_decisions.csv")
    args = ap.parse_args()

    board = Board(args.port, args.baud)
    if not board.ping():
        sys.exit("no PING answer: check the COM port, that the bitstream is loaded, and the baud rate")
    print("board answered PING")
    t0 = time.time()
    if args.mode == "vectors":
        rows, bad = mode_vectors(board, args.file, args.out)
    else:
        rows, bad = mode_live(board, args.model, args.episodes, args.load, args.out, bool(args.guard_noisy),
                              args.crit_frac)
    summary(rows, bad)
    print("took %.0f s; rows saved to %s" % (time.time() - t0, args.out))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
