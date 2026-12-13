# TITAN: guarded learned scheduling with a bit-exact FPGA co-processor

TITAN schedules jobs that have deadlines and values on a single preemptive processor. It follows
earliest deadline first (EDF) whenever an exact check over the deadline queue shows that every
pending deadline can still be met, and lets a small learned scorer pick the next job only when that
check fails. The scorer is a Deep Sets network with 752 parameters and 8-bit integer arithmetic, and
a SystemVerilog co-processor for the Nexys A7-100T (Artix-7) reproduces its decisions bit for bit.

The first version of TITAN (a transformer scheduler trained with supervised and reinforcement
learning) is kept in [`legacy/`](legacy/).

## Results

Value earned as a fraction of the clairvoyant optimum (exact MILP), on 400 held-out synthetic
workloads (four load levels, safe and noisy execution-time budgets):

| Policy | Mean |
| --- | --- |
| EDF | 0.594 |
| Imitation only (clairvoyant teacher) | 0.819 |
| RED (EDF + rejection by value density) | 0.833 |
| HVDF (highest value density first) | 0.867 |
| Linear priority rule, tuned the same way | 0.892 |
| **TITAN (int8 network)** | **0.903** |

- TITAN is 3.6 points ahead of HVDF (95% CI 3.2 to 4.0) and 1.1 points ahead of the tuned linear
  rule (95% CI 0.8 to 1.4), in paired Wilcoxon tests with Holm correction. It is also significantly
  ahead of the best hand-written rule in each of the 8 load and budget settings.
- Proposition 1 (`paper/proposition1.md`): on budget-feasible inputs the guarded scheduler makes
  exactly EDF's decisions, so the network is never consulted there.

Hardware:

- The RTL matches the Python int8 model on every decision checked: about 1.2 million decisions in
  the Verilator replay, and 3,737 + 3,637 decisions in Vivado's simulator (xsim 2019.1).
- A decision takes n + 2 clock cycles when the EDF check passes and 2n + 31 when the scorer decides
  (n = pending jobs, at most 32). The longest decision in the tests took 71 cycles, 1.42 µs at 50 MHz.
- The 50 MHz build meets timing on the xc7a100t (WNS +0.220 ns) and uses 27,977 LUTs (44.1%),
  13,820 flip-flops (10.9%), 16 DSPs and 5.5 BRAM tiles, at 0.262 W in total. The 100 MHz build does
  not meet timing yet (WNS -7.088 ns). The Vivado reports are in `results/fpga/`.
- So far the hardware results come from RTL simulation and post-route analysis. The on-board test
  with `fpga/host.py` is the next step.

Other experiments:

- **Fast simulator:** `sim/titan_sim/fastsim.c` is a C version of the simulator, the guard and the
  scorers. It matched the Python simulator in all 680 runs compared and is 20 to 70 times faster per episode.
- **Unseen job mixes:** on 13 workload families not used in training, TITAN beats HVDF on 12
  (`sim/scripts/robustness.py`).
- **Overrun-aware input:** a fifth per-job input (how far a job is past its budget) gave no gain,
  so it is not used.
- **Mixed criticality:** critical jobs always run first in deadline order and the network schedules
  the rest. Proposition 2 (`paper/proposition2.md`): critical jobs are scheduled exactly as EDF would
  schedule them alone, whatever the network does (`sim/scripts/mixed_crit.py`).
- **Network size:** H = 4, 8, 16 and 32 hidden units. Eight is enough; four falls to the level of the
  linear rule. The RTL takes H as a parameter and every size replays bit-exact
  (`sim/scripts/extra_training.py`).
- **What the network learned:** disagreements with the linear rule, counterfactual replays and
  effective weights (`sim/scripts/interpret.py`).

## Folder layout

```
sim/       Python: workload generator, simulator, exact optimum (MILP), teachers, training, int8 model
  titan_sim/   the package (fastsim.c is compiled on first use, so a C compiler is needed)
  tests/       unit tests (pytest)
  scripts/     pipeline.py (every training step, in order), make_vectors.py, opt_table.py,
               check_fastsim.py, robustness.py, mixed_crit.py, extra_training.py, interpret.py
  out/         trained models (model_int.json is the int8 model loaded into the FPGA) and optimum tables
rtl/       SystemVerilog co-processor: deadline queue, EDF guard, int8 scorer, UART bridge, top level
tb/        cocotb + Icarus tests, Verilator C++ replay, Vivado xsim testbench, test vectors
fpga/      Vivado build and program scripts, Nexys A7-100T constraints, PC-side UART test (host.py)
paper/     statements and proofs of Propositions 1 and 2
results/   CSV data behind the tables and figures, figures/, and the Vivado reports in fpga/
legacy/    the first version of TITAN
```

## Running it

### Python

```
pip install -r requirements.txt
cd sim
python -m pytest -q tests          # optimum vs brute force, EDF check, Proposition 1, gradients
# the step order and run times are in the docstring at the top of scripts/pipeline.py
```

### RTL simulation (Linux or WSL2 Ubuntu)

```
sudo apt install iverilog verilator build-essential
cd tb && make && make -f Makefile.top                      # core replay + full design over UART
cd tb && make VECTORS=$PWD/vec_mc/vectors.txt             # core replay with 20% critical jobs
cd tb/verilator && ./build.sh && ./obj_dir/Vsched_core ../vec_trained/vectors.txt
./replay_big.sh ../../sim/out/model_int.json 540           # about 1,000,000 decisions
./replay_big.sh ../../sim/out/model_int.json 120 0.2       # about 216,000 decisions, 20% critical jobs
./build.sh 8                                               # other sizes: obj_dir_h8/Vsched_core (4, 8, 32)
```

cocotb 2.x supports Verilator 5.036 or newer only, so the cocotb tests use Icarus. The Verilator test
is a plain C++ testbench and works with older Verilator (5.020 tested).

### Vivado simulator (Windows)

Open a command prompt, run Vivado's `settings64.bat`, then run `tb\xsim\run_xsim.bat` (trained model,
3,737 decisions) or `tb\xsim\run_xsim.bat ..\vec_mc\vectors.txt` (20% critical jobs). On Linux, use
`tb/xsim/run_xsim.sh`.

### FPGA (Nexys A7-100T, Vivado 2019.1)

```
cd fpga
vivado -mode batch -source build_50mhz.tcl    # 50 MHz bitstream + reports in fpga/out50/ (meets timing)
vivado -mode batch -source program_50mhz.tcl  # load it over USB (needs the board)
vivado -mode batch -source build.tcl          # 100 MHz build: does not meet timing yet
vivado -mode batch -source synth_sizes.tcl    # H = 4, 8, 16: resources, timing and power
python host.py --port COM5 vectors ../tb/vec_trained/vectors.txt                 # recorded check
python host.py --port COM5 vectors ../tb/vec_mc/vectors.txt                      # with critical jobs
python host.py --port COM5 live --model ../sim/out/model_int.json --episodes 20   # live episodes
python host.py --port COM5 live --model ../sim/out/model_int.json --episodes 20 --crit-frac 0.2
```

Pins: clock E3, reset button C12, UART C4 (in) / D4 (out), LEDs H17 K15 J13 N14. LED0 blinks while
the design runs; LED1 and LED2 show whether the last answer came from the guard or the scorer.
The UART link runs at 115,200 baud and is only a test harness. A critical job is marked by bit 7 of
the ARRIVE slot byte, bit 2 of the DECIDE status byte reports "critical job first", and opcode 0x08
writes weight addresses above 255 (only the H = 32 build needs it).

## Paper

A paper describing this work is in preparation.

## License

MIT. See [LICENSE](LICENSE).
