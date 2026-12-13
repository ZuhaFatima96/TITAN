#!/bin/sh
# Run the RTL check in Vivado's simulator (needs Vivado's bin folder on PATH, e.g. source settings64.sh).
#   ./run_xsim.sh                       trained model, 3,737 decisions
#   ./run_xsim.sh ../vec_mc/vectors.txt 20% critical jobs
set -e
cd "$(dirname "$0")"
VEC=${1:-../vec_trained/vectors.txt}
xvlog -sv ../../rtl/deadline_queue.sv ../../rtl/sched_core.sv tb_sched_core.sv
xelab tb_sched_core -s tb_sim
xsim tb_sim -R -testplusarg VECTORS=$VEC
