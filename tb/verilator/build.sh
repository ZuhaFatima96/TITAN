#!/bin/sh
# Build the fast C++ replay testbench (needs Verilator 5.x and a C++ compiler).
#   ./build.sh        -> obj_dir/Vsched_core        (H = 16, the trained design)
#   ./build.sh 32     -> obj_dir_h32/Vsched_core    (other network sizes: 4, 8, 32)
set -e
cd "$(dirname "$0")"
H=${1:-16}
DIR=obj_dir
[ "$H" = 16 ] || DIR=obj_dir_h$H
verilator --cc --exe --build -j 2 -O3 -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC -GH=$H --Mdir $DIR --top-module sched_core \
  ../../rtl/deadline_queue.sv ../../rtl/sched_core.sv tb_core.cpp -o Vsched_core > build_h$H.log 2>&1 || { tail -30 build_h$H.log; exit 1; }
echo "built $DIR/Vsched_core (H=$H)"
