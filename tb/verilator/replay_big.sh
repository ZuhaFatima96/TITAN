#!/bin/sh
# Large bit-exactness check: about 1,000,000 decisions with the trained weights.
#   ./replay_big.sh ../../sim/out/model_int.json 540            (540 episodes per regime and load = 4,320 episodes)
#   ./replay_big.sh ../../sim/out/model_int.json 120 0.2        (20% critical jobs)
# Writes the vectors to /tmp and deletes them afterwards; keeps cycles.csv next to them.
set -e
cd "$(dirname "$0")"
MODEL=${1:-../../sim/out/model_int.json}
PER=${2:-540}
CRIT=${3:-0}
OUT=/tmp/titan_vec_big_$CRIT
[ -x obj_dir/Vsched_core ] || ./build.sh
python3 ../../sim/scripts/make_vectors.py "$MODEL" $OUT "$PER" 0.8,1.2,1.6,2.0 0 $CRIT
./obj_dir/Vsched_core $OUT/vectors.txt $OUT/cycles.csv
rm -f $OUT/vectors.txt
