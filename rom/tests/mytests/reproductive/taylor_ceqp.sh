#!/bin/bash
# Reproductive Taylor-Green run for CEQP.
# Old-job settings (mesh, refinement, orders, cfl, time horizon).
# The 3D problem has no energy source term, so total energy is conserved.
# Run from code/new/rom, e.g.
#   tests/mytests/reproductive/taylor_ceqp.sh \
#     > tests/mytests/reproductive/taylor_ceqp.out 2>&1

set -e

P="-p 0 -m data/cube01_hex.mesh -rs 2 -ok 2 -ot 1 -cfl 0.15"
P="$P -s 7 -tf 0.25 -vs 1000"
RUN="srun"
TYPE="eqp_energy"
OUT="taylor_ceqp"
# Ranks for stages 1, 2, 3, 5 (stage 4 is always 1).
NP=1
# Snapshot capacity of the offline stage.
# About 2x the expected count (2 snapshots per time step).
SDIM=2500
# The merge takes NWINSAMP+1 new snapshots per window.
# NWINSAMP=9 matches the old jobs' 10 samples (5 steps) per window.
NWINSAMP=9

OS_OFF="-romos -rostype load"  # offline and merge
OS_ON="-no-romoffset -rostype load"  # online prep / online hr / restore

# 1. Offline
$RUN -n $NP laghos -o $OUT $P -offline -romsns $OS_OFF \
     -rpar 0 -sample-stages -sdim $SDIM -writesol \
     -visit --visitfilename fom

# 2. Merge
$RUN -n $NP ./merge -o $OUT -nset 1 -romsns $OS_OFF -eqp \
     -nwinsamp $NWINSAMP -ef 0.9999

# Number of windows produced by the merge (one twp line per window).
NWIN=$(wc -l < run/$OUT/twp.csv | tr -d ' ')
echo "Windows: $NWIN"
# Guard: an empty or zero -nwin would fail confusingly later.
if [ -z "$NWIN" ] || [ "$NWIN" -lt 1 ]; then
  echo "ERROR: run/$OUT/twp.csv missing or empty; no windows" >&2
  exit 1
fi

# 3. Online prep (parallel)
$RUN -n $NP laghos -o $OUT $P -online -romhrprep -romsns \
     $OS_ON -no-romgs -nwin $NWIN -hrsamptype $TYPE -lqnnls -maxnnls 500

# 4. Online: always -n 1.
# The sample mesh lives on rank 0 and -n>1 deadlocks in readSP.
$RUN -n 1 laghos -o $OUT $P -online -romhr -romsns \
     $OS_ON -no-romgs -nwin $NWIN -hrsamptype $TYPE -lqnnls

# 5. Restore
$RUN -n $NP laghos -o $OUT $P -restore -soldiff -romsns \
     $OS_ON -nwin $NWIN -hrsamptype $TYPE -visit --visitfilename rom
