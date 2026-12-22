#!/bin/bash
# Predictive Sedov production run for BEQP (paper results).
# Trains at -bef 0.9 and 1.1, tests at -bef 1.0 and 1.2
# (interpolation and extrapolation; see CEQP_pred.md).
# Paper settings (mesh, refinement, orders, cfl, time horizon).
# The pipeline is that of the validation script
# testing/sedov_pred_beqp.sh.
# Run from code/new/rom, e.g.
#   tests/mytests/predictive/sedov_beqp.sh \
#     > tests/mytests/predictive/sedov_beqp.out 2>&1

set -e

P="-p 1 -m data/cube01_hex.mesh -rs 2 -ok 2 -ot 1 -pt 211 -cfl 0.5"
P="$P -s 7 -tf 0.3 -vs 1000"
RUN="srun"
TYPE="eqp"
OUT="sedov_pred_beqp"
# Training -bef values, one offline run each (-rpar 0, 1, ...).
TRAIN="0.9 1.1"
# Testing -bef values, run one after another.
TEST="1.0 1.2"
# Ranks for all stages but online (always 1).
NP=1
# Snapshot capacity of each offline run.
# About 2x the expected count (2 snapshots per time step).
SDIM=2000
# The merge takes NWINSAMP+1 new snapshots per window.
# NWINSAMP=9 matches the old jobs' 10 samples (5 steps) per window.
NWINSAMP=9

OS_OFF="-romos -rostype interpolate"  # offline and merge
OS_ON="-romos -rostype interpolate"   # online prep / hr / restore

# Guard: files left by an earlier run would mix with this one.
if [ -d run/$OUT ]; then
  echo "ERROR: run/$OUT exists; remove it to rerun" >&2
  exit 1
fi

# 1. Offline: one FOM run per training parameter.
NSET=0
for BEF in $TRAIN; do
  $RUN -n $NP laghos -o $OUT $P -bef $BEF -offline -romsns $OS_OFF \
       -rpar $NSET -sample-stages -sdim $SDIM \
       -visit --visitfilename fom$NSET
  NSET=$((NSET + 1))
done
echo "Training parameters: $NSET"

# 2. Merge
$RUN -n $NP ./merge -o $OUT -nset $NSET -romsns $OS_OFF -eqp \
     -nwinsamp $NWINSAMP -ef 0.9999

# Number of windows produced by the merge (one twp line per window).
NWIN=$(wc -l < run/$OUT/twp.csv | tr -d ' ')
echo "Windows: $NWIN"
# Guard: an empty or zero -nwin would fail confusingly later.
if [ -z "$NWIN" ] || [ "$NWIN" -lt 1 ]; then
  echo "ERROR: run/$OUT/twp.csv missing or empty; no windows" >&2
  exit 1
fi

# 3. Prep (parallel), once: quadrature rules, sample mesh, and the data
# derived from each training parameter's offsets.
# They do not depend on the testing parameter, so no -bef.
$RUN -n $NP laghos -o $OUT $P -online -romhrprep \
     -romsns $OS_ON -no-romgs -nwin $NWIN -hrsamptype $TYPE \
     -lqnnls -maxnnls 500

# 4-6. Per testing parameter: ground truth, projection of the initial
# condition and combination of the offsets, online, restore.
for BEF in $TEST; do
  echo "Testing parameter: $BEF"
  # Each testing parameter keeps its solution, offset and ROMsol files
  # in run/$OUT/bef<value> (-pardir).
  PD="-pardir bef$BEF"

  # Ground truth: FOM run at the testing parameter, for -soldiff.
  # Its solution files are per rank, so it uses the restore N.
  $RUN -n $NP laghos -o $OUT $PD $P -bef $BEF -writesol \
       -visit --visitfilename truth_$BEF

  # Projection of the initial condition on the window 0 basis, and
  # combination of the training offsets.
  $RUN -n $NP laghos -o $OUT $PD $P -bef $BEF -online -romhrproj \
       -romsns $OS_ON -no-romgs -nwin $NWIN -hrsamptype $TYPE

  # Online: always -n 1.
  # The sample mesh lives on rank 0 and -n>1 deadlocks in readSP.
  $RUN -n 1 laghos -o $OUT $PD $P -bef $BEF -online -romhr \
       -romsns $OS_ON -no-romgs -nwin $NWIN -hrsamptype $TYPE -lqnnls

  # Restore
  $RUN -n $NP laghos -o $OUT $PD $P -bef $BEF -restore -soldiff \
       -romsns $OS_ON -nwin $NWIN -hrsamptype $TYPE \
       -visit --visitfilename rom_$BEF
done
