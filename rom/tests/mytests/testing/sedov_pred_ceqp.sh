#!/bin/bash
# Predictive Sedov validation runs for CEQP (V1-V4 of CEQP_pred.md).
# By default trains at -bef 0.9 and 1.1, tests at -bef 1.0 and 1.2
# (interpolation and extrapolation; V4).
# Paper settings (mesh, refinement, orders, cfl); short horizon default.
# The paper's long-horizon run is predictive/sedov_ceqp.sh.
# Run from code/new/rom, naming the log after OUT, e.g.
#   tests/mytests/testing/sedov_pred_ceqp.sh \
#     > tests/mytests/testing/sedov_v4_ceqp.out 2>&1
#
# The settings below can be overridden from the environment.
# Validation runs of CEQP_pred.md (use a new OUT for each):
#   V1: ROSTYPE=load TRAIN=1.0 TEST=1.0 TF=0.3 OUT=sedov_v1_ceqp
#       (= the reproductive run; compare with reproductive/*.out)
#   V2: ROSTYPE=interpolate TRAIN=1.0 TEST=1.0 TF=0.3 OUT=sedov_v2_ceqp
#       (must match V1)
#   V3: TEST=0.9 OUT=sedov_v3_ceqp
#   V4: the defaults (OUT=sedov_v4_ceqp), then on 2 ranks
#       NP=2 OUT=sedov_v4r2_ceqp
#   Rule independence: PREPBEF=1.1 OUT=sedov_v4p_ceqp
#       (the rule and all results must match V4)

set -e

# Time horizon (the paper uses 0.3).
TF=${TF:-0.02}
# Training -bef values, one offline run each (-rpar 0, 1, ...).
TRAIN=${TRAIN:-"0.9 1.1"}
# Testing -bef values, run one after another.
TEST=${TEST:-"1.0 1.2"}
# -bef value passed to prep, which must not depend on it.
PREPBEF=${PREPBEF:-0.9}
# Offset type: interpolate (predictive), or load (one training run).
ROSTYPE=${ROSTYPE:-interpolate}
OUT=${OUT:-sedov_v4_ceqp}
# Ranks for all stages but online (always 1).
NP=${NP:-1}

P="-p 1 -m data/cube01_hex.mesh -rs 2 -ok 2 -ot 1 -pt 211 -cfl 0.5"
P="$P -s 7 -tf $TF -vs 1000"
RUN="srun"
TYPE="eqp_energy"
# Snapshot capacity of each offline run.
# About 2x the expected count (2 snapshots per time step).
SDIM=2000
# The merge takes NWINSAMP+1 new snapshots per window.
NWINSAMP=9

OS_OFF="-romos -rostype $ROSTYPE"  # offline and merge
OS_ON="-no-romoffset -rostype $ROSTYPE"  # online prep / online hr / restore

# Guard: load has no per-parameter offsets, so one testing value.
if [ "$ROSTYPE" = load ] && [ $(echo $TEST | wc -w) -ne 1 ]; then
  echo "ERROR: ROSTYPE=load takes a single TEST value" >&2
  exit 1
fi

# Guard: files left by an earlier run would mix with this one.
if [ -d run/$OUT ]; then
  echo "ERROR: run/$OUT exists; remove it or set a new OUT" >&2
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

# 3. Prep (parallel), once: bases, quadrature rule, sample mesh.
# They do not depend on the testing parameter.
$RUN -n $NP laghos -o $OUT $P -bef $PREPBEF -online -romhrprep \
     -romsns $OS_ON -no-romgs -nwin $NWIN -hrsamptype $TYPE \
     -lqnnls -maxnnls 500

# 4-6. Per testing parameter: ground truth, projection of the initial
# condition, online, restore.
for BEF in $TEST; do
  echo "Testing parameter: $BEF"
  # Each testing parameter keeps its solution and ROMsol files in
  # run/$OUT/bef<value> (-pardir).
  # load reads the merge's offsets from run/$OUT itself, so no -pardir.
  PD=""
  if [ "$ROSTYPE" != load ]; then PD="-pardir bef$BEF"; fi

  # Ground truth: FOM run at the testing parameter, for -soldiff.
  # Its solution files are per rank, so it uses the restore N.
  $RUN -n $NP laghos -o $OUT $PD $P -bef $BEF -writesol \
       -visit --visitfilename truth_$BEF

  # Projection of the initial condition on the window 0 basis.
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
