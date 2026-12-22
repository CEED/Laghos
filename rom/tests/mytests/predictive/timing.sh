#!/bin/bash
# Repeat the online stage of a finished predictive run to measure the
# ROM time loop, and report the speedup of each repeat and their median,
# for each testing parameter.
# The speedup is relative to the FOM run at the same testing parameter.
# Run from code/new/rom after the full pipeline script, e.g.
#   tests/mytests/predictive/timing.sh sedov ceqp 5
# Usage: timing.sh <problem> <beqp|ceqp> [nrep] [fom_out]
#   nrep     number of repeats (default 5)
#   fom_out  pipeline output with the ground truth FOM runs
#            (default tests/mytests/predictive/<problem>_<method>.out)
# The online output goes to <problem>_<method>_timing.out next to this
# script, followed by the timing tables.
# Each repeat deletes run/<OUT>/bef<value>/ROMsol/romS_* except romS_0,
# since the online stage refuses to overwrite them.
# The repeats reproduce the same romS files, so restore stays valid.

set -e

DIR=$(dirname "$0")
PROB=$1; METH=$2; NREP=${3:-5}
SCRIPT="$DIR/${PROB}_${METH}.sh"
if [ ! -f "$SCRIPT" ]; then
  echo "Usage: timing.sh <problem> <beqp|ceqp> [nrep] [fom_out]" >&2
  exit 1
fi

# Problem settings from the pipeline script.
eval "$(grep -E '^(P|RUN|TYPE|OUT|TEST|OS_ON)=' "$SCRIPT")"

FOMOUT=${4:-$DIR/${PROB}_${METH}.out}
LOG="$DIR/${PROB}_${METH}_timing.out"

# FOM time loop of the ground truth run at testing parameter $1.
fom_time() {
  awk -v bef="$1" '/^Testing parameter: / { b = $3; s = "" }
    /^Options used:/ { s = "" } /^   --writesol$/ { s = "fom" }
    /^Elapsed time for time loop: / {
      if (b == bef && s == "fom") { print $6; exit } }
    ' "$FOMOUT"
}

# Check all inputs before deleting or running anything.
for BEF in $TEST; do
  if [ -z "$(fom_time $BEF)" ]; then
    echo "ERROR: no FOM time loop for -bef $BEF in $FOMOUT" >&2
    exit 1
  fi
  if [ ! -f run/$OUT/bef$BEF/ROMsol/romS_0 ]; then
    echo "ERROR: run/$OUT/bef$BEF/ROMsol/romS_0 missing;" \
         "run the pipeline script first" >&2
    exit 1
  fi
done
NWIN=$(wc -l < run/$OUT/twp.csv | tr -d ' ')

: > "$LOG"
for BEF in $TEST; do
  for ((i = 1; i <= NREP; i++)); do
    echo "Timing -bef $BEF, repeat $i of $NREP" >> "$LOG"
    find run/$OUT/bef$BEF/ROMsol -name 'romS_*' ! -name 'romS_0' -delete

    # Online: always -n 1.
    $RUN -n 1 laghos -o $OUT -pardir bef$BEF $P -bef $BEF -online -romhr \
         -romsns $OS_ON -no-romgs -nwin $NWIN -hrsamptype $TYPE \
         -lqnnls >> "$LOG" 2>&1
  done
done

# One time loop line per repeat; speedup = T_FOM / T_ROM.
for BEF in $TEST; do
  awk -v tfom="$(fom_time $BEF)" -v run="$OUT" -v bef="$BEF" -v nrep="$NREP" '
  /^Timing -bef / { b = $3; sub(/,$/, "", b) }
  /^Elapsed time for time loop: / { if (b == bef) t[++n] = $6 }
  END {
    if (n != nrep) {
      printf "ERROR: %d of %d time loops for -bef %s\n", n, nrep, bef
      exit 1
    }
    printf "Run %s, -bef %s, T_FOM = %.4e s\n", run, bef, tfom
    printf "%6s %12s %10s\n", "repeat", "T_ROM [s]", "S"
    for (i = 1; i <= n; i++) {
      s[i] = tfom / t[i]
      printf "%6d %12.4e %10.2f\n", i, t[i], s[i]
    }
    # Insertion sort, then median.
    for (i = 2; i <= n; i++) {
      v = s[i]
      for (j = i - 1; j >= 1 && s[j] > v; j--) s[j + 1] = s[j]
      s[j + 1] = v
    }
    med = (n % 2) ? s[(n + 1) / 2] : (s[n / 2] + s[n / 2 + 1]) / 2
    printf "Median S: %.2f (min %.2f, max %.2f)\n", med, s[1], s[n]
  }
  ' "$LOG"
done > "$LOG.tmp"
cat "$LOG.tmp" >> "$LOG"
cat "$LOG.tmp"
rm "$LOG.tmp"
