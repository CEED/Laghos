#!/bin/bash
# Repeat the online stage (stage 4) of a finished reproductive run to
# measure the ROM time loop, and report the speedup of each repeat and
# their median.
# Run from code/new/rom after the full pipeline script, e.g.
#   tests/mytests/reproductive/timing.sh sedov ceqp 5
# Usage: timing.sh <problem> <beqp|ceqp> [nrep] [fom_out]
#   nrep     number of repeats (default 5)
#   fom_out  pipeline output with the offline stage
#            (default tests/mytests/reproductive/<problem>_<method>.out)
# Stage 4 output goes to <problem>_<method>_timing.out next to this
# script, followed by the timing table.
# Each repeat deletes run/<OUT>/ROMsol/romS_* except romS_0, since the
# online stage refuses to overwrite them.
# The repeats reproduce the same romS files, so stage 5 stays valid.

set -e

DIR=$(dirname "$0")
PROB=$1; METH=$2; NREP=${3:-5}
SCRIPT="$DIR/${PROB}_${METH}.sh"
if [ ! -f "$SCRIPT" ]; then
  echo "Usage: timing.sh <problem> <beqp|ceqp> [nrep] [fom_out]" >&2
  exit 1
fi

# Problem settings (P, RUN, TYPE, OUT, OS_ON) from the pipeline script.
eval "$(grep -E '^(P|RUN|TYPE|OUT|OS_ON)=' "$SCRIPT")"

FOMOUT=${4:-$DIR/$OUT.out}
LOG="$DIR/${OUT}_timing.out"

# FOM time loop of the offline stage (sampling time excluded).
TFOM=$(awk '/^Options used:/ { s = "" } /^   --offline$/ { s = "off" }
  /^Elapsed time for time loop: / { if (s == "off") { print $6; exit } }
  ' "$FOMOUT")
if [ -z "$TFOM" ]; then
  echo "ERROR: no offline time loop found in $FOMOUT" >&2
  exit 1
fi

NWIN=$(wc -l < run/$OUT/twp.csv | tr -d ' ')
if [ ! -f run/$OUT/ROMsol/romS_0 ]; then
  echo "ERROR: run/$OUT/ROMsol/romS_0 missing; run stage 3 first" >&2
  exit 1
fi

: > "$LOG"
for ((i = 1; i <= NREP; i++)); do
  echo "Timing repeat $i of $NREP" >> "$LOG"
  find run/$OUT/ROMsol -name 'romS_*' ! -name 'romS_0' -delete

  # 4. Online: always -n 1.
  $RUN -n 1 laghos -o $OUT $P -online -romhr -romsns \
       $OS_ON -no-romgs -nwin $NWIN -hrsamptype $TYPE -lqnnls >> "$LOG" 2>&1
done

# One time loop line per repeat; speedup = T_FOM / T_ROM.
awk -v tfom="$TFOM" -v run="$OUT" '
/^Elapsed time for time loop: / { t[++n] = $6 }
END {
  printf "Run %s, T_FOM = %.4e s\n", run, tfom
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
' "$LOG" | tee -a "$LOG"
