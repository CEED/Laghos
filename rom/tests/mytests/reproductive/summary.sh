#!/bin/bash
# Summarize the reproductive BEQP/CEQP runs as the rows of the paper's
# results table, one column per problem (R1-R4).
# Each script's stdout is expected in <problem>_<beqp|ceqp>.out here.
# Usage: summary.sh [file.out ...]  (default: all such .out files here)
#
# Rows (suffix B = BEQP, C = CEQP):
#   t_f        final time
#   e_sigma    POD energy ratio (merge)
#   N_s        new snapshots per window (merge, last window excluded)
#   N_w        number of time windows
#   eps_x/v/e  restore relative errors of position, velocity, energy
#   dE         |relative energy difference| of the restored ROM solution
#   J^/J       NNLS nonzeros averaged over windows (rounded) / full rule
#   S          FOM time loop (offline) / ROM time loop (online romhr)
# Shared rows print "B|C" when the two runs disagree.
# Auxiliary rows follow the table rows for checking.

DIR=$(dirname "$0")
if [ $# -gt 0 ]; then
  FILES="$@"
else
  FILES=$(ls "$DIR"/*_beqp.out "$DIR"/*_ceqp.out 2>/dev/null)
fi
if [ -z "$FILES" ]; then
  echo "No .out files found" >&2
  exit 1
fi

awk '
# Every laghos or merge run starts with an options block.
/^Options used:/ { stage = ""; hr = 0; prep = 0; blk_tf = ""; blk_ef = "" }
/^   --numsets /       { stage = "merge" }
/^   --t-final /       { blk_tf = $2 }
/^   --rom-ef /        { blk_ef = $2 }
/^   --numwindowsamples / { blk_ns = $2 }
/^   --outputfilename / {
  run = $2
  if (stage == "merge") { ef[run] = blk_ef; nsf[run] = blk_ns }
}
/^   --offline$/    { stage = "offline"; tf[run] = blk_tf }
/^   --online$/     { stage = "online" }
/^   --restore$/    { stage = "restore" }
/^   --romhr$/      { hr = 1 }
/^   --romhrprep$/  { prep = 1 }
/^Windows: /        { nw[run] = $2 }
# New snapshots per window, from the first X read of each window.
# Columns a to b span the overlap snapshot plus the new ones.
/^Loading snapshots for X in basis window / {
  if (stage == "merge") { win = $NF; needx = 1 }
}
/ columns read\. Columns / {
  if (needx) {
    ns[run, win] = $NF - $(NF - 2); needx = 0
    if (win + 1 > nwm[run]) nwm[run] = win + 1
  }
}
# NNLS rules, hyper-reduction prep stage only.
/^Energy-conserving NNLS using / { kind = "C" }
/^NNLS using .* for equation E 0 / { kind = "V" }
/^NNLS using .* for equation E 1 / { kind = "E" }
/^NNLS solver: m = / {
  if (stage == "online" && prep) {
    split($0, a, "n = "); split(a[2], b, ",")
    jfull[run, kind] = b[1]
    if ($0 !~ /: converged$/) nbad[run]++
  }
}
/^Global number of nonzeros in NNLS solution: / {
  if (stage == "online" && prep) {
    jsum[run, kind] += $NF; jcnt[run, kind]++
  }
}
/relative residual norm for NNLS solution/ {
  if (stage == "online" && prep && (res[run] == "" || $NF + 0 > res[run] + 0))
    res[run] = $NF
}
/^Elapsed time for time loop: / {
  if (stage == "offline") tfom[run] = $6
  else if (stage == "online" && hr) trom[run] = $6
}
/^Rel\. energy diff: / {
  if (stage == "online" && hr) onl[run] = $4
  else if (stage == "restore") de[run] = $4
}
/Sol_Position Rel\. DIFF norm / { ex[run] = $NF }
/Sol_Velocity Rel\. DIFF norm / { ev[run] = $NF }
/Sol_Energy Rel\. DIFF norm /   { ee[run] = $NF }

function sci(x) { return (x == "") ? "-" : sprintf("%.2e", x) }
function absci(x) {
  return (x == "") ? "-" : sprintf("%.2e", (x < 0) ? -x : x)
}
function ratio(r, k) {
  if (jcnt[r, k] == 0) return "-"
  return sprintf("%d/%d", int(jsum[r, k] / jcnt[r, k] + 0.5), jfull[r, k])
}
function speedup(r) {
  if (tfom[r] == "" || trom[r] == "" || trom[r] == 0) return "-"
  return sprintf("%.2f", tfom[r] / trom[r])
}
# Min-max of new snapshots per window, last window excluded.
function nsamp(r,   w, lo, hi) {
  lo = ""; hi = ""
  for (w = 0; w < nwm[r] - 1; w++) {
    if (lo == "" || ns[r, w] < lo) lo = ns[r, w]
    if (hi == "" || ns[r, w] > hi) hi = ns[r, w]
  }
  if (lo == "") return "-"
  return (lo == hi) ? lo : lo "-" hi
}
function both(b, c) {
  if (b == "") b = "-"
  if (c == "") c = "-"
  return (b == c) ? b : b "|" c
}
function row(label, v1, v2, v3, v4) {
  printf "%-14s %13s %13s %13s %13s\n", label, v1, v2, v3, v4
}
END {
  np = split("sedov gresho triple taylor", P, " ")
  for (i = 1; i <= np; i++) { B[i] = P[i] "_beqp"; C[i] = P[i] "_ceqp" }
  row("Run", "R1", "R2", "R3", "R4")
  row("Problem", "Sedov", "Gresho", "Triple point", "Taylor-Green")
  for (i = 1; i <= np; i++) {
    v[1, i] = both(tf[B[i]], tf[C[i]])
    v[2, i] = both(ef[B[i]], ef[C[i]])
    v[3, i] = both(nsamp(B[i]), nsamp(C[i]))
    v[4, i] = both(nw[B[i]], nw[C[i]])
  }
  row("t_f", v[1,1], v[1,2], v[1,3], v[1,4])
  row("e_sigma", v[2,1], v[2,2], v[2,3], v[2,4])
  row("N_s", v[3,1], v[3,2], v[3,3], v[3,4])
  row("N_w", v[4,1], v[4,2], v[4,3], v[4,4])
  print ""
  row("eps_x,B", sci(ex[B[1]]), sci(ex[B[2]]), sci(ex[B[3]]), sci(ex[B[4]]))
  row("eps_v,B", sci(ev[B[1]]), sci(ev[B[2]]), sci(ev[B[3]]), sci(ev[B[4]]))
  row("eps_e,B", sci(ee[B[1]]), sci(ee[B[2]]), sci(ee[B[3]]), sci(ee[B[4]]))
  row("dE_B", absci(de[B[1]]), absci(de[B[2]]), absci(de[B[3]]),
    absci(de[B[4]]))
  row("Jv^/Jv", ratio(B[1], "V"), ratio(B[2], "V"), ratio(B[3], "V"),
    ratio(B[4], "V"))
  row("Je^/Je", ratio(B[1], "E"), ratio(B[2], "E"), ratio(B[3], "E"),
    ratio(B[4], "E"))
  row("S_B", speedup(B[1]), speedup(B[2]), speedup(B[3]), speedup(B[4]))
  print ""
  row("eps_x,C", sci(ex[C[1]]), sci(ex[C[2]]), sci(ex[C[3]]), sci(ex[C[4]]))
  row("eps_v,C", sci(ev[C[1]]), sci(ev[C[2]]), sci(ev[C[3]]), sci(ev[C[4]]))
  row("eps_e,C", sci(ee[C[1]]), sci(ee[C[2]]), sci(ee[C[3]]), sci(ee[C[4]]))
  row("dE_C", absci(de[C[1]]), absci(de[C[2]]), absci(de[C[3]]),
    absci(de[C[4]]))
  row("J^/J", ratio(C[1], "C"), ratio(C[2], "C"), ratio(C[3], "C"),
    ratio(C[4], "C"))
  row("S_C", speedup(C[1]), speedup(C[2]), speedup(C[3]), speedup(C[4]))
  print ""
  print "Auxiliary"
  for (i = 1; i <= np; i++) {
    w[1, i] = both(nsf[B[i]], nsf[C[i]])
    w[2, i] = sci(tfom[B[i]]); w[3, i] = sci(tfom[C[i]])
    w[4, i] = sci(trom[B[i]]); w[5, i] = sci(trom[C[i]])
    w[6, i] = sci(onl[C[i]])
    w[7, i] = sci(res[B[i]]); w[8, i] = sci(res[C[i]])
    w[9, i] = both(nbad[B[i]] + 0, nbad[C[i]] + 0)
  }
  row("-nwinsamp", w[1,1], w[1,2], w[1,3], w[1,4])
  row("T_FOM,B [s]", w[2,1], w[2,2], w[2,3], w[2,4])
  row("T_FOM,C [s]", w[3,1], w[3,2], w[3,3], w[3,4])
  row("T_ROM,B [s]", w[4,1], w[4,2], w[4,3], w[4,4])
  row("T_ROM,C [s]", w[5,1], w[5,2], w[5,3], w[5,4])
  row("online dE_C", w[6,1], w[6,2], w[6,3], w[6,4])
  row("NNLS res,B", w[7,1], w[7,2], w[7,3], w[7,4])
  row("NNLS res,C", w[8,1], w[8,2], w[8,3], w[8,4])
  row("NNLS unconv.", w[9,1], w[9,2], w[9,3], w[9,4])
}
' $FILES
