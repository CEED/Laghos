# CEQP: extension to predictive simulations

This document records the plan for extending CEQP (and the BEQP
baseline) from reproductive to predictive simulations.
A reproductive run tests the reduced model at the parameter values it
was trained on, while a predictive run tests it at unseen values.
It records the scope, the decisions taken, the code changes, and the
validation sequence.

## Scope and decisions

- **Target problem**: Sedov blast, parameterized by the blast energy
  factor `-bef`.
  Other problems and parameters (`-rhof`, `-af`) are future work, and
  no code is added for them now.
- **Training and testing values**: train at `-bef 0.9` and `-bef 1.1`
  (K = 2), test at `-bef 1.0` (interpolation) and `-bef 1.2`
  (extrapolation), in V4 and the production run.
  The value 1.0 matches the reproductive runs of Tables 1-2, so those
  predictive results can be placed directly beside them.
- **Offsets**: BEQP uses the interpolated offset of each time window
  (`-rostype interpolate`; see "Offset interpolation" below).
  CEQP absorbs the offsets of all K training parameters as extra
  basis columns (see "Offline CEQP rule").
  It first absorbed the interpolated offset only (option (a)); the
  parts of Steps 2-4 below that describe this are superseded.
- **NNLS snapshot fix (R3)** applies to both BEQP and CEQP, so both
  methods use the corrected code path in the comparison runs.

### Why the chosen training values suit Sedov

The Sedov initial condition is exactly linear in `-bef`: the initial
position is the mesh, the initial velocity is zero, and the initial
energy is the projected blast delta scaled by `-bef`.
Linear offset interpolation (below) therefore gives the exact test
initial condition in window 0, to round-off, at both 1.0 and 1.2.
Later windows use linear combinations of the training window-start
states, which are approximate, for both methods.

### Offset interpolation

`ROM_Basis::InterpolateOffsets` combines the training offsets of each
window with weights `w_p` that reproduce any data linear in `-bef`
exactly (linear moving least squares).
With K training values `b_p`, test value `b` and `r_p = 1/(b - b_p)`:

    w_p = r_p (K r_p - s1) / (K s0 - s1^2),
    s1 = sum_p r_p,  s0 = sum_p r_p^2.

At a training value, that parameter's own offset is used.
Only `-bef` may vary across the training and testing parameters; the
code aborts otherwise.

It replaces inverse distance weighting (IDW):

- Both have weights that sum to one, and return a training
  parameter's own offset at its value.
- IDW weights are positive, so IDW never extrapolates; the linear
  weights do, with some negative weights.
  At 1.2, IDW gives 1/4 and 3/4 (the 1.05 initial condition), and the
  linear weights are -1/2 and 3/2 (the 1.2 one).
- For K = 2 and a test value between the training values, the two
  agree to round-off (1/2 and 1/2 at 1.0).
- For K >= 3, IDW does not reproduce linear data even inside the
  training range; the linear weights do.

## Background: the predictive flow

There is no dedicated predictive mode; predictive runs use the
parametric flow with distinct training and testing parameters.

1. **Offline**, once per training parameter (`-rpar p -bef b_p`).
   Each run writes its own snapshots and its own offsets
   (`ROMoffset/param<p>_init{X,V,E}0`).
2. **Merge** (`-nset K`): one POD per time window over all K
   trajectories.
   It writes the per-parameter window offsets
   (`ROMoffset/param<p>_init{X,V,E}<w>`, w > 0) and the NNLS snapshot
   files (`mparam<p>_var*<w>_snapshot`).
3. **Prep, online, restore** at the test parameter.
   Prep builds the FOM operator at the test parameter, projects the
   test initial condition, and writes `ROMsol/romS_0`.
   Prep now runs once for both methods, and `-romhrproj` does the
   work of each test value (see "Offline CEQP rule" and "Offline BEQP
   rules").
4. **Ground truth**: a separate FOM run at the test parameter with
   `-writesol`.

What carries over to CEQP unchanged: every object the conservation
theorem relies on is built in prep from the bases (mass Gram-Schmidt
with the test-parameter mass matrix, the 1_E column, the combined V+E
NNLS rule, the cross-window projections and KE renormalization).
The online run stays offset-free, so the zero velocity offset holds by
construction, and conservation is expected to hold out of sample.
Accuracy depends on the training data, as for any reduced model.

## Guiding constraints

- Reproductive runs must not change: `-rostype load` with `-nset 1`
  must reproduce the current outputs.
  Every new behavior is gated on `-rostype interpolate`.
- Predictive flags:
  - Offline and merge: `-romos -rostype interpolate`.
  - Prep, online and restore: `-rostype interpolate` with `-romos`
    for BEQP and `-no-romoffset` for CEQP (offset-free, as now).
- One commit per step, in the existing "CEQP: ..." style.

## Code changes

### Step 1 (R3): per-parameter offsets in NNLS reconstruction

Applies to BEQP and CEQP.
Files: `laghos_eqp.cpp`, `laghos_rom.cpp`, `laghos_rom.hpp`.

Problem: the NNLS snapshots of training parameter p are deviations
from p's own window offset, but `SetStateFromTrueDOFs` adds back the
single loaded offset (the interpolated one for BEQP, the absorbed one
for CEQP) to every parameter's snapshots.
For K > 1 the NNLS is then trained on states that never occurred.
For K = 1 the result is exact, which is why no test has caught it.

Changes:

- New helper `ROM_Basis::ReadParamOffsets(paramID, window, ox, ov,
  oe)`, reading `basename/ROMoffset<bi>/param<p>_init{X,V,E}<w>`.
- `SetStateFromTrueDOFs` gains optional offset arguments, defaulting
  to the member offsets (unchanged behavior by default).
- In the snapshot loops of `SetupEQP_Force_Eq` (BEQP) and
  `SetupEQP_En_Force` (CEQP):
  - snapshot sets s >= 0, when an offset is added and the offset
    type is `interpolate`: read parameter s's offsets once per s and
    pass them in;
  - the extra t = 0 snapshot (s = -1): keeps the member offset (the
    interpolated one); later replaced by the K training initial
    states;
  - all other cases: unchanged.
- Guard: when offsets are added and `nsets > 1`, require
  `interpolate`, since the `load` and `initial` offset files carry no
  parameter index and are overwritten by the merge.

Estimated size: 60-80 lines.

### Step 2 (R1 + R4): absorb the interpolated offset in CEQP

Items 2 and 3 were later changed: see "Offline CEQP rule".

Files: `laghos_rom.cpp`, `laghos_rom.hpp`, `laghos_utils.cpp`.

1. Move the offset interpolation block of the `ROM_Basis` constructor
   into `ROM_Basis::InterpolateOffsets(input, window)`.
   It computes `initX/V/E` and writes them to
   `<test dir>/ROMoffset/init{X,V,E}<w>`.
   The existing BEQP branch calls it instead of the inline code, with
   identical behavior.
2. `LoadAbsorptionOffsets` takes `input` (as does `ReadSolutionBases`,
   which has a single caller):
   - `interpolate`, prep: call `InterpolateOffsets`;
   - `interpolate`, restore: read back the written `init<w>` files,
     as BEQP restore already does;
   - `load`: unchanged.
3. Widen the `absorbOffset` predicate to
   `saveLoadOffset || interpolateOffset`.
4. `VerifyOfflineParam`: the offline-on / online-off offset exception
   also applies to `interpolate`.

Unchanged because they depend only on the bases: the cross-window
projections, KE renormalization, the 1_E column, and the combined
NNLS rule.
The BEQP-only `BtInitDiff` branch is never entered by CEQP.

Estimated size: about 50 new lines; the rest is moved code.

### Step 3 (R2): drop dependent appended columns in mass Gram-Schmidt

Files: `laghos_rom.cpp`, `laghos_rom.hpp`.

- `MassGramSchmidt(var, basis, firstDroppable)`: columns from
  `firstDroppable` onward (the absorbed offsets) are dropped, with a
  printed message, when they are numerically dependent on the
  preceding columns (criterion below).
  Earlier columns (POD and 1_E) keep the hard abort.
- 1_E is not droppable: conservation requires it in the span.
  Dropping a nearly dependent 1_E would leave it in the span only to
  about `tol`, degrading conservation to that level, while keeping it
  puts it in the span to round-off.
- Returns the number of dropped columns; the caller subtracts it from
  `rdimx`, `rdimv` or `rdime`.
  The `rdim*_<w>` files written afterwards carry the final sizes to
  the online run.
- The decision uses global inner products, so it is rank-invariant.
- With option (a) on Sedov this is not expected to trigger (the zero
  window-0 velocity offset is already skipped by the existing guard).
  It is a safeguard, and the lowest-priority step.

Dependence criterion (decided): relative.
Let `n0` be the column's mass norm before orthogonalization and `n1`
after the two orthogonalization passes.

- Drop if `n0` is (numerically) zero, which subsumes the existing
  zero-velocity guard.
- Otherwise drop if `n1 / n0 < tol`, with `tol = 1e-10`.
- Print `n0`, `n1` and the ratio for every appended column.

Estimated size: about 40 lines.

### Step 4: predictive run scripts

Two script pairs, adapted from the reproductive scripts:

- `tests/mytests/testing/sedov_pred_<m>.sh`: the validation runs
  V1-V4 (below); short horizon by default.
  The existing short-horizon reproductive tests in that folder were
  renamed with a `_rep` suffix (`sedov_rep.sh`, `gresho_rep.sh`,
  `taylor_rep.sh`, `triple_rep.sh`).
- `tests/mytests/predictive/sedov_<m>.sh`: the long-horizon production
  run whose results go into the paper (see "Production run" below),
  named like the scripts in `tests/mytests/reproductive/`.

Here `<m>` is `beqp` or `ceqp`.
Both keep the paper discretization.

1. Two offline runs: `-rpar 0 -bef 0.9` and `-rpar 1 -bef 1.1`, with
   `-romos -rostype interpolate` and no `-writesol`.
2. Merge with `-nset 2`.
3. For each testing value (1.0, then 1.2): a ground-truth FOM run
   with `-writesol`, with the same rank count N as restore (the
   solution files are per rank), then `-romhrproj`, online (always
   `-n 1`) and restore.
   Prep runs once, before this loop.

Each testing value uses `-pardir bef<value>`, so its solution files,
interpolated offsets and `ROMsol` live in `run/$OUT/bef<value>`.
Prep writes the shared files directly in `run/$OUT` (rules, sample
mesh, reduced dimensions); they do not depend on the testing value.
`-rostype load` reads the merge's offsets from `run/$OUT` itself, so
it takes no `-pardir` and a single testing value (the scripts check).

As built:

- Validation scripts: `TF` (default 0.02), `TRAIN` (default
  "0.9 1.1"), `TEST` (default "1.0 1.2"), `ROSTYPE` (default
  interpolate),
  `OUT` (default `sedov_v4_<m>`) and `NP` can be set from the
  environment, so one script serves all validation runs.
- Production scripts: fixed settings, no environment overrides, so
  the paper run cannot be altered by a stray variable.
  Same pipeline as the validation scripts.
- Each training run's VisIt output is `fom<p>`, the ground truth's is
  `truth_<value>`, and restore's is `rom_<value>`.
- The scripts refuse to start if `run/$OUT` exists, since files left
  by an earlier run (offsets, `ROMsol`) would mix with the new one.
- `SDIM=2000` covers the long horizon: the reproductive tf = 0.3 run
  took 451 steps (about 900 snapshots), and `-bef 1.1` adds about 5%.

### Fixes found in validation (V3)

Both affect BEQP too; neither changes runs with one training
parameter, so V1 and V2 stay valid.

- **Merge, sparse windows** (`merge.cpp`, `MergeSamplingWindow`):
  a trajectory holding only its window offset wrote a zero-column
  `mparam` matrix and aborted; it now writes the single zero column
  (see "Risks").
- **K training sets in the EQP NNLS** (`laghos_utils.cpp`,
  `VerifyOfflineParam`): `ROM_Options::numOfflineParameters` was
  hard-coded to 1 (an upstream TODO), so prep built the NNLS from
  `mparam0` only, whatever `-nset` the merge used.
  The online stages now set it to the number of parameter rows of
  `offline_param.csv` (one per offline run), verifying that rows past
  the first are indexed 1, 2, ...
  The same file drives the offset interpolation, so the two agree
  by construction; a `-nset` flag in `laghos` would need to be kept
  in step with the merge by hand.
  Without this fix the Step 1 path for `s >= 1` was never reached.
- **`Welems` path with `-pardir`** (`laghos_eqp.cpp`, both
  `SetupEQP_Force` and `SetupEQP_En_Force`): prep wrote
  `WelemsV<w>`/`WelemsE<w>` to `run/$OUT`, but the online stage reads
  them from the testing folder, like the `nnls*` files next to them.
  The two coincide without `-pardir`, so only the two-test-value
  scripts exposed it; prep now writes them to the testing folder.
  All other prep outputs are read back from where they are written.

## Validation sequence

- **V1 (unchanged reproductive)**: after Steps 1-3, the long-horizon
  reproductive Sedov BEQP and CEQP runs with `-rostype load` must
  match the current outputs.
- **V2 (plumbing check)**: `-rostype interpolate` with `-nset 1`,
  tested at the training parameter, must match V1 for both methods.
- **V3 (K = 2 plumbing)**: K = 2, tested at a training parameter
  (0.9): prep must use both trajectories' snapshots, each rebuilt
  with its own offset.
- **V4 (predictive, short horizon)**: train at 0.9 and 1.1, test at
  1.0 and 1.2.
  - CEQP energy conserved to about 1e-14.
  - Errors compared against BEQP.
  - BEQP behaves as expected: every NNLS solve converges and uses
    both trajectories' snapshots, each rebuilt with its own offset;
    errors at 1.0 are comparable to V3's at 0.9 (same horizon and
    training data), and may be larger at 1.2 (extrapolation).
    BEQP does not conserve energy exactly, so a drift well above
    CEQP's is expected.
  - BEQP: the 1.2 results must match a run testing at 1.2 alone,
    which shows that no files left by 1.0 leak in.
  - The results must not depend on the `-bef` given to prep.
  - Repeated at 2 ranks to check rank invariance.

### Run recipes

All runs are from `code/new/rom`, with `<m>` = `beqp` or `ceqp`.
Compare numbers (errors, energy differences, NNLS sizes), not whole
logs: CEQP now prints one extra Gram-Schmidt line per absorbed column.

- **V1**: `tests/mytests/testing/sedov_pred_<m>.sh` with
  `ROSTYPE=load TRAIN=1.0 TEST=1.0 TF=0.3 OUT=sedov_v1_<m>`.
  These settings equal the reproductive scripts' (the ground truth
  comes from a separate but identical FOM run), so the results must
  match `tests/mytests/reproductive/sedov_<m>.out`.
  That baseline (2026-12-07) postdates the last code commit before
  Step 1; `tests/mytests/testing/sedov_rep1r.out` (2026-09-11, from
  `sedov_rep.sh`) does not, so it is not a valid baseline.
- **V2**: the same with `ROSTYPE=interpolate OUT=sedov_v2_<m>`.
  It must match V1: the offsets read under `interpolate` are the
  same vectors the merge and offline runs save under `load`.
- **V3**: `TEST=0.9 OUT=sedov_v3_<m>`.
  Check that each prep window reports about twice the snapshots of a
  single trajectory ("NNLS using ... N snapshots"), and opens both
  `param0_init*` and `param1_init*` after that line.
  Opening them before it is not enough: the offset interpolation
  also reads both.
- **V4**: the defaults (`OUT=sedov_v4_<m>`), then on 2 ranks
  `NP=2 OUT=sedov_v4r2_<m>`.
  Isolation check (BEQP): `TEST=1.2 OUT=sedov_v4b_beqp` must match
  the 1.2 results of `sedov_v4_beqp`.
  Rule independence: `PREPBEF=1.1 OUT=sedov_v4p_<m>` must match
  `sedov_v4_<m>`, whose prep uses 0.9.
  Compare the rule files of the two folders with `h5diff` (`nnlsV*`,
  and `nnlsE*` for BEQP) and `cmp` (`nnlsElems*`), and the errors.
  Runs made with the IDW offsets do not count at 1.2; at 1.0 they must
  agree with the new ones closely, but not bitwise.
  Repeat the V3 log checks, and check that every NNLS solve reports
  "converged", and that the projection errors printed by `-romhrproj`
  are near round-off.
  For CEQP also check that window 0 drops the second position and
  energy offsets ("dropped (dependent)").

Name each log after its `OUT`, e.g.
`> tests/mytests/testing/sedov_v1_<m>.out 2>&1`.
Every run writes only under `run/$OUT`, and the scripts refuse to
start if it exists, so the reproductive `run/` data is never touched.

## Production run

The long-horizon predictive run is not a validation run: it produces
the paper's predictive results, and runs after V1-V4 pass.

- Scripts: `tests/mytests/predictive/sedov_<m>.sh`.
- Settings: train at `-bef 0.9` and `1.1`, test at `1.0` and `1.2`,
  `-rostype interpolate`, `-tf 0.3`, one rank for stages 1, 2, 3, 5.
- Output directory: `run/sedov_pred_<m>`; log
  `tests/mytests/predictive/sedov_<m>.out`.

## Risks

- **Windows**: the merge closes each window when the first of the K
  trajectories fills it, so expect more windows than in reproductive
  runs, each with about K times the snapshots.
- **Prep memory**: the NNLS matrix grows K-fold; fine for K = 2, but
  check before long-horizon runs.
- **BEQP baseline**: BEQP's predictive path has not been exercised in
  this code base before (all earlier EQP runs used `-nset 1` with
  training equal to testing), and BEQP's rank sensitivity is still an
  open issue.
- **NNLS with K > 1, first use**: the multi-parameter loops in
  `laghos_eqp.cpp` never ran before the `numOfflineParameters` fix.
  One assumption to watch: `Gt` is sized by the largest per-variable
  snapshot total, but filled per parameter by its largest
  per-variable count; the two agree only if the same variable is the
  longest for every parameter (true when X, V and E counts are equal).
- **Merge, sparse windows (found in V3, fixed)**: with K = 2 the
  coarser trajectory (`-bef 0.9`, larger dt) can hold only its window
  offset in a late window, since EQP merge also drops each
  trajectory's final sample (`add1 = 0`).
  Merge then built a zero-column `mparam` matrix and aborted
  (`num_cols > 0`).
  Fix in `MergeSamplingWindow`: write the single zero column, which
  the EQP stage reads as the window's initial state (the same meaning
  as its `numSkipped` zero columns).
  The fix does not change runs where every window has more than one
  sample per trajectory (V1, V2), and it affects BEQP too.

## Offline CEQP rule (decided 2026-12-22)

Replaces the CEQP offset treatment of option (a); BEQP keeps the
interpolated offset (see "Offline BEQP rules").

### Problem

- CEQP absorbed the interpolated offset in its basis, and the NNLS
  equations are built from the basis.
  The rule therefore depended on the test value, and the NNLS solves
  of every window were repeated for each one.
- In the reproductive Sedov runs (tf = 0.3, K = 1) prep took 724 s for
  CEQP and 481 s for BEQP, against 66 s for the FOM and about 1 s for
  the ROM.
  A cost paid per test value is not amortized over many tests.

### Design

- Each window absorbs all K training offsets, so for `-bef` the bases
  and the rule do not depend on the test value.
  Dependent offsets are dropped by the mass Gram-Schmidt; for Sedov,
  window 0 should keep one position and one energy offset.
- The test value enters only through its initial condition, which is
  projected on the window 0 basis.
  No interpolation weights are computed.
- The velocity offset stays zero, 1_E stays in the basis and there is
  one combined rule, so energy conservation is unaffected.
- Price: up to K - 1 more columns per variable, hence more NNLS
  constraints and quadrature points, and more freedom than BEQP.

| Stage | Runs |
|---|---|
| Offline FOM runs, merge | once |
| Prep: bases, NNLS, sample mesh, window projections | once |
| Projection of the test initial condition | per test value |
| Online, restore | per test value |

### Changes (implemented)

1. **Absorb all K offsets** (`ReadSolutionBases`): append every
   training run's window offsets.
   Restore rebuilds the bases, so it must also read K from
   `offline_param.csv`.
2. **NNLS independent of the test value** (`SetupEQP_En_Force_Eq`):
   the t = 0 snapshot of window 0 becomes the K training initial
   states.
3. **Split prep from the per-test work**: the CEQP rule files are
   written to and read from `run/$OUT`; a new stage `-romhrproj`
   projects the test initial condition and writes `ROMsol/romS_0`.
   It prints the relative projection errors, which show whether the
   initial condition lies in the span.
   Prep still writes `romS_0` too, so the reproductive scripts do not
   change.
   Every CEQP `interpolate` stage verifies that `-rhof` and `-af`
   match all training runs, since the shared rule requires it.
4. **Scripts**: the predictive CEQP scripts run prep once.
   `PREPBEF` sets the `-bef` of prep in the validation script.

Not compiled against MFEM when written: the changed functions were
compiled and tested outside the code with stand-in MFEM and libROM
classes.

### Validation (CEQP)

- V1 and V2 (K = 1) must match the current results exactly.
- Rule independence: prep at `-bef 0.9` and at `-bef 1.1` must give
  identical rules (see V4 in "Run recipes").
- V3 and V4: dependent window 0 offsets dropped, projection errors
  near round-off, energy conserved to about 1e-14; errors and online
  time compared with the single interpolated offset.

### For the paper

- The speedup S covers the online stage only.
  Report the offline cost and the number of test runs needed to break
  even next to it.
- Describe the absorbed offsets; the CEQP implementation section only
  mentions the 1_E column.
- The rule is independent of the test value for `-bef` only: under
  `-rhof` the mass matrix and the forces depend on it.

## Offline BEQP rules (2026-12-22)

BEQP's stages are now split like CEQP's, so that prep runs once and
the two offline costs are comparable.
With prep repeated for each test value, BEQP would look more expensive
than CEQP only because of how its stages were split.

- Its bases never depended on the test value; only the t = 0 snapshot
  of window 0 did, and with it that window's velocity rule.
  It is now the K training initial states, as for CEQP.
- The interpolated offset of every window still depends on the test
  value, and so do the quantities derived from it: `BXt_initV<w>`,
  `BtInitDiff{X,V,E}_<w>` and the sample mesh offsets
  `init{X,V,E}sp_<w>`.
  They are linear in the offset, so prep saves them for each training
  parameter (`ROMoffset/param<p>_*`), and `-romhrproj` combines them
  with the interpolation weights.
- `-romhrproj` also interpolates the full offsets (needed by restore)
  and projects the test initial condition.
- The rule files are in `run/$OUT`; everything that depends on the
  test value is in its own folder, now including `BtInitDiff*`.
- Prep still writes the test value's files for its own `-bef`, so runs
  without `-romhrproj` keep working if prep uses the test value.
- `-rostype load` is unchanged, and does not use `-romhrproj`.
  The validation script then runs prep at the testing value.

| Stage | Runs |
|---|---|
| Offline FOM runs, merge | once |
| Prep: NNLS, sample mesh, window projections | once |
| Offset combination, projection of the initial condition | per test value |
| Online, restore | per test value |

Tested outside the code like the CEQP changes, before compiling: for
K = 1 the NNLS matrix and all files of the test value are identical to
the previous code's; for K = 2 and 3 the files agree to round-off.

### Validation (BEQP)

- V1 and V2 (K = 1) must match the current results exactly.
- V3 and V4: only the window 0 velocity rule changes; the other rules
  match those of the previous runs.
- Rule independence and test value isolation: see V4 in "Run recipes".

## Redundant NNLS constraints (observation)

- The LQ step reports many nearly dependent constraints, e.g. 30 of 66
  (BEQP, velocity) and 74 of 154 (CEQP) in window 0 of V4 (runs before
  the offline rules).
- It does not remove them.
  From the code, each one should become a constraint in an arbitrary
  direction, set by round-off (not tested).
  The solutions have one point per constraint, so the rules may be
  larger than they need to be, for both methods.
- The training initial states of window 0 add to them: for Sedov their
  forces are proportional to each other, and their energy equations
  are zero.
- Not changed for now, since it would change all reproductive results.

## Future work

- Other problems and parameters (`-rhof`, `-af`).
  Under `-rhof` the NNLS evaluates training snapshots with the test
  parameter's density, and the mass matrix scales with the parameter.
- Richer offset options: the exact test initial condition in
  window 0.
