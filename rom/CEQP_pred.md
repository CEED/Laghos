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
  (K = 2), test at `-bef 1.0`.
  The test value matches the reproductive runs of Tables 1-2, so the
  predictive results can be placed directly beside them.
- **Offsets (option (a))**: in each time window, CEQP absorbs the
  inverse-distance-weighted (IDW) interpolated offset as the single
  extra basis column per variable.
  This is the same information BEQP uses (`-rostype interpolate`),
  so the comparison is like-for-like, and it needs the least code.
- **NNLS snapshot fix (R3)** applies to both BEQP and CEQP, so both
  methods use the corrected code path in the comparison runs.

### Why the chosen training values suit Sedov

The Sedov initial condition is exactly linear in `-bef`: the initial
position is the mesh, the initial velocity is zero, and the initial
energy is the projected blast delta scaled by `-bef`.
With two training points in one dimension, the IDW weights
(inverse distance, normalized) reduce to linear interpolation.
Hence, with training values bracketing the test value, the
interpolated window-0 offset equals the exact test initial condition.
This no longer holds for K >= 3.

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
    interpolated one);
  - all other cases: unchanged.
- Guard: when offsets are added and `nsets > 1`, require
  `interpolate`, since the `load` and `initial` offset files carry no
  parameter index and are overwritten by the merge.

Estimated size: 60-80 lines.

### Step 2 (R1 + R4): absorb the interpolated offset in CEQP

Files: `laghos_rom.cpp`, `laghos_rom.hpp`, `laghos_utils.cpp`.

1. Move the IDW interpolation block of the `ROM_Basis` constructor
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

Rationale:

- Orthogonalization subtracts the projection onto the existing span,
  so the residual is computed with an absolute round-off error of
  about `eps * n0`, not `eps * n1`.
  The relative accuracy of the new direction is therefore about
  `eps / (n1 / n0)`: the ratio, not `n1`, says how many digits of the
  new direction are meaningful.
- An absolute tolerance is scale dependent.
  The mass norm carries the units and magnitude of each variable
  (positions are O(1), while the Sedov energy offset is a large
  concentrated blast), so one absolute threshold cannot fit all
  variables or problems.
  For example, `n0 = 1e6` and `n1 = 1e-6` gives a residual that looks
  well separated from zero but has only about 4 correct digits.
- The ratio is invariant under rescaling the column, which matches the
  geometric meaning of dependence (the angle to the existing span).
- A large but not extreme drop, for example `n1 / n0 = 1e-4`, is kept:
  its direction still has about 12 correct digits.
  `tol = 1e-10` (about 1e6 eps) drops only columns whose direction
  has fewer than about 6 correct digits.
- Keeping a marginal column is harmless for conservation (double
  Gram-Schmidt still makes it mass-orthonormal, so the reduced mass
  matrix stays the identity), whereas dropping a meaningful column
  costs accuracy.
  Hence the tolerance errs on the side of keeping.

Estimated size: about 40 lines.

### Step 4: predictive run scripts

New directory `tests/mytests/predictive/`, with `sedov_beqp.sh` and
`sedov_ceqp.sh`, adapted from the reproductive scripts.
Keep the paper discretization; shorten only the horizon for the first
runs.

1. Two offline runs: `-rpar 0 -bef 0.9` and `-rpar 1 -bef 1.1`, with
   `-romos -rostype interpolate` and no `-writesol`.
2. Merge with `-nset 2`.
3. Ground-truth FOM run at `-bef 1.0` with `-writesol`, in the same
   `-o` directory, with the same rank count N as restore (the
   solution files are per rank).
4. Prep, online (always `-n 1`) and restore at `-bef 1.0`.

Prep writes parameter-specific files into the training directory, so
only one test parameter is run per output directory at a time.
No `-pardir` plumbing is needed.

## Validation sequence

- **V1 (unchanged reproductive)**: after Steps 1-3, short-horizon
  reproductive Sedov BEQP and CEQP with `-rostype load` must match the
  current outputs.
- **V2 (plumbing check)**: `-rostype interpolate` with `-nset 1`,
  tested at the training parameter, must match V1 for both methods.
- **V3 (R3 effect)**: K = 2, tested at one of the training
  parameters; compare BEQP with and without the Step 1 fix.
- **V4 (predictive)**: train at 0.9 and 1.1, test at 1.0.
  - CEQP energy conserved to about 1e-14.
  - Errors compared against BEQP.
  - Repeated at 2 ranks to check rank invariance.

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

## Future work

- Other problems and parameters (`-rhof`, `-af`).
  Under `-rhof` the NNLS evaluates training snapshots with the test
  parameter's density, and the mass matrix scales with the parameter.
- Richer offset options: all K training offsets per window, or the
  exact test initial condition in window 0.
