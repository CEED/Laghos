# Predictive Sedov simulations with BEQP and CEQP

This document outlines the code changes that let the basic EQP (BEQP)
and the energy-conserving EQP (CEQP) run predictive simulations, and
the tests that validated them.
A reproductive run tests the reduced model at the parameter value it
was trained on; a predictive run tests it at unseen values.

## Scope

- Sedov blast, parameterized by the blast energy factor `-bef`.
- Any number K of training values.
  The runs here train at 0.9 and 1.1, and test at 1.0 (interpolation)
  and 1.2 (extrapolation).
- Only `-bef` may vary; the code aborts if `-rhof` or `-af` do.
  Under `-rhof` the mass matrix would depend on the parameter, and so
  would the quadrature rules.

The Sedov initial condition is linear in `-bef`: the initial position
is the mesh, the initial velocity is zero, and the initial energy scales
with `-bef`.
Both methods therefore represent the initial condition of any test value
to round-off.
Later time windows are approximate.

## Pipeline

| Stage | Runs |
|---|---|
| 1. Offline: one FOM run per training value (`-rpar <p>`) | once |
| 2. Merge: bases and offsets of each time window | once |
| 3. Prep (`-romhrprep`): quadrature rules, sample mesh | once |
| 4. Projection (`-romhrproj`): test initial condition | per test value |
| 5. Online (`-romhr`), always on one rank | per test value |
| 6. Restore (`-restore`): errors against the FOM | per test value |

A separate FOM run at each test value gives the reference solution.

- Offline and merge use `-romos -rostype interpolate`.
  The later stages use `-rostype interpolate`, with `-romos` for BEQP and
  `-no-romoffset` for CEQP.
- Data that does not depend on the test value is in `run/$OUT`.
  Everything else is in the test value's own folder, set by `-pardir`.
- Reproductive runs with `-rostype load` work as before.

## Code changes

The aim is a clean split between offline and online work: the bases and
the quadrature rules depend only on the training data, so they are
computed once for all test values.

### Both methods

- **NNLS training states**: the snapshots of each training run are
  deviations from that run's own window offsets, which are now added back
  to recover the states.
  Previously a single offset was used for all training runs.
- **Initial states**: the rule of the first window is trained on the
  initial states of all training runs, not on that of the test value.
- **Projection stage**: `-romhrproj` is new, and does all the work that
  depends on the test value.
  It prints the projection error of the initial condition.

### CEQP

- The window offsets of all K training runs are absorbed in the bases as
  extra columns.
  Numerically dependent ones are dropped by the mass Gram-Schmidt; the
  unit energy vector is never dropped, since conservation needs it.
- The test value enters only through its initial condition, projected on
  the basis of the first window.
- The velocity offset stays zero, the unit energy vector stays in the
  energy basis, and one rule serves both equations, so energy
  conservation is unaffected.
- The price is up to K - 1 more columns per variable, and larger rules.

### BEQP

- It keeps a fixed offset in each window, interpolated from the training
  offsets to the test value.
- The interpolation weights reproduce data linear in `-bef` exactly,
  inside and outside the training range.
  They replace inverse distance weights, which never extrapolate.
- The quantities derived from the offsets are linear in them.
  Prep saves them for each training run, and `-romhrproj` combines them
  with the weights.

### Fixes in the existing code

Runs with several training values had not been used with EQP before.

- Prep read the snapshots of the first training run only; it now takes K
  from the offline parameter record.
- Merge aborted when a training run had a single sample in a window.
- Some files that depend on the test value were written to the shared
  folder, and are now in the test value's folder.

## Validation

The tests are run with `tests/mytests/testing/sedov_pred_<m>.sh`, where
`<m>` is `beqp` or `ceqp`; the settings of each test are in the script
headers.
All of them passed for both methods.

- **V1, unchanged reproductive runs**: with one training value and
  `-rostype load`, the results match the earlier reproductive runs
  exactly.
- **V2, new code path with one training value**: the same case with
  `-rostype interpolate` matches V1 exactly.
- **V3, two training values, tested at one of them**: checks that prep
  uses the snapshots of both runs, each with its own offsets.
- **V4, predictive runs**: tests at 1.0 and 1.2, over a short time
  horizon.
  All NNLS solves converge, the initial conditions are represented to
  round-off, and CEQP conserves energy to machine precision at both
  values.

V4 was repeated in three ways:

- **Rule independence**: running prep at a different `-bef` does not
  change the results.
- **Test value isolation** (BEQP): testing at 1.2 alone (`TEST=1.2`)
  gives the same results as testing at 1.0 and then 1.2.
- **Two ranks**: CEQP's results are practically unchanged; BEQP's change
  slightly more.

## Known limitations

- **Redundant NNLS constraints**: the LQ step detects many nearly
  dependent constraints but does not remove them, so the rules of both
  methods may be larger than needed.
  Removing them could speed up the online stage, but would change the
  reproductive results, so it is left for later.
- **Starting time step**: the online run starts with the time step of the
  first training run, not with that of the FOM at the test value.
  The ROM and the FOM then take different time steps.
- **NNLS matrix size**: with K > 1, the code assumes that the same
  variable has the most snapshots in every training run, which holds when
  X, V and E have equal numbers of snapshots.

## Production runs

The predictive results of the paper come from
`tests/mytests/predictive/sedov_<m>.sh`: the V4 case with the paper's
full time horizon.
Afterwards, `timing.sh` in the same folder repeats the online stage and
reports the median speedup at each test value.

The speedup covers the online stage only.
The paper should also report the offline cost, and how many test runs it
takes to recover it.
