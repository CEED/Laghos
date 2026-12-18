// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#pragma once

#include <mfem.hpp>

namespace mfem { class AdjointODESolver; }

namespace mfem::hydrodynamics
{

class LagrangianHydroOperator;

/// Run Rob's endpoint-only weighted-total-energy Taylor--Green
/// manufactured-adjoint sample. The forward source is modified locally so
/// that the exact Taylor--Green primal solution is unchanged while the exact
/// dynamic position, velocity, and energy adjoints are all nonzero.
bool VerifyTaylorGreenWeightedEnergyManufacturedAdjoint(
   AdjointODESolver &solver,
   ParFiniteElementSpace &H1,
   ParFiniteElementSpace &L2,
   const Array<int> &essential_velocity_tdofs,
   Coefficient &rho0_coefficient,
   const ParGridFunction &rho0,
   ParGridFunction &material,
   const BlockVector &initial_state,
   const IntegrationRule &ir,
   int qfunction_backend,
   LagrangianHydroOperator &hydro,
   real_t final_time);

} // namespace mfem::hydrodynamics
