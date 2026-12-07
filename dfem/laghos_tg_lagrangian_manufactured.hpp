// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#pragma once

#include <mfem.hpp>

namespace mfem::hydrodynamics
{

class LagrangianHydroOperator;

/// Run a CFL-adaptive RK2Avg or RK4 Taylor--Green manufactured-adjoint
/// convergence sample with an exact adjoint and objective.
bool VerifyTaylorGreenLagrangianManufacturedAdjoint(
   ParFiniteElementSpace &H1,
   ParFiniteElementSpace &L2,
   const Array<int> &essential_velocity_tdofs,
   Coefficient &rho0_coefficient,
   const ParGridFunction &rho0,
   ParGridFunction &material,
   const BlockVector &initial_state,
   const IntegrationRule &ir,
   int qfunction_backend,
   int ode_solver_type,
   LagrangianHydroOperator &hydro,
   real_t final_time);

} // namespace mfem::hydrodynamics
