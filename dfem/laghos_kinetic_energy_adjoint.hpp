// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#pragma once

#include <mfem.hpp>

namespace mfem
{
class AdjointODESolver;
}

namespace mfem::hydrodynamics
{

class LagrangianHydroOperator;

/// Propagate a two-dimensional Laghos problem with native CFL time-step
/// control and backpropagate the final kinetic energy to the initial x, v, e
/// state. This driver is intended first for the viscous triple-point problem.
bool KineticEnergyAdjoint(AdjointODESolver &solver,
                          ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
                          const Array<int> &essential_velocity_tdofs,
                          Coefficient &rho0_coefficient,
                          const ParGridFunction &rho0,
                          const ParGridFunction &material,
                          const BlockVector &initial_state,
                          const IntegrationRule &ir,
                          LagrangianHydroOperator &hydro,
                          real_t final_time, bool save_gradients, bool vis);

} // namespace mfem::hydrodynamics
