// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#pragma once

#include "laghos_solver.hpp"

namespace mfem::hydrodynamics
{

/// Advance the selected problem with adaptive time stepping, save every
/// checkpoint_interval-th accepted state, and backpropagate its objective.
bool RunAdjoint(AdjointODESolver &solver,
                bool kinetic_energy, bool weighted_energy,
                ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
                const Array<int> &essential_velocity_tdofs,
                Coefficient &rho0_coefficient, const ParGridFunction &rho0,
                ParGridFunction &material, const BlockVector &initial_state,
                const IntegrationRule &ir, int qfunction_backend,
                LagrangianHydroOperator &hydro, real_t final_time,
                int checkpoint_interval, bool save_gradients,
                bool visualization);

} // namespace mfem::hydrodynamics
