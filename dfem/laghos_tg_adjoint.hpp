// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#pragma once

#include "laghos_adjoint_types.hpp"

namespace mfem
{
class AdjointODESolver;
}

namespace mfem::hydrodynamics
{

class LagrangianHydroOperator;

/// Convert a true-dof covector into its L2 field representation.
void ApplyLagrangianInverseMass(ParFiniteElementSpace &space,
                                bool vector_space, const IntegrationRule &ir,
                                const Array<int> &essential_dofs,
                                const Vector &covector, Vector &field);

/// Integrate a two-dimensional Lagrangian problem to final_time with the
/// supplied CFL-adaptive solver and backpropagate the objective through the
/// fixed schedule of accepted steps.
void ComputeAdjoint(AdjointODESolver &solver,
                    ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
                    const Array<int> &essential_velocity_tdofs,
                    Coefficient &rho0_coefficient,
                    const ParGridFunction &rho0,
                    const ParGridFunction &material,
                    const BlockVector &initial_state,
                    LagrangianHydroOperator &hydro, real_t final_time,
                    const AdjointObjectiveGradient &terminal_gradient,
                    const AdjointObjectiveGradient &running_gradient,
                    AdjointState &initial_gradient,
                    AdjointState *final_state = nullptr);

/// Verify the discrete adjoint of CFL-adaptive RK2Avg Taylor--Green
/// integration, holding the accepted time-step schedule fixed during
/// differentiation. This check requires no viscosity.
bool VerifyTaylorGreenRK2AvgAdjoint(ParFiniteElementSpace &H1,
                                    ParFiniteElementSpace &L2,
                                    const Array<int> &essential_velocity_tdofs,
                                    Coefficient &rho0_coefficient,
                                    const ParGridFunction &rho0,
                                    const ParGridFunction &material,
                                    const BlockVector &initial_state,
                                    LagrangianHydroOperator &hydro,
                                    real_t final_time, real_t fd_epsilon,
                                    int checkpoint_interval,
                                    bool finite_difference_check,
                                    bool visualization);

/// Verify the discrete adjoint of CFL-adaptive classical RK4 Taylor--Green
/// integration, holding the accepted time-step schedule fixed during
/// differentiation. This check requires no viscosity.
bool VerifyTaylorGreenRK4Adjoint(ParFiniteElementSpace &H1,
                                 ParFiniteElementSpace &L2,
                                 const Array<int> &essential_velocity_tdofs,
                                 Coefficient &rho0_coefficient,
                                 const ParGridFunction &rho0,
                                 const ParGridFunction &material,
                                 const BlockVector &initial_state,
                                 LagrangianHydroOperator &hydro,
                                 real_t final_time, real_t fd_epsilon,
                                 bool finite_difference_check);

} // namespace mfem::hydrodynamics
