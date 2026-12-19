// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#pragma once

#include "laghos_solver.hpp"

namespace mfem::hydrodynamics
{

class LagrangianHydroOperator;

/// Convert a true-dof covector into its L2 field representation.
void ApplyLagrangianInverseMass(ParFiniteElementSpace &space,
                                bool vector_space, const IntegrationRule &ir,
                                const Array<int> &essential_dofs,
                                const Vector &covector, Vector &field);

/// Integrate a two-dimensional Lagrangian problem to final_time with the
/// supplied CFL-adaptive solver, checkpoint accepted states, and backpropagate
/// through the fixed schedule of accepted steps.
void ComputeAdjoint(AdjointODESolver &solver,
                    ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
                    const Array<int> &essential_velocity_tdofs,
                    Coefficient &rho0_coefficient,
                    const ParGridFunction &rho0,
                    const ParGridFunction &material,
                    const BlockVector &initial_state,
                    LagrangianHydroOperator &hydro, real_t final_time,
                    int checkpoint_interval,
                    const AdjointObjectiveGradient &terminal_gradient,
                    const AdjointObjectiveGradient &running_gradient,
                    AdjointState &initial_gradient,
                    AdjointState *final_state = nullptr);

/// Verify a CFL-adaptive Taylor--Green discrete adjoint using the accepted
/// time-step schedule for differentiation. Supports RK2Avg and RK4 without
/// viscosity and uses terminal kinetic energy as the objective.
bool VerifyTaylorGreenAdjoint(AdjointODESolver &solver,
                              ParFiniteElementSpace &H1,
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

} // namespace mfem::hydrodynamics
