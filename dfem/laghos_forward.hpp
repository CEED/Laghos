// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#pragma once

#include "laghos_solver.hpp"

#include <functional>

struct LaghosResults;

namespace mfem::hydrodynamics
{

using AdjointStepCallback =
   std::function<void(AdjointODESolver::StepDataPtr)>;

/// Advance @a state with the production Laghos adaptive time-integration
/// algorithm. The accepted endpoint quadrature data remains cached so that
/// the first RK stage of the next step can reuse it.
int ForwardPropagate(BlockVector &state, ODESolver &ode_solver,
                     LagrangianHydroOperator &hydro, ParMesh &mesh,
                     ParGridFunction &position, ParGridFunction &velocity,
                     ParGridFunction &energy, ParGridFunction &density,
                     real_t final_time, int ode_solver_type, int problem,
                     int nonlinear_retries, int vis_steps,
                     QuadratureFunction *velocity_qf,
                     QuadratureFunction *density_qf,
                     QuadratureFunction *energy_qf,
                     ParaViewDataCollection *paraview,
                     ::LaghosResults *results, bool visualization,
                     real_t &time, real_t &dt,
                     const AdjointStepCallback &accepted_step_callback = {});

} // namespace mfem::hydrodynamics
