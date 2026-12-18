// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#include "laghos_forward.hpp"
#include "laghos_tests.hpp"

#include <cmath>
#include <iomanip>
#include <limits>
#include <utility>

namespace mfem::hydrodynamics
{

int ForwardPropagate(BlockVector &state, ODESolver &ode_solver,
                     LagrangianHydroOperator &hydro, ParMesh &mesh,
                     ParGridFunction &position, ParGridFunction &velocity,
                     ParGridFunction &energy, ParGridFunction &density,
                     const real_t final_time, const int ode_solver_type,
                     const int problem, int nonlinear_retries,
                     const int vis_steps, QuadratureFunction *velocity_qf,
                     QuadratureFunction *density_qf,
                     QuadratureFunction *energy_qf,
                     ParaViewDataCollection *paraview,
                     ::LaghosResults *results, const bool visualization,
                     real_t &time, real_t &dt,
                     const AdjointStepCallback &accepted_step_callback)
{
   MFEM_VERIFY(final_time > 0.0, "final time must be positive");
   AdjointODESolver *adjoint_solver = nullptr;
   if (accepted_step_callback)
   {
      adjoint_solver = dynamic_cast<AdjointODESolver *>(&ode_solver);
      MFEM_VERIFY(adjoint_solver,
                  "step recording requires a Laghos AdjointODESolver");
   }

   socketstream vis_density, vis_velocity, vis_energy;
   constexpr int visport = 19916;
   constexpr int Ww = 350, Wh = 350;
   constexpr int offx = Ww + 10;
   const char *vishost = "localhost";
   if (visualization)
   {
      MPI_Barrier(mesh.GetComm());
      vis_density.precision(8);
      vis_velocity.precision(8);
      vis_energy.precision(8);
      int Wx = 0, Wy = 0;
      if (problem != 0 && problem != 4)
      {
         VisualizeField(vis_density, vishost, visport, density,
                        "Density", Wx, Wy, Ww, Wh);
      }
      Wx += offx;
      VisualizeField(vis_velocity, vishost, visport, velocity,
                     "Velocity", Wx, Wy, Ww, Wh);
      Wx += offx;
      VisualizeField(vis_energy, vishost, visport, energy,
                     "Specific Internal Energy", Wx, Wy, Ww, Wh);
   }

   hydro.ResetTimeStepEstimate();
   time = 0.0;
   dt = hydro.GetTimeStepEstimate(state);
   if (Mpi::Root())
   {
      out << "time step estimate: " << dt << "\n";
   }
   if (results) { results->dt_init = dt; }

   BlockVector old_state(state);
   bool last_step = false;
   HydroTimings::Scope solve_timer(hydro.timing, HydroTimings::SOLVE);
   for (int step = 1; !last_step; )
   {
      if (time + dt >= final_time)
      {
         dt = final_time - time;
         last_step = true;
      }

      old_state = state;
      const real_t old_time = time;
      hydro.ResetTimeStepEstimate();
      hydro.ResetNewtonInfo();
      AdjointODESolver::StepDataPtr step_data;
      if (adjoint_solver)
      {
         step_data = adjoint_solver->NewStepData();
         adjoint_solver->Step(state, time, dt, step_data.get());
      }
      else
      {
         ode_solver.Step(state, time, dt);
      }

      // This computes the accepted endpoint quadrature data. On acceptance it
      // intentionally remains current for reuse by the next step's first RK
      // stage. Rejection explicitly invalidates it below.
      const real_t dt_estimate = hydro.GetTimeStepEstimate(state);

      if (ode_solver_type > 10)
      {
         const bool failed = !hydro.newton_converged;
         const bool many_iter = problem != 0 && hydro.newton_max_iter >= 4;
         if (failed || many_iter)
         {
            dt *= 0.85;
            time = old_time;
            state = old_state;
            hydro.ResetQuadratureData();
            last_step = false;
            if (results) { results->repeats++; }
            if (Mpi::Root())
            {
               out << "Repeating step " << step << " with dt: " << dt << "."
                   << std::endl;
               if (failed)
               {
                  out << "Newton did not converge in "
                      << hydro.newton_max_iter << " iterations.\n";
               }
               else
               {
                  out << "Newton took " << hydro.newton_max_iter
                      << " iterations.\n";
               }
            }

            if (failed)
            {
               if (nonlinear_retries == 0)
               {
                  if (Mpi::Root()) { out << "no retry planned, exit\n"; }
                  return 1;
               }
               nonlinear_retries--;
            }
            continue;
         }
         if (hydro.newton_max_iter <= 1)
         {
            dt *= 1.05;
            if (Mpi::Root())
            {
               out << "Increasing dt: " << dt << std::endl;
            }
         }
      }
      else if (dt_estimate < dt)
      {
         dt *= 0.85;
         MFEM_VERIFY(dt >= std::numeric_limits<real_t>::epsilon(),
                     "the time step crashed");
         time = old_time;
         state = old_state;
         hydro.ResetQuadratureData();
         last_step = false;
         if (results) { results->repeats++; }
         if (Mpi::Root())
         {
            out << "Repeating step " << step << " with dt: " << dt << "."
                << std::endl;
         }
         continue;
      }

      if (accepted_step_callback)
      {
         accepted_step_callback(std::move(step_data));
      }
      const real_t dt_taken = dt;
      if (ode_solver_type <= 10 && dt_estimate > 1.25 * dt_taken)
      {
         dt *= 1.02;
      }

      position.SyncAliasMemory(state);
      velocity.SyncAliasMemory(state);
      energy.SyncAliasMemory(state);
      mesh.NewNodes(position, false);

      if (paraview && (step % vis_steps == 0 || last_step))
      {
         hydro.ComputeDensity(density);
         velocity_qf->ProjectGridFunction(velocity);
         density_qf->ProjectGridFunction(density);
         energy_qf->ProjectGridFunction(energy);
         paraview->SetCycle(step);
         paraview->SetTime(time);
         paraview->Save();
      }

      if (results)
      {
         results->steps = step;
         results->history.push_back({step, time, dt_taken});
      }

      if (step % vis_steps == 0 || last_step)
      {
         if (Mpi::Root())
         {
            out << "dt_est: " << dt_estimate << "\n"
                << "step " << std::setw(5) << step
                << ",\tt = " << std::setw(5) << time
                << ",\tdt = " << std::setw(5) << dt_taken << std::endl;
         }
      }

      if (visualization && (step % vis_steps == 0 || last_step))
      {
         hydro.ComputeDensity(density);
         int Wx = 0, Wy = 0;
         if (problem != 0 && problem != 4)
         {
            VisualizeField(vis_density, vishost, visport, density,
                           "Density", Wx, Wy, Ww, Wh);
         }
         Wx += offx;
         VisualizeField(vis_velocity, vishost, visport, velocity,
                        "Velocity", Wx, Wy, Ww, Wh);
         Wx += offx;
         VisualizeField(vis_energy, vishost, visport, energy,
                        "Specific Internal Energy", Wx, Wy, Ww, Wh);
      }
      step++;
   }
   solve_timer.Stop();

   return 0;
}

} // namespace mfem::hydrodynamics
