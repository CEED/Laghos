// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#include "laghos_kinetic_energy_adjoint.hpp"

#include "laghos_qf.hpp"
#include "laghos_solver.hpp"
#include "laghos_tg_adjoint.hpp"

#include <cmath>
#include <iomanip>

namespace mfem::hydrodynamics
{

namespace
{

class KineticEnergyObjective
{
private:
   MPI_Comm comm;
   Vector rho0, initial_coordinates, output_ones, values;
   DifferentiableOperator &objective;

   MultiVector Inputs(const AdjointState &state)
   {
      return MultiVector{state.v, rho0, initial_coordinates};
   }

public:
   KineticEnergyObjective(ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
                          const ParGridFunction &rho0_gf,
                          const Vector &initial_x,
                          LagrangianHydroOperator &hydro) :
      comm(H1.GetComm()), rho0(L2.GetTrueVSize()),
      initial_coordinates(initial_x), output_ones(L2.GetTrueVSize()),
      values(L2.GetTrueVSize()), objective(*hydro.kinetic_energy_mf)
   {
      rho0_gf.GetTrueDofs(rho0);
      output_ones = 1.0;
      objective.SetMultLevel(DifferentiableOperator::TVECTOR);
   }

   void Gradient(const AdjointState &state, AdjointState &gradient)
   {
      gradient.x = 0.0;
      gradient.v = 0.0;
      gradient.e = 0.0;
      MultiVector inputs = Inputs(state);
      MultiVector output_lambda{output_ones};
      MultiVector gradient_output{gradient.v};
      objective.GetDerivative(VELOCITY, inputs)->MultTranspose(
         output_lambda, gradient_output);
   }

   real_t Value(const AdjointState &state)
   {
      MultiVector inputs = Inputs(state);
      MultiVector output{values};
      objective.Mult(inputs, output);
      const real_t local_value = values.Sum();
      real_t global_value = 0.0;
      MPI_Allreduce(&local_value, &global_value, 1,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
      return global_value;
   }
};

void ZeroRunningGradient(const AdjointState &,
                         real_t, AdjointState &gradient)
{
   gradient.x = 0.0;
   gradient.v = 0.0;
   gradient.e = 0.0;
}

void ZeroVectorCoefficient(const Vector &x, Vector &value)
{
   value.SetSize(x.Size());
   value = 0.0;
}

real_t ZeroCoefficient(const Vector &)
{
   return 0.0;
}

} // namespace

bool RunKineticEnergyAdjoint(
   ParFiniteElementSpace &H1,
   ParFiniteElementSpace &L2,
   const Array<int> &ess_tdofs_v,
   Coefficient &rho0_coefficient,
   const ParGridFunction &rho0,
   const ParGridFunction &material,
   const BlockVector &initial_state,
   const IntegrationRule &ir,
   int ode_solver_type,
   LagrangianHydroOperator &hydro,
   real_t final_time,
   bool save_gradients,
   bool visualization)
{
   MFEM_VERIFY(H1.GetMesh()->Dimension() == 2,
               "kinetic-energy adjoint currently requires a 2D mesh");
   MFEM_VERIFY(ode_solver_type == 4 || ode_solver_type == 7,
               "kinetic-energy adjoint supports only RK4 (4) and "
               "RK2Avg (7)");
   MFEM_VERIFY(!hydro.taylor_source,
               "the triple-point kinetic-energy adjoint must not use the "
               "Taylor--Green source");

   const int h1_size = H1.GetTrueVSize();
   const int l2_size = L2.GetTrueVSize();
   AdjointState initial(h1_size, l2_size);
   {
      BlockVector &state = const_cast<BlockVector &>(initial_state);
      ParGridFunction x(&H1), v(&H1), e(&L2);
      x.MakeRef(&H1, state, 0);
      v.MakeRef(&H1, state, H1.GetVSize());
      e.MakeRef(&L2, state, 2 * H1.GetVSize());
      x.SyncAliasMemory(state);
      v.SyncAliasMemory(state);
      e.SyncAliasMemory(state);
      x.GetTrueDofs(initial.x);
      v.GetTrueDofs(initial.v);
      e.GetTrueDofs(initial.e);
   }

   KineticEnergyObjective objective(H1, L2, rho0, initial.x, hydro);
   const auto terminal_gradient = [&](const AdjointState &state,
                                      real_t, AdjointState &gradient)
   {
      objective.Gradient(state, gradient);
   };

   AdjointState gradient(h1_size, l2_size);
   AdjointState final_state(h1_size, l2_size);
   if (ode_solver_type == 4)
   {
      ComputeRK4Adjoint(
         H1, L2, ess_tdofs_v, rho0_coefficient, rho0, material,
         initial_state, hydro, final_time, terminal_gradient,
         ZeroRunningGradient, gradient, &final_state);
   }
   else
   {
      ComputeRK2AvgAdjoint(
         H1, L2, ess_tdofs_v, rho0_coefficient, rho0, material,
         initial_state, hydro, final_time, terminal_gradient,
         ZeroRunningGradient, gradient, &final_state);
   }

   AdjointState gradient_fields(h1_size, l2_size);
   Array<int> no_essential_dofs;
   Vector constrained_position_gradient(gradient.x);
   constrained_position_gradient.SetSubVector(ess_tdofs_v, 0.0);
   ApplyLagrangianInverseMass(H1, true, ir, ess_tdofs_v,
                              constrained_position_gradient,
                              gradient_fields.x);
   gradient_fields.x.SetSubVector(ess_tdofs_v, 0.0);
   ApplyLagrangianInverseMass(H1, true, ir, ess_tdofs_v,
                              gradient.v, gradient_fields.v);
   gradient_fields.v.SetSubVector(ess_tdofs_v, 0.0);
   ApplyLagrangianInverseMass(L2, false, ir, no_essential_dofs,
                              gradient.e, gradient_fields.e);

   ParGridFunction gradient_x(&H1), gradient_v(&H1), gradient_e(&L2);
   gradient_x.SetFromTrueDofs(gradient_fields.x);
   gradient_v.SetFromTrueDofs(gradient_fields.v);
   gradient_e.SetFromTrueDofs(gradient_fields.e);


   // Print the norms.
   VectorFunctionCoefficient zero_vector(H1.GetVDim(),
                                         ZeroVectorCoefficient);
   FunctionCoefficient zero_scalar(ZeroCoefficient);
   const real_t x_norm = gradient_x.ComputeL2Error(zero_vector);
   const real_t v_norm = gradient_v.ComputeL2Error(zero_vector);
   const real_t e_norm = gradient_e.ComputeL2Error(zero_scalar);
   const real_t kinetic_energy = objective.Value(final_state);
   if (Mpi::Root())
   {
      out << std::scientific << std::setprecision(16)
          << "\nViscous Lagrangian kinetic-energy adjoint\n"
          << "  final time                       = " << final_time << '\n'
          << "  time integrator                  = CFL-adaptive "
          << (ode_solver_type == 4 ? "RK4" : "RK2Avg") << '\n'
          << "  terminal kinetic energy          = "
          << kinetic_energy << '\n'
          << "  initial position-gradient L2     = " << x_norm << '\n'
          << "  initial velocity-gradient L2     = " << v_norm << '\n'
          << "  initial energy-gradient L2       = " << e_norm << '\n';
   }

   if (visualization)
   {
      const char vishost[] = "localhost";
      constexpr int visport = 19916;
      constexpr int window_size = 500;

      // Show the forward result on the final mesh. Density is the standard
      // scalar solution field used to inspect the triple-point problem.
      ParGridFunction final_coordinates(&H1), final_density(&L2);
      final_coordinates.SetFromTrueDofs(final_state.x);
      H1.GetParMesh()->NewNodes(final_coordinates, false);
      hydro.ComputeDensity(final_density);
      socketstream final_socket;
      VisualizeField(final_socket, vishost, visport, final_density,
                     "Final density", 0, 0, window_size, window_size);

      // The gradient is with respect to the initial energy field, so display
      // it on the initial mesh rather than on the deformed final mesh.
      hydro.UpdateMesh(initial_state);
      hydro.ResetQuadratureData();
      socketstream gradient_socket;
      VisualizeField(gradient_socket, vishost, visport, gradient_e,
                     "Gradient of final kinetic energy with respect to "
                     "initial energy",
                     window_size + 10, 0, window_size, window_size);

      socketstream position_gradient_socket;
      VisualizeField(position_gradient_socket, vishost, visport, gradient_x,
                     "Gradient of final kinetic energy with respect to "
                     "initial position",
                     2 * (window_size + 10), 0, window_size, window_size,
                     true);
   }

   if (save_gradients)
   {
      H1.GetParMesh()->SaveAsOne("triple-point-adjoint.mesh");
      gradient_x.SaveAsOne("triple-point-initial-gradient-x.gf");
      gradient_v.SaveAsOne("triple-point-initial-gradient-v.gf");
      gradient_e.SaveAsOne("triple-point-initial-gradient-e.gf");
      if (Mpi::Root())
      {
         out << "  saved initial-gradient fields    = "
             << "triple-point-initial-gradient-{x,v,e}.gf\n";
      }
   }

   return std::isfinite(kinetic_energy) && std::isfinite(x_norm) &&
          std::isfinite(v_norm) && std::isfinite(e_norm);
}

} // namespace mfem::hydrodynamics
