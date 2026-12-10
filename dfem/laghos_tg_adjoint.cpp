// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#include "laghos_tg_adjoint.hpp"

#include "laghos_forward.hpp"
#include "laghos_qf.hpp"
#include "laghos_solver.hpp"
#include "laghos_tests.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <vector>

namespace mfem::hydrodynamics
{

namespace
{

using HydroState = AdjointState;

struct RK2AvgStepData
{
   HydroState state, midpoint;
   Vector velocity_stage1, velocity_stage2;

   RK2AvgStepData(int h1_size, int l2_size) :
      state(h1_size, l2_size), midpoint(h1_size, l2_size),
      velocity_stage1(h1_size), velocity_stage2(h1_size) { }
};

struct RK4StepData
{
   HydroState stage1, stage2, stage3, stage4;

   RK4StepData(int h1_size, int l2_size) :
      stage1(h1_size, l2_size), stage2(h1_size, l2_size),
      stage3(h1_size, l2_size), stage4(h1_size, l2_size) { }
};

real_t GlobalSum(real_t local_value, MPI_Comm comm)
{
   real_t global_value = 0.0;
   MPI_Allreduce(&local_value, &global_value, 1,
                 MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
   return global_value;
}

real_t GlobalMax(real_t local_value, MPI_Comm comm)
{
   real_t global_value = 0.0;
   MPI_Allreduce(&local_value, &global_value, 1,
                 MPITypeMap<real_t>::mpi_type, MPI_MAX, comm);
   return global_value;
}

real_t Dot(const HydroState &a, const HydroState &b, MPI_Comm comm)
{
   return GlobalSum(a.x * b.x + a.v * b.v + a.e * b.e, comm);
}

real_t Norml2(const HydroState &a, MPI_Comm comm)
{
   return std::sqrt(Dot(a, a, comm));
}

real_t Norml2(const Vector &a, MPI_Comm comm)
{
   return std::sqrt(GlobalSum(a * a, comm));
}

real_t Normlinf(const Vector &a, MPI_Comm comm)
{
   return GlobalMax(a.Normlinf(), comm);
}

void Copy(const HydroState &source, HydroState &destination)
{
   destination.x = source.x;
   destination.v = source.v;
   destination.e = source.e;
}

void Add(const HydroState &a, real_t alpha, const HydroState &b,
         HydroState &result)
{
   add(a.x, alpha, b.x, result.x);
   add(a.v, alpha, b.v, result.v);
   add(a.e, alpha, b.e, result.e);
}

void AddInPlace(HydroState &a, real_t alpha, const HydroState &b)
{
   a.x.Add(alpha, b.x);
   a.v.Add(alpha, b.v);
   a.e.Add(alpha, b.e);
}

void ScaleCopy(real_t alpha, const HydroState &source, HydroState &destination)
{
   destination.x = source.x;
   destination.v = source.v;
   destination.e = source.e;
   destination.x *= alpha;
   destination.v *= alpha;
   destination.e *= alpha;
}

void SetZero(HydroState &state)
{
   state.x = 0.0;
   state.v = 0.0;
   state.e = 0.0;
}

} // namespace

class DifferentiableHydroModel
{
private:
   ParFiniteElementSpace &H1, &L2;
   const Array<int> &essential_velocity_tdofs;
   Vector rho0, initial_coordinates, material;

   DifferentiableOperator &momentum;
   DifferentiableOperator &energy;
   DifferentiableOperator &rk2avg_energy;
   DifferentiableOperator *source;
   DifferentiableOperator &objective;
   mutable Vector objective_values;

   ParBilinearForm velocity_mass, energy_mass;
   HypreParMatrix velocity_mass_matrix, energy_mass_matrix;
   mutable CGSolver velocity_mass_solver, energy_mass_solver;
   mutable HypreSmoother velocity_mass_preconditioner,
           energy_mass_preconditioner;

   MultiVector StateInputFields(const HydroState &state) const
   {
      // QDataInputs order in laghos_qf.hpp.
      return MultiVector{state.v, rho0, initial_coordinates, state.x,
                         material, state.e};
   }

   MultiVector SourceInputFields(const HydroState &state) const
   {
      return StateInputFields(state);
   }

   void SourceJvp(const HydroState &state, const HydroState &direction,
                  Vector &result) const
   {
      result = 0.0;
      if (!source) { return; }
      MultiVector inputs = SourceInputFields(state);
      for (auto field :
           {
              std::pair{COORDINATES, &HydroState::x},
              std::pair{VELOCITY, &HydroState::v},
              std::pair{INTERNAL_ENERGY, &HydroState::e}
           })
      {
         Vector part(result.Size());
         MultiVector output{part};
         source->GetDerivative(field.first, inputs)->Mult(
            direction.*field.second, output);
         result += part;
      }
   }

   void SourceVjp(const HydroState &state, Vector &output_lambda,
                  HydroState &state_lambda) const
   {
      if (!source) { return; }
      MultiVector inputs = SourceInputFields(state);
      MultiVector source_output_lambda{output_lambda};
      for (auto field :
           {
              std::pair{COORDINATES, &HydroState::x},
              std::pair{VELOCITY, &HydroState::v},
              std::pair{INTERNAL_ENERGY, &HydroState::e}
           })
      {
         Vector part((state_lambda.*field.second).Size());
         MultiVector output{part};
         source->GetDerivative(field.first, inputs)->MultTranspose(
            source_output_lambda, output);
         state_lambda.*field.second += part;
      }
   }

   MultiVector RK2AvgEnergyInputFields(const HydroState &state,
                                       const Vector &work_velocity) const
   {
      return MultiVector{state.v, rho0, initial_coordinates, state.x,
                         material, state.e, work_velocity};
   }

   MultiVector ObjectiveInputFields(const HydroState &state) const
   {
      return MultiVector{state.v, rho0, initial_coordinates};
   }

   void SolveVelocityMass(const Vector &rhs, Vector &solution) const
   {
      Vector constrained_rhs(rhs);
      constrained_rhs.SetSubVector(essential_velocity_tdofs, 0.0);
      solution = 0.0;
      velocity_mass_solver.Mult(constrained_rhs, solution);
      solution.SetSubVector(essential_velocity_tdofs, 0.0);
   }

   void SolveEnergyMass(const Vector &rhs, Vector &solution) const
   {
      solution = 0.0;
      energy_mass_solver.Mult(rhs, solution);
   }

public:
   DifferentiableHydroModel(ParFiniteElementSpace &h1,
                    ParFiniteElementSpace &l2,
                    const Array<int> &essential_tdofs,
                    Coefficient &rho0_coefficient,
                    const ParGridFunction &rho0_gf,
                    const ParGridFunction &material_gf,
                    const Vector &initial_x,
                    LagrangianHydroOperator &hydro) :
      H1(h1), L2(l2), essential_velocity_tdofs(essential_tdofs),
      rho0(L2.GetTrueVSize()),
      initial_coordinates(H1.GetTrueVSize()),
      material(material_gf.ParFESpace()->GetTrueVSize()),
      momentum(*hydro.momentum_mf), energy(*hydro.energy_mf),
      rk2avg_energy(*hydro.rk2avg_energy_mf),
      source(hydro.taylor_source ? hydro.taylor_source_mf.get() : nullptr),
      objective(*hydro.kinetic_energy_mf),
      objective_values(L2.GetTrueVSize()),
      velocity_mass(&H1), energy_mass(&L2),
      velocity_mass_solver(H1.GetComm()), energy_mass_solver(L2.GetComm()),
      velocity_mass_preconditioner(), energy_mass_preconditioner()
   {
      rho0_gf.GetTrueDofs(rho0);
      material_gf.GetTrueDofs(material);
      initial_coordinates = initial_x;
      objective.SetMultLevel(DifferentiableOperator::TVECTOR);

      velocity_mass.SetAssemblyLevel(AssemblyLevel::LEGACY);
      velocity_mass.AddDomainIntegrator(
         new VectorMassIntegrator(rho0_coefficient, &hydro.ir));
      velocity_mass.Assemble();
      velocity_mass.Finalize();
      velocity_mass.FormSystemMatrix(essential_velocity_tdofs,
                                     velocity_mass_matrix);

      energy_mass.SetAssemblyLevel(AssemblyLevel::LEGACY);
      energy_mass.AddDomainIntegrator(
         new MassIntegrator(rho0_coefficient, &hydro.ir));
      energy_mass.Assemble();
      energy_mass.Finalize();
      Array<int> no_essential_dofs;
      energy_mass.FormSystemMatrix(no_essential_dofs, energy_mass_matrix);

      velocity_mass_preconditioner.SetType(HypreSmoother::Jacobi, 1);
      velocity_mass_solver.SetPreconditioner(velocity_mass_preconditioner);
      velocity_mass_solver.SetOperator(velocity_mass_matrix);
      velocity_mass_solver.SetRelTol(1e-13);
      velocity_mass_solver.SetAbsTol(0.0);
      velocity_mass_solver.SetMaxIter(1000);
      velocity_mass_solver.SetPrintLevel(-1);
      velocity_mass_solver.iterative_mode = false;

      energy_mass_preconditioner.SetType(HypreSmoother::Jacobi, 1);
      energy_mass_solver.SetPreconditioner(energy_mass_preconditioner);
      energy_mass_solver.SetOperator(energy_mass_matrix);
      energy_mass_solver.SetRelTol(1e-13);
      energy_mass_solver.SetAbsTol(0.0);
      energy_mass_solver.SetMaxIter(1000);
      energy_mass_solver.SetPrintLevel(-1);
      energy_mass_solver.iterative_mode = false;
   }

   void Residual(const HydroState &state, Vector &momentum_value,
                 Vector &energy_value) const
   {
      MultiVector inputs = StateInputFields(state);
      MultiVector momentum_output{momentum_value};
      momentum.Mult(inputs, momentum_output);

      MultiVector energy_output{energy_value};
      energy.Mult(inputs, energy_output);

      if (source)
      {
         Vector source_value(L2.GetTrueVSize());
         MultiVector source_inputs = SourceInputFields(state);
         MultiVector source_output{source_value};
         source->Mult(source_inputs, source_output);
         energy_value += source_value;
      }
   }

   void Rhs(const HydroState &state, HydroState &rhs) const
   {
      Vector momentum_value(H1.GetTrueVSize());
      Vector energy_value(L2.GetTrueVSize());
      Residual(state, momentum_value, energy_value);

      rhs.x = state.v;
      momentum_value.Neg();
      SolveVelocityMass(momentum_value, rhs.v);
      SolveEnergyMass(energy_value, rhs.e);
   }

   // Used by RK4.
   void RhsJvp(const HydroState &state, const HydroState &direction,
               HydroState &result) const
   {
      Vector dmomentum(H1.GetTrueVSize());
      Vector denergy(L2.GetTrueVSize());
      dmomentum = 0.0;
      denergy = 0.0;

      MultiVector inputs = StateInputFields(state);
      for (auto field :
           {
              std::pair{COORDINATES, &HydroState::x},
              std::pair{VELOCITY, &HydroState::v},
              std::pair{INTERNAL_ENERGY, &HydroState::e}
           })
      {
         Vector momentum_part(dmomentum.Size());
         MultiVector momentum_output{momentum_part};
         momentum.GetDerivative(field.first, inputs)->Mult(
            direction.*field.second, momentum_output);
         dmomentum += momentum_part;

         Vector energy_part(denergy.Size());
         MultiVector energy_output{energy_part};
         energy.GetDerivative(field.first, inputs)->Mult(
            direction.*field.second, energy_output);
         denergy += energy_part;
      }

      Vector dsource(L2.GetTrueVSize());
      SourceJvp(state, direction, dsource);
      denergy += dsource;

      result.x = direction.v;
      dmomentum.Neg();
      SolveVelocityMass(dmomentum, result.v);
      SolveEnergyMass(denergy, result.e);
   }

   // Used by RK4.
   void RhsVjp(const HydroState &state, const HydroState &rate_lambda,
               HydroState &state_lambda) const
   {
      Vector momentum_lambda(H1.GetTrueVSize());
      Vector energy_lambda(L2.GetTrueVSize());
      SolveVelocityMass(rate_lambda.v, momentum_lambda);
      momentum_lambda.Neg();
      SolveEnergyMass(rate_lambda.e, energy_lambda);

      SetZero(state_lambda);
      MultiVector inputs = StateInputFields(state);
      MultiVector momentum_output_lambda{momentum_lambda};
      MultiVector energy_output_lambda{energy_lambda};
      for (auto field :
           {
              std::pair{COORDINATES, &HydroState::x},
              std::pair{VELOCITY, &HydroState::v},
              std::pair{INTERNAL_ENERGY, &HydroState::e}
           })
      {
         Vector momentum_part((state_lambda.*field.second).Size());
         MultiVector momentum_output{momentum_part};
         momentum.GetDerivative(field.first, inputs)->MultTranspose(
            momentum_output_lambda, momentum_output);
         state_lambda.*field.second += momentum_part;

         Vector energy_part((state_lambda.*field.second).Size());
         MultiVector energy_output{energy_part};
         energy.GetDerivative(field.first, inputs)->MultTranspose(
            energy_output_lambda, energy_output);
         state_lambda.*field.second += energy_part;
      }

      SourceVjp(state, energy_lambda, state_lambda);

      state_lambda.v += rate_lambda.x;
      state_lambda.v.SetSubVector(essential_velocity_tdofs, 0.0);
   }

   void VelocityRate(const HydroState &state, Vector &rate) const
   {
      Vector momentum_value(H1.GetTrueVSize());
      MultiVector inputs = StateInputFields(state);
      MultiVector output{momentum_value};
      momentum.Mult(inputs, output);
      momentum_value.Neg();
      SolveVelocityMass(momentum_value, rate);
   }

   // Used by RK2avg.
   void VelocityJvp(const HydroState &state, const HydroState &direction,
                    Vector &result) const
   {
      Vector dmomentum(H1.GetTrueVSize());
      dmomentum = 0.0;
      MultiVector inputs = StateInputFields(state);
      for (auto field :
           {
              std::pair{COORDINATES, &HydroState::x},
              std::pair{VELOCITY, &HydroState::v},
              std::pair{INTERNAL_ENERGY, &HydroState::e}
           })
      {
         Vector part(dmomentum.Size());
         MultiVector output{part};
         momentum.GetDerivative(field.first, inputs)->Mult(
            direction.*field.second, output);
         dmomentum += part;
      }
      dmomentum.Neg();
      SolveVelocityMass(dmomentum, result);
   }

   // Used by RK2avg.
   void VelocityVjp(const HydroState &state, const Vector &rate_lambda,
                    HydroState &state_lambda) const
   {
      Vector momentum_lambda(H1.GetTrueVSize());
      SolveVelocityMass(rate_lambda, momentum_lambda);
      momentum_lambda.Neg();
      MultiVector inputs = StateInputFields(state);
      MultiVector output_lambda{momentum_lambda};
      for (auto field :
           {
              std::pair{COORDINATES, &HydroState::x},
              std::pair{VELOCITY, &HydroState::v},
              std::pair{INTERNAL_ENERGY, &HydroState::e}
           })
      {
         Vector part((state_lambda.*field.second).Size());
         MultiVector output{part};
         momentum.GetDerivative(field.first, inputs)->MultTranspose(
            output_lambda, output);
         state_lambda.*field.second += part;
      }
   }

   void EnergyRate(const HydroState &state, const Vector &work_velocity,
                   Vector &rate) const
   {
      Vector energy_value(L2.GetTrueVSize());
      MultiVector energy_inputs =
         RK2AvgEnergyInputFields(state, work_velocity);
      MultiVector energy_output{energy_value};
      rk2avg_energy.Mult(energy_inputs, energy_output);

      if (source)
      {
         Vector source_value(L2.GetTrueVSize());
         MultiVector source_inputs = SourceInputFields(state);
         MultiVector source_output{source_value};
         source->Mult(source_inputs, source_output);
         energy_value += source_value;
      }
      SolveEnergyMass(energy_value, rate);
   }

   // Used by RK2avg.
   void EnergyJvp(const HydroState &state, const Vector &work_velocity,
                  const HydroState &state_direction,
                  const Vector &work_velocity_direction,
                  Vector &result) const
   {
      Vector denergy(L2.GetTrueVSize());
      denergy = 0.0;
      MultiVector inputs = RK2AvgEnergyInputFields(state, work_velocity);
      for (auto field :
           {
              std::pair{COORDINATES, &HydroState::x},
              std::pair{VELOCITY, &HydroState::v},
              std::pair{INTERNAL_ENERGY, &HydroState::e}
           })
      {
         Vector part(denergy.Size());
         MultiVector output{part};
         rk2avg_energy.GetDerivative(field.first, inputs)->Mult(
            state_direction.*field.second, output);
         denergy += part;
      }
      {
         Vector part(denergy.Size());
         MultiVector output{part};
         rk2avg_energy.GetDerivative(RK2AVG_VELOCITY, inputs)->Mult(
            work_velocity_direction, output);
         denergy += part;
      }

      Vector dsource(L2.GetTrueVSize());
      SourceJvp(state, state_direction, dsource);
      denergy += dsource;
      SolveEnergyMass(denergy, result);
   }

   // Used by RK2avg.
   void EnergyVjp(const HydroState &state, const Vector &work_velocity,
                  const Vector &rate_lambda, HydroState &state_lambda,
                  Vector &work_velocity_lambda) const
   {
      Vector energy_lambda(L2.GetTrueVSize());
      SolveEnergyMass(rate_lambda, energy_lambda);
      MultiVector energy_output_lambda{energy_lambda};
      MultiVector inputs = RK2AvgEnergyInputFields(state, work_velocity);

      Vector work_part(work_velocity.Size());
      MultiVector work_output{work_part};
      rk2avg_energy.GetDerivative(RK2AVG_VELOCITY, inputs)->MultTranspose(
         energy_output_lambda, work_output);
      work_velocity_lambda += work_part;
      for (auto field :
           {
              std::pair{COORDINATES, &HydroState::x},
              std::pair{VELOCITY, &HydroState::v},
              std::pair{INTERNAL_ENERGY, &HydroState::e}
           })
      {
         Vector part((state_lambda.*field.second).Size());
         MultiVector output{part};
         rk2avg_energy.GetDerivative(field.first, inputs)->MultTranspose(
            energy_output_lambda, output);
         state_lambda.*field.second += part;
      }

      SourceVjp(state, energy_lambda, state_lambda);
   }

   void RK2AvgStep(const HydroState &state, real_t dt,
                   RK2AvgStepData &step, HydroState &next) const
   {
      const real_t half_dt = 0.5 * dt;
      Copy(state, step.state);

      Vector acceleration1(H1.GetTrueVSize());
      Vector energy_rate1(L2.GetTrueVSize());
      VelocityRate(state, acceleration1);
      add(state.v, half_dt, acceleration1, step.velocity_stage1);
      EnergyRate(state, step.velocity_stage1, energy_rate1);
      add(state.x, half_dt, step.velocity_stage1, step.midpoint.x);
      add(state.v, half_dt, acceleration1, step.midpoint.v);
      add(state.e, half_dt, energy_rate1, step.midpoint.e);

      Vector acceleration2(H1.GetTrueVSize());
      Vector energy_rate2(L2.GetTrueVSize());
      VelocityRate(step.midpoint, acceleration2);
      add(state.v, half_dt, acceleration2, step.velocity_stage2);
      EnergyRate(step.midpoint, step.velocity_stage2, energy_rate2);
      add(state.x, dt, step.velocity_stage2, next.x);
      add(state.v, dt, acceleration2, next.v);
      add(state.e, dt, energy_rate2, next.e);
   }

   void RK2AvgJvp(const RK2AvgStepData &step,
                  const HydroState &direction, real_t dt,
                  HydroState &direction_next) const
   {
      const real_t half_dt = 0.5 * dt;
      Vector acceleration1_direction(H1.GetTrueVSize());
      Vector velocity1_direction(H1.GetTrueVSize());
      Vector energy1_direction(L2.GetTrueVSize());
      VelocityJvp(step.state, direction, acceleration1_direction);
      add(direction.v, half_dt, acceleration1_direction,
          velocity1_direction);
      EnergyJvp(step.state, step.velocity_stage1, direction,
                velocity1_direction, energy1_direction);

      HydroState midpoint_direction(H1.GetTrueVSize(), L2.GetTrueVSize());
      add(direction.x, half_dt, velocity1_direction, midpoint_direction.x);
      add(direction.v, half_dt, acceleration1_direction,
          midpoint_direction.v);
      add(direction.e, half_dt, energy1_direction, midpoint_direction.e);

      Vector acceleration2_direction(H1.GetTrueVSize());
      Vector velocity2_direction(H1.GetTrueVSize());
      Vector energy2_direction(L2.GetTrueVSize());
      VelocityJvp(step.midpoint, midpoint_direction,
                  acceleration2_direction);
      add(direction.v, half_dt, acceleration2_direction,
          velocity2_direction);
      EnergyJvp(step.midpoint, step.velocity_stage2, midpoint_direction,
                velocity2_direction, energy2_direction);

      add(direction.x, dt, velocity2_direction, direction_next.x);
      add(direction.v, dt, acceleration2_direction, direction_next.v);
      add(direction.e, dt, energy2_direction, direction_next.e);
   }

   /// Backpropagate lambda_next through one complete RK2Avg step.
   void ComputeLambda(const RK2AvgStepData &step,
                      const HydroState &lambda_next, real_t dt,
                      HydroState &lambda) const
   {
      const real_t half_dt = 0.5 * dt;
      Copy(lambda_next, lambda);

      Vector velocity2_lambda(lambda_next.x);
      velocity2_lambda *= dt;
      Vector acceleration2_lambda(lambda_next.v);
      acceleration2_lambda *= dt;
      Vector energy2_lambda(lambda_next.e);
      energy2_lambda *= dt;

      HydroState midpoint_lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
      midpoint_lambda.x = 0.0;
      midpoint_lambda.v = 0.0;
      midpoint_lambda.e = 0.0;
      EnergyVjp(step.midpoint, step.velocity_stage2, energy2_lambda,
                midpoint_lambda, velocity2_lambda);
      lambda.v += velocity2_lambda;
      acceleration2_lambda.Add(half_dt, velocity2_lambda);
      VelocityVjp(step.midpoint, acceleration2_lambda, midpoint_lambda);
      midpoint_lambda.v.SetSubVector(essential_velocity_tdofs, 0.0);

      AddInPlace(lambda, 1.0, midpoint_lambda);
      Vector velocity1_lambda(midpoint_lambda.x);
      velocity1_lambda *= half_dt;
      Vector acceleration1_lambda(midpoint_lambda.v);
      acceleration1_lambda *= half_dt;
      Vector energy1_lambda(midpoint_lambda.e);
      energy1_lambda *= half_dt;

      EnergyVjp(step.state, step.velocity_stage1, energy1_lambda,
                lambda, velocity1_lambda);
      lambda.v += velocity1_lambda;
      acceleration1_lambda.Add(half_dt, velocity1_lambda);
      VelocityVjp(step.state, acceleration1_lambda, lambda);
      lambda.v.SetSubVector(essential_velocity_tdofs, 0.0);
   }

   void RK4Step(const HydroState &state, real_t dt,
                RK4StepData &step, HydroState &next) const
   {
      const real_t half_dt = 0.5 * dt;
      Copy(state, step.stage1);

      HydroState rate1(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState rate2(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState rate3(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState rate4(H1.GetTrueVSize(), L2.GetTrueVSize());
      Rhs(step.stage1, rate1);
      Add(state, half_dt, rate1, step.stage2);
      Rhs(step.stage2, rate2);
      Add(state, half_dt, rate2, step.stage3);
      Rhs(step.stage3, rate3);
      Add(state, dt, rate3, step.stage4);
      Rhs(step.stage4, rate4);

      Copy(state, next);
      AddInPlace(next, dt / 6.0, rate1);
      AddInPlace(next, dt / 3.0, rate2);
      AddInPlace(next, dt / 3.0, rate3);
      AddInPlace(next, dt / 6.0, rate4);
   }

   void RK4Jvp(const RK4StepData &step, const HydroState &direction,
               real_t dt, HydroState &direction_next) const
   {
      const real_t half_dt = 0.5 * dt;
      HydroState rate1_direction(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState rate2_direction(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState rate3_direction(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState rate4_direction(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState stage2_direction(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState stage3_direction(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState stage4_direction(H1.GetTrueVSize(), L2.GetTrueVSize());

      RhsJvp(step.stage1, direction, rate1_direction);
      Add(direction, half_dt, rate1_direction, stage2_direction);
      RhsJvp(step.stage2, stage2_direction, rate2_direction);
      Add(direction, half_dt, rate2_direction, stage3_direction);
      RhsJvp(step.stage3, stage3_direction, rate3_direction);
      Add(direction, dt, rate3_direction, stage4_direction);
      RhsJvp(step.stage4, stage4_direction, rate4_direction);

      Copy(direction, direction_next);
      AddInPlace(direction_next, dt / 6.0, rate1_direction);
      AddInPlace(direction_next, dt / 3.0, rate2_direction);
      AddInPlace(direction_next, dt / 3.0, rate3_direction);
      AddInPlace(direction_next, dt / 6.0, rate4_direction);
   }

   /// Backpropagate through one classical RK4 step. When supplied, the four
   /// running gradients are evaluated at the RK stages and are incorporated
   /// with the RK4 quadrature weights.
   void ComputeRK4Lambda(const RK4StepData &step,
                         const HydroState &lambda_next, real_t dt,
                         const std::vector<HydroState> *running_gradients,
                         HydroState &lambda) const
   {
      const real_t half_dt = 0.5 * dt;
      Copy(lambda_next, lambda);

      HydroState rate1_lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState rate2_lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState rate3_lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState rate4_lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
      ScaleCopy(dt / 6.0, lambda_next, rate1_lambda);
      ScaleCopy(dt / 3.0, lambda_next, rate2_lambda);
      ScaleCopy(dt / 3.0, lambda_next, rate3_lambda);
      ScaleCopy(dt / 6.0, lambda_next, rate4_lambda);

      HydroState stage1_lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState stage2_lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState stage3_lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState stage4_lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
      if (running_gradients)
      {
         ScaleCopy(dt / 6.0, (*running_gradients)[0], stage1_lambda);
         ScaleCopy(dt / 3.0, (*running_gradients)[1], stage2_lambda);
         ScaleCopy(dt / 3.0, (*running_gradients)[2], stage3_lambda);
         ScaleCopy(dt / 6.0, (*running_gradients)[3], stage4_lambda);
      }
      else
      {
         SetZero(stage1_lambda);
         SetZero(stage2_lambda);
         SetZero(stage3_lambda);
         SetZero(stage4_lambda);
      }

      HydroState rhs_lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
      RhsVjp(step.stage4, rate4_lambda, rhs_lambda);
      AddInPlace(stage4_lambda, 1.0, rhs_lambda);
      AddInPlace(lambda, 1.0, stage4_lambda);
      AddInPlace(rate3_lambda, dt, stage4_lambda);

      RhsVjp(step.stage3, rate3_lambda, rhs_lambda);
      AddInPlace(stage3_lambda, 1.0, rhs_lambda);
      AddInPlace(lambda, 1.0, stage3_lambda);
      AddInPlace(rate2_lambda, half_dt, stage3_lambda);

      RhsVjp(step.stage2, rate2_lambda, rhs_lambda);
      AddInPlace(stage2_lambda, 1.0, rhs_lambda);
      AddInPlace(lambda, 1.0, stage2_lambda);
      AddInPlace(rate1_lambda, half_dt, stage2_lambda);

      RhsVjp(step.stage1, rate1_lambda, rhs_lambda);
      AddInPlace(stage1_lambda, 1.0, rhs_lambda);
      AddInPlace(lambda, 1.0, stage1_lambda);
      lambda.v.SetSubVector(essential_velocity_tdofs, 0.0);
   }

   real_t Objective(const HydroState &state) const
   {
      MultiVector inputs = ObjectiveInputFields(state);
      MultiVector output{objective_values};
      objective.Mult(inputs, output);
      const real_t local_value = objective_values.Sum();
      real_t value = 0.0;
      MPI_Allreduce(&local_value, &value, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, H1.GetComm());
      return value;
   }

   void ObjectiveGradient(const HydroState &state, HydroState &gradient) const
   {
      gradient.x = 0.0;
      gradient.v = 0.0;
      gradient.e = 0.0;

      MultiVector inputs = ObjectiveInputFields(state);
      Vector objective_lambda(L2.GetTrueVSize());
      objective_lambda = 1.0;
      MultiVector output_lambda{objective_lambda};
      MultiVector gradient_output{gradient.v};
      objective.GetDerivative(VELOCITY, inputs)->MultTranspose(
         output_lambda, gradient_output);
      gradient.v.SetSubVector(essential_velocity_tdofs, 0.0);
   }

   void ConstrainVelocity(HydroState &state) const
   {
      state.v.SetSubVector(essential_velocity_tdofs, 0.0);
   }

   void ForwardTrajectory(const HydroState &initial,
                          const std::vector<real_t> &step_sizes,
                          std::vector<HydroState> &states,
                          std::vector<RK2AvgStepData> &steps) const
   {
      const int num_steps = static_cast<int>(step_sizes.size());
      MFEM_VERIFY(num_steps > 0, "number of time steps must be positive");
      states.clear();
      states.reserve(num_steps + 1);
      steps.clear();
      steps.reserve(num_steps);
      for (int n = 0; n <= num_steps; n++)
      {
         states.emplace_back(H1.GetTrueVSize(), L2.GetTrueVSize());
      }
      for (int n = 0; n < num_steps; n++)
      {
         steps.emplace_back(H1.GetTrueVSize(), L2.GetTrueVSize());
      }
      Copy(initial, states[0]);

      for (int n = 0; n < num_steps; n++)
      {
         MFEM_VERIFY(step_sizes[n] > 0.0,
                     "RK2Avg time steps must be positive");
         RK2AvgStep(states[n], step_sizes[n], steps[n], states[n + 1]);
      }
   }

   void ForwardRK4Trajectory(const HydroState &initial,
                             const std::vector<real_t> &step_sizes,
                             std::vector<HydroState> &states,
                             std::vector<RK4StepData> &steps) const
   {
      const int num_steps = static_cast<int>(step_sizes.size());
      MFEM_VERIFY(num_steps > 0, "number of time steps must be positive");
      states.clear();
      states.reserve(num_steps + 1);
      steps.clear();
      steps.reserve(num_steps);
      for (int n = 0; n <= num_steps; n++)
      {
         states.emplace_back(H1.GetTrueVSize(), L2.GetTrueVSize());
      }
      for (int n = 0; n < num_steps; n++)
      {
         steps.emplace_back(H1.GetTrueVSize(), L2.GetTrueVSize());
      }
      Copy(initial, states[0]);
      for (int n = 0; n < num_steps; n++)
      {
         MFEM_VERIFY(step_sizes[n] > 0.0,
                     "RK4 time steps must be positive");
         RK4Step(states[n], step_sizes[n], steps[n], states[n + 1]);
      }
   }

   real_t RK4TrajectoryObjective(const HydroState &initial,
                                 const std::vector<real_t> &step_sizes) const
   {
      std::vector<HydroState> states;
      std::vector<RK4StepData> steps;
      ForwardRK4Trajectory(initial, step_sizes, states, steps);
      return Objective(states.back());
   }

   real_t RK4TrajectoryObjectiveWithRunning(const HydroState &initial,
                                             const std::vector<real_t> &step_sizes) const
   {
      std::vector<HydroState> states;
      std::vector<RK4StepData> steps;
      ForwardRK4Trajectory(initial, step_sizes, states, steps);
      real_t value = Objective(states.back());
      for (int n = 0; n < static_cast<int>(steps.size()); n++)
      {
         const RK4StepData &step = steps[n];
         value += step_sizes[n] * (Objective(step.stage1) / 6.0 +
                                   Objective(step.stage2) / 3.0 +
                                   Objective(step.stage3) / 3.0 +
                                   Objective(step.stage4) / 6.0);
      }
      return value;
   }

   real_t TrajectoryObjective(const HydroState &initial,
                              const std::vector<real_t> &step_sizes) const
   {
      std::vector<HydroState> states;
      std::vector<RK2AvgStepData> steps;
      ForwardTrajectory(initial, step_sizes, states, steps);
      return Objective(states.back());
   }

   real_t TrajectoryObjectiveWithRunning(const HydroState &initial,
                                         const std::vector<real_t> &step_sizes) const
   {
      std::vector<HydroState> states;
      std::vector<RK2AvgStepData> steps;
      ForwardTrajectory(initial, step_sizes, states, steps);
      real_t value = Objective(states.back());
      for (int n = 0; n < static_cast<int>(step_sizes.size()); n++)
      {
         value += 0.5 * step_sizes[n] *
                  (Objective(states[n]) + Objective(states[n + 1]));
      }
      return value;
   }
};

namespace
{

void ExtractTrueState(ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
                      const Vector &state, HydroState &true_state)
{
   ParGridFunction x(&H1), v(&H1), e(&L2);
   Vector &monolithic_state = const_cast<Vector &>(state);
   const int h1_size = H1.GetVSize();
   x.MakeRef(&H1, monolithic_state, 0);
   v.MakeRef(&H1, monolithic_state, h1_size);
   e.MakeRef(&L2, monolithic_state, 2 * h1_size);
   x.SyncAliasMemory(monolithic_state);
   v.SyncAliasMemory(monolithic_state);
   e.SyncAliasMemory(monolithic_state);
   x.GetTrueDofs(true_state.x);
   v.GetTrueDofs(true_state.v);
   e.GetTrueDofs(true_state.e);
}

void SetLocalState(ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
                   const HydroState &true_state, Vector &state)
{
   ParGridFunction x(&H1), v(&H1), e(&L2);
   x.MakeRef(&H1, state, 0);
   v.MakeRef(&H1, state, H1.GetVSize());
   e.MakeRef(&L2, state, 2 * H1.GetVSize());
   x.SetFromTrueDofs(true_state.x);
   v.SetFromTrueDofs(true_state.v);
   e.SetFromTrueDofs(true_state.e);
   x.SyncAliasMemory(state);
   v.SyncAliasMemory(state);
   e.SyncAliasMemory(state);
}

struct AdaptiveTrajectory
{
   std::vector<HydroState> states;
   std::vector<real_t> times;
   std::vector<real_t> step_sizes;
   real_t initial_dt = 0.0;
   int repetitions = 0;
};

void RestoreReferenceMesh(const BlockVector &initial_state,
                          LagrangianHydroOperator &hydro)
{
   hydro.UpdateMesh(initial_state);
   hydro.ResetQuadratureData();
}

AdaptiveTrajectory ProductionAdaptiveTrajectory(ParFiniteElementSpace &H1,
                                                ParFiniteElementSpace &L2,
                                                const BlockVector &initial_state,
                                                LagrangianHydroOperator &hydro,
                                                AdjointODESolver &solver,
                                                real_t final_time,
                                                HydroState &final_state,
                                                const AdjointStepCallback &accepted_step_callback)
{
   MFEM_VERIFY(final_time > 0.0, "final time must be positive");
   AdaptiveTrajectory trajectory;
   BlockVector state(initial_state);
   const int h1_size = H1.GetVSize();
   ParGridFunction position(&H1), velocity(&H1), energy(&L2), density(&L2);
   position.MakeRef(&H1, state, 0);
   velocity.MakeRef(&H1, state, h1_size);
   energy.MakeRef(&L2, state, 2 * h1_size);
   position.SyncAliasMemory(state);
   velocity.SyncAliasMemory(state);
   energy.SyncAliasMemory(state);

   solver.Init(hydro);
   LaghosResults results;
   real_t time = 0.0, dt = 0.0;
   const int status = ForwardPropagate(
                         state, solver, hydro, *H1.GetParMesh(), position,
                         velocity, energy, density, final_time,
                         solver.Type(), 0, 0,
                         std::numeric_limits<int>::max(), nullptr, nullptr,
                         nullptr, nullptr, &results, false, time, dt,
                         accepted_step_callback);
   MFEM_VERIFY(status == 0, "the production forward propagation failed");
   MFEM_VERIFY(!results.history.empty(),
               "the production forward propagation took no steps");

   trajectory.initial_dt = results.dt_init;
   trajectory.repetitions = results.repeats;
   trajectory.times.reserve(results.history.size() + 1);
   trajectory.step_sizes.reserve(results.history.size());
   trajectory.times.push_back(0.0);
   for (const LaghosResults::Step &step : results.history)
   {
      trajectory.times.push_back(step.t);
      trajectory.step_sizes.push_back(step.dt);
   }
   ExtractTrueState(H1, L2, state, final_state);

   // The production solve leaves the mesh at its final coordinates.
   RestoreReferenceMesh(initial_state, hydro);
   hydro.ResetTimeStepEstimate();
   return trajectory;
}

void LoadRecordedTrajectory(ParFiniteElementSpace &H1,
                            ParFiniteElementSpace &L2,
                            const std::vector<AdjointODESolver::StepDataPtr> &recorded,
                            AdaptiveTrajectory &trajectory)
{
   const int num_steps = static_cast<int>(trajectory.step_sizes.size());
   MFEM_VERIFY(static_cast<int>(recorded.size()) == num_steps,
               "the adjoint solver did not record every accepted step");

   trajectory.states.clear();
   trajectory.states.reserve(num_steps + 1);
   for (int n = 0; n <= num_steps; n++)
   {
      trajectory.states.emplace_back(H1.GetTrueVSize(), L2.GetTrueVSize());
   }
   ExtractTrueState(H1, L2, recorded.front()->state, trajectory.states[0]);
   for (int n = 0; n < num_steps; n++)
   {
      MFEM_VERIFY(recorded[n]->time == trajectory.times[n] &&
                  recorded[n]->dt == trajectory.step_sizes[n],
                  "recorded step does not match the accepted schedule");
      ExtractTrueState(H1, L2, recorded[n]->next,
                       trajectory.states[n + 1]);
   }
}

// Replay the accepted dFEM schedule from a restored checkpoint. Rejected
// attempts are absent from the logical trajectory and are never replayed.
class DifferentiableStatePropagator : public StatePropagator
{
private:
   ODECheckpointer &checkpoints;
   ParFiniteElementSpace &H1, &L2;
   DifferentiableHydroModel &model;
   AdjointODESolver &solver;
   const std::vector<real_t> &times, &step_sizes;

public:
   DifferentiableStatePropagator(
      ODECheckpointer &checkpoints_, ParFiniteElementSpace &h1,
      ParFiniteElementSpace &l2, DifferentiableHydroModel &model_,
      AdjointODESolver &solver_,
      const std::vector<real_t> &times_,
      const std::vector<real_t> &step_sizes_) :
      checkpoints(checkpoints_), H1(h1), L2(l2), model(model_),
      solver(solver_), times(times_), step_sizes(step_sizes_) { }

   void Advance(StateId from, StateId to) override
   {
      MFEM_VERIFY(from >= StateId{0} && to >= from &&
                  checkpoints.CurrentState() == from,
                  "invalid dFEM transition from " << from << " to " << to);
      auto parameters = checkpoints.GetStateParameters();
      MFEM_VERIFY(parameters.time && parameters.dt,
                  "dFEM propagation requires time and dt");

      HydroState state(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState next(H1.GetTrueVSize(), L2.GetTrueVSize());
      ExtractTrueState(H1, L2, checkpoints.GetVector(), state);
      for (StateId position = from; position < to; ++position)
      {
         const int n = static_cast<int>(position.value);
         MFEM_VERIFY(n >= 0 && n < static_cast<int>(step_sizes.size()),
                     "dFEM replay step is outside the accepted schedule");
         solver.Replay(model, state, step_sizes[n], next);
         Copy(next, state);
         SetLocalState(H1, L2, state, checkpoints.GetVector());
         checkpoints.SetCurrentState(position + 1);
         *parameters.time = times[n + 1];
         *parameters.dt = n + 1 < static_cast<int>(step_sizes.size()) ?
                          step_sizes[n + 1] : step_sizes.back();
      }
   }
};

} // namespace

} // namespace mfem::hydrodynamics

namespace mfem
{

namespace
{

hydrodynamics::RK2AvgStepData ConvertRK2AvgStep(const RK2AvgSolver::StepData &local,
                                                ParFiniteElementSpace &H1,
                                                ParFiniteElementSpace &L2)
{
   hydrodynamics::RK2AvgStepData step(H1.GetTrueVSize(), L2.GetTrueVSize());
   hydrodynamics::ExtractTrueState(H1, L2, local.state, step.state);
   hydrodynamics::ExtractTrueState(H1, L2, local.midpoint, step.midpoint);
   ParGridFunction work_velocity(&H1);
   work_velocity = local.velocity_stage1;
   work_velocity.GetTrueDofs(step.velocity_stage1);
   work_velocity = local.velocity_stage2;
   work_velocity.GetTrueDofs(step.velocity_stage2);
   return step;
}

hydrodynamics::RK4StepData ConvertRK4Step(const AdjointRK4Solver::StepData &local,
                                          ParFiniteElementSpace &H1,
                                          ParFiniteElementSpace &L2)
{
   hydrodynamics::RK4StepData step(H1.GetTrueVSize(), L2.GetTrueVSize());
   hydrodynamics::ExtractTrueState(H1, L2, local.state, step.stage1);
   hydrodynamics::ExtractTrueState(H1, L2, local.stage2, step.stage2);
   hydrodynamics::ExtractTrueState(H1, L2, local.stage3, step.stage3);
   hydrodynamics::ExtractTrueState(H1, L2, local.stage4, step.stage4);
   return step;
}

} // namespace

void RK2AvgSolver::Replay(hydrodynamics::DifferentiableHydroModel &model,
                          const hydrodynamics::AdjointState &state, real_t dt,
                          hydrodynamics::AdjointState &next) const
{
   hydrodynamics::RK2AvgStepData step(state.x.Size(), state.e.Size());
   model.RK2AvgStep(state, dt, step, next);
}

void RK2AvgSolver::PropagateTangent(const AdjointODESolver::StepData &base_step,
                                    hydrodynamics::DifferentiableHydroModel &model,
                                    const hydrodynamics::AdjointState &direction,
                                    hydrodynamics::AdjointState &direction_next) const
{
   const auto &local = dynamic_cast<const RK2AvgSolver::StepData &>(base_step);
   const auto step = ConvertRK2AvgStep(local, hydro_oper->H1, hydro_oper->L2);
   model.RK2AvgJvp(step, direction, local.dt, direction_next);
}

void RK2AvgSolver::Backpropagate(const AdjointODESolver::StepData &base_step,
                                 hydrodynamics::DifferentiableHydroModel &model,
                                 const hydrodynamics::AdjointObjectiveGradient &running_gradient,
                                 const hydrodynamics::AdjointState &lambda_next,
                                 hydrodynamics::AdjointState &lambda) const
{
   const auto &local = dynamic_cast<const RK2AvgSolver::StepData &>(base_step);
   const auto step = ConvertRK2AvgStep(local, hydro_oper->H1, hydro_oper->L2);
   hydrodynamics::AdjointState adjusted(lambda_next.x.Size(),
                                        lambda_next.e.Size());
   hydrodynamics::Copy(lambda_next, adjusted);
   if (running_gradient)
   {
      hydrodynamics::AdjointState next(lambda_next.x.Size(),
                                      lambda_next.e.Size());
      hydrodynamics::AdjointState gradient(lambda_next.x.Size(),
                                          lambda_next.e.Size());
      hydrodynamics::ExtractTrueState(hydro_oper->H1, hydro_oper->L2,
                                     local.next, next);
      running_gradient(next, local.time + local.dt, gradient);
      model.ConstrainVelocity(gradient);
      hydrodynamics::AddInPlace(adjusted, 0.5 * local.dt, gradient);
   }

   model.ComputeLambda(step, adjusted, local.dt, lambda);
   if (running_gradient)
   {
      hydrodynamics::AdjointState gradient(lambda_next.x.Size(),
                                          lambda_next.e.Size());
      running_gradient(step.state, local.time, gradient);
      model.ConstrainVelocity(gradient);
      hydrodynamics::AddInPlace(lambda, 0.5 * local.dt, gradient);
   }
}

real_t RK2AvgSolver::TrajectoryObjective(hydrodynamics::DifferentiableHydroModel &model,
                                         const hydrodynamics::AdjointState &initial,
                                         const std::vector<real_t> &step_sizes,
                                         bool include_running_objective) const
{
   return include_running_objective ?
          model.TrajectoryObjectiveWithRunning(initial, step_sizes) :
          model.TrajectoryObjective(initial, step_sizes);
}

void AdjointRK4Solver::Replay(hydrodynamics::DifferentiableHydroModel &model,
                              const hydrodynamics::AdjointState &state,
                              real_t dt,
                              hydrodynamics::AdjointState &next) const
{
   hydrodynamics::RK4StepData step(state.x.Size(), state.e.Size());
   model.RK4Step(state, dt, step, next);
}

void AdjointRK4Solver::PropagateTangent(const AdjointODESolver::StepData &base_step,
                                        hydrodynamics::DifferentiableHydroModel &model,
                                        const hydrodynamics::AdjointState &direction,
                                        hydrodynamics::AdjointState &direction_next) const
{
   const auto &local = dynamic_cast<const AdjointRK4Solver::StepData &>(
                          base_step);
   const auto step = ConvertRK4Step(local, hydro_oper->H1, hydro_oper->L2);
   model.RK4Jvp(step, direction, local.dt, direction_next);
}

void AdjointRK4Solver::Backpropagate(const AdjointODESolver::StepData &base_step,
                                     hydrodynamics::DifferentiableHydroModel &model,
                                     const hydrodynamics::AdjointObjectiveGradient &running_gradient,
                                     const hydrodynamics::AdjointState &lambda_next,
                                     hydrodynamics::AdjointState &lambda) const
{
   const auto &local = dynamic_cast<const AdjointRK4Solver::StepData &>(
                          base_step);
   const auto step = ConvertRK4Step(local, hydro_oper->H1, hydro_oper->L2);
   std::vector<hydrodynamics::AdjointState> gradients;
   const std::vector<hydrodynamics::AdjointState> *gradient_ptr = nullptr;
   if (running_gradient)
   {
      gradients.reserve(4);
      for (int i = 0; i < 4; i++)
      {
         gradients.emplace_back(lambda_next.x.Size(), lambda_next.e.Size());
      }
      running_gradient(step.stage1, local.time, gradients[0]);
      running_gradient(step.stage2, local.time + 0.5 * local.dt,
                       gradients[1]);
      running_gradient(step.stage3, local.time + 0.5 * local.dt,
                       gradients[2]);
      running_gradient(step.stage4, local.time + local.dt, gradients[3]);
      for (auto &gradient : gradients) { model.ConstrainVelocity(gradient); }
      gradient_ptr = &gradients;
   }
   model.ComputeRK4Lambda(step, lambda_next, local.dt, gradient_ptr, lambda);
}

real_t AdjointRK4Solver::TrajectoryObjective(hydrodynamics::DifferentiableHydroModel &model,
                                             const hydrodynamics::AdjointState &initial,
                                             const std::vector<real_t> &step_sizes,
                                             bool include_running_objective) const
{
   return include_running_objective ?
          model.RK4TrajectoryObjectiveWithRunning(initial, step_sizes) :
          model.RK4TrajectoryObjective(initial, step_sizes);
}

} // namespace mfem

namespace mfem::hydrodynamics
{

void ApplyLagrangianInverseMass(ParFiniteElementSpace &space,
                                bool vector_space, const IntegrationRule &ir,
                                const Array<int> &essential_dofs,
                                const Vector &covector, Vector &field)
{
   ConstantCoefficient one(1.0);
   ParBilinearForm mass(&space);
   mass.SetAssemblyLevel(AssemblyLevel::LEGACY);
   if (vector_space)
   {
      mass.AddDomainIntegrator(new VectorMassIntegrator(one, &ir));
   }
   else
   {
      mass.AddDomainIntegrator(new MassIntegrator(one, &ir));
   }
   mass.Assemble();
   mass.Finalize();
   HypreParMatrix matrix;
   mass.FormSystemMatrix(essential_dofs, matrix);

   HypreSmoother preconditioner;
   preconditioner.SetType(HypreSmoother::Jacobi, 1);
   CGSolver solver(space.GetComm());
   solver.SetPreconditioner(preconditioner);
   solver.SetOperator(matrix);
   solver.SetRelTol(1e-13);
   solver.SetAbsTol(0.0);
   solver.SetMaxIter(1000);
   solver.SetPrintLevel(-1);
   solver.iterative_mode = false;
   field.SetSize(covector.Size());
   field = 0.0;
   solver.Mult(covector, field);
}

void ComputeAdjoint(AdjointODESolver &solver,
                    ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
                    const Array<int> &ess_tdofs_v,
                    Coefficient &rho0_coefficient,
                    const ParGridFunction &rho0,
                    const ParGridFunction &material,
                    const BlockVector &initial_state,
                    LagrangianHydroOperator &hydro, real_t final_time,
                    const AdjointObjectiveGradient &terminal_gradient,
                    const AdjointObjectiveGradient &running_gradient,
                    AdjointState &initial_gradient,
                    AdjointState *final_state)
{
   MFEM_VERIFY(H1.GetComm() == MPI_COMM_WORLD,
               "adjoint integration expects MPI_COMM_WORLD");
   MFEM_VERIFY(H1.GetMesh()->Dimension() == 2,
               "adjoint integration currently requires a 2D mesh");
   MFEM_VERIFY(final_time > 0.0, "final time must be positive");

   HydroState state(H1.GetTrueVSize(), L2.GetTrueVSize());
   ExtractTrueState(H1, L2, initial_state, state);
   DifferentiableHydroModel model(H1, L2, ess_tdofs_v, rho0_coefficient,
                                  rho0, material, state.x, hydro);

   std::vector<AdjointODESolver::StepDataPtr> recorded_steps;
   const AdjointStepCallback record_step =
      [&recorded_steps](AdjointODESolver::StepDataPtr step_data)
   {
      recorded_steps.push_back(std::move(step_data));
   };
   HydroState production_final(H1.GetTrueVSize(), L2.GetTrueVSize());
   AdaptiveTrajectory adaptive = ProductionAdaptiveTrajectory(
      H1, L2, initial_state, hydro, solver, final_time,
      production_final, record_step);

   LoadRecordedTrajectory(H1, L2, recorded_steps, adaptive);
   if (final_state) { Copy(production_final, *final_state); }
   if (Mpi::Root())
   {
      const auto dt_range = std::minmax_element(adaptive.step_sizes.begin(),
                                                adaptive.step_sizes.end());
      out << std::setprecision(12)
          << "\nLaghos adaptive " << solver.Name() << " forward schedule\n"
          << "  final time                      = " << final_time << '\n'
          << "  initial CFL dt                  = " << adaptive.initial_dt << '\n'
          << "  accepted steps                  = "
          << adaptive.step_sizes.size() << '\n'
          << "  repeated attempts               = " << adaptive.repetitions << '\n'
          << "  accepted dt range               = " << *dt_range.first
          << " / " << *dt_range.second << '\n';
   }

   const int accepted_steps = static_cast<int>(adaptive.step_sizes.size());
   HydroState lambda_next(H1.GetTrueVSize(), L2.GetTrueVSize());
   terminal_gradient(adaptive.states.back(), final_time, lambda_next);
   lambda_next.v.SetSubVector(ess_tdofs_v, 0.0);

   HydroState lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
   for (int n = accepted_steps - 1; n >= 0; n--)
   {
      solver.Backpropagate(*recorded_steps[n], model, running_gradient,
                           lambda_next, lambda);
      Copy(lambda, lambda_next);
   }
   Copy(lambda_next, initial_gradient);
}

bool VerifyTaylorGreenRK2AvgAdjoint(ParFiniteElementSpace &H1,
                                    ParFiniteElementSpace &L2,
                                    const Array<int> &ess_tdofs_v,
                                    Coefficient &rho0_coefficient,
                                    const ParGridFunction &rho0,
                                    const ParGridFunction &material,
                                    const BlockVector &initial_state,
                                    LagrangianHydroOperator &hydro,
                                    real_t final_time, real_t fd_epsilon,
                                    int checkpoint_interval,
                                    bool finite_difference_check,
                                    bool visualization)
{
   MFEM_VERIFY(H1.GetComm() == MPI_COMM_WORLD,
               "Taylor--Green adjoint check expects MPI_COMM_WORLD");
   MFEM_VERIFY(H1.GetMesh()->Dimension() == 2,
               "Taylor--Green adjoint check currently requires a 2D mesh");
   MFEM_VERIFY(final_time > 0.0 && fd_epsilon > 0.0,
               "final time and finite-difference epsilon must be positive");
   MFEM_VERIFY(checkpoint_interval > 0,
               "checkpoint interval must be positive");

   MPI_Comm comm = H1.GetComm();
   int myid = 0, num_ranks = 1;
   MPI_Comm_rank(comm, &myid);
   MPI_Comm_size(comm, &num_ranks);

   HydroState state(H1.GetTrueVSize(), L2.GetTrueVSize());
   ExtractTrueState(H1, L2, initial_state, state);
   DifferentiableHydroModel model(H1, L2, ess_tdofs_v, rho0_coefficient,
                                  rho0, material, state.x, hydro);

   std::unique_ptr<AdjointODESolver> solver = CreateAdjointODESolver(7);
   std::vector<AdjointODESolver::StepDataPtr> recorded_steps;
   const AdjointStepCallback record_step =
      [&recorded_steps](AdjointODESolver::StepDataPtr step_data)
   {
      recorded_steps.push_back(std::move(step_data));
   };
   HydroState production_final(H1.GetTrueVSize(), L2.GetTrueVSize());
   AdaptiveTrajectory adaptive = ProductionAdaptiveTrajectory(
      H1, L2, initial_state, hydro, *solver, final_time,
      production_final, record_step);
   LoadRecordedTrajectory(H1, L2, recorded_steps, adaptive);
   HydroState trajectory_difference(H1.GetTrueVSize(), L2.GetTrueVSize());
   Add(adaptive.states.back(), -1.0, production_final,
       trajectory_difference);
   const real_t trajectory_relative_error =
      Norml2(trajectory_difference, comm) /
      std::max(Norml2(production_final, comm), real_t(1.0));
   const int accepted_steps =
      static_cast<int>(adaptive.step_sizes.size());
   const std::vector<HydroState> &states = adaptive.states;

   BlockVector checkpoint_state(initial_state);
   RK2AvgSolver checkpoint_solver;
   checkpoint_solver.Init(hydro);
   StateId checkpoint_step{0};
   real_t checkpoint_time = 0.0;
   real_t checkpoint_dt = adaptive.initial_dt;
   ODECheckpointer::StateParameters checkpoint_parameters{
      &checkpoint_step, &checkpoint_time, &checkpoint_dt
   };
   const std::size_t checkpoint_count =
      1 + (accepted_steps - 1) / checkpoint_interval;
   ODEMemoryBlockCheckpointer checkpoints(
      checkpoint_state, checkpoint_solver, checkpoint_parameters,
      checkpoint_count);
   if (myid == 0) { out << "\nCheckpoints from the dFEM forward sweep\n"; }
   for (int n = 0, id = 0; n < accepted_steps;
        n += checkpoint_interval, id++)
   {
      SetLocalState(H1, L2, states[n], checkpoint_state);
      checkpoint_step = StateId{n};
      checkpoint_time = adaptive.times[n];
      checkpoint_dt = adaptive.step_sizes[n];
      checkpoints.Store(CheckpointId{static_cast<std::uint64_t>(id)});
      if (myid == 0)
      {
         out << "  store checkpoint at state " << n
             << ", t = " << checkpoint_time << '\n';
      }
   }
   DifferentiableStatePropagator propagator(
      checkpoints, H1, L2, model, *solver,
      adaptive.times, adaptive.step_sizes);

   HydroState initial_direction(H1.GetTrueVSize(), L2.GetTrueVSize());
   HydroState lambda_next(H1.GetTrueVSize(), L2.GetTrueVSize());
   initial_direction.x.Randomize(1001);
   initial_direction.v.Randomize(1002);
   initial_direction.e.Randomize(1003);
   initial_direction.v.SetSubVector(ess_tdofs_v, 0.0);
   lambda_next.x.Randomize(2001);
   lambda_next.v.Randomize(2002);
   lambda_next.e.Randomize(2003);
   lambda_next.v.SetSubVector(ess_tdofs_v, 0.0);
   const real_t direction_norm = Norml2(initial_direction, comm);
   initial_direction.x /= direction_norm;
   initial_direction.v /= direction_norm;
   initial_direction.e /= direction_norm;

   HydroState direction(H1.GetTrueVSize(), L2.GetTrueVSize());
   Copy(initial_direction, direction);
   HydroState direction_next(H1.GetTrueVSize(), L2.GetTrueVSize());
   HydroState lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
   const AdjointObjectiveGradient no_running_gradient;
   for (int n = 0; n < accepted_steps; n++)
   {
      solver->PropagateTangent(*recorded_steps[n], model, direction,
                               direction_next);
      Copy(direction_next, direction);
   }
   const real_t jvp_dot = Dot(lambda_next, direction, comm);
   for (int n = accepted_steps - 1; n >= 0; n--)
   {
      solver->Backpropagate(*recorded_steps[n], model, no_running_gradient,
                            lambda_next, lambda);
      Copy(lambda, lambda_next);
   }
   const real_t vjp_dot = Dot(lambda_next, initial_direction, comm);
   const real_t dot_scale = std::max({std::abs(jvp_dot), std::abs(vjp_dot),
                                      real_t(1.0)});
   const real_t transpose_relative_error =
      std::abs(jvp_dot - vjp_dot) / dot_scale;

   const real_t objective_value = model.Objective(states.back());
   HydroState lambda_final(H1.GetTrueVSize(), L2.GetTrueVSize());
   model.ObjectiveGradient(states.back(), lambda_final);

   HydroState lambda_0(H1.GetTrueVSize(), L2.GetTrueVSize());
   Copy(lambda_final, lambda_next);
   for (int n = accepted_steps - 1; n >= 0; n--)
   {
      solver->Backpropagate(*recorded_steps[n], model, no_running_gradient,
                            lambda_next, lambda_0);
      Copy(lambda_0, lambda_next);
   }

   const std::size_t window_capacity =
      static_cast<std::size_t>(
         std::min(accepted_steps, checkpoint_interval) + 1);
   ODEMemorySnapshotCheckpointer window_store(
      checkpoint_state, checkpoint_solver, checkpoint_parameters,
      window_capacity);
   ExactCheckpointWindow window(window_store, window_capacity);
   CheckpointController reverse_controller(checkpoints, propagator, &window);

   HydroState checkpoint_lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
   Copy(lambda_final, lambda_next);
   real_t replay_state_relative_error = 0.0;
   if (myid == 0) { out << "\nCheckpointed reverse sweep\n"; }
   for (int n = accepted_steps - 1; n >= 0; n--)
   {
      CheckpointInfo primary_origin, window_origin;
      const bool have_primary =
         checkpoints.FindAtOrBefore(StateId{n}, primary_origin);
      const bool have_window =
         window.FindAtOrBefore(StateId{n}, window_origin);
      MFEM_VERIFY(have_primary || have_window,
                  "no checkpoint is available for the reverse step");
      const bool use_primary = have_primary &&
                               (!have_window ||
                                primary_origin.state >= window_origin.state);
      const CheckpointInfo origin = use_primary ? primary_origin : window_origin;
      if (myid == 0)
      {
         out << "  reverse step " << n + 1 << " -> " << n << '\n'
             << "    ";
         if (origin.state == StateId{n})
         {
            out << (use_primary ? "restore checkpoint state "
                                : "restore replay-window state ")
                << origin.state << '\n';
         }
         else
         {
            out << (use_primary ? "restore checkpoint state "
                                : "restore replay-window state ")
                << origin.state << ", replay " << StateId{n} - origin.state
                << " step(s)\n";
         }
      }
      reverse_controller.RestoreState(StateId{n});

      HydroState restored_state(H1.GetTrueVSize(), L2.GetTrueVSize());
      ExtractTrueState(H1, L2, checkpoint_state, restored_state);
      HydroState restored_difference(H1.GetTrueVSize(), L2.GetTrueVSize());
      Add(restored_state, -1.0, states[n], restored_difference);
      replay_state_relative_error = std::max(
         replay_state_relative_error,
         Norml2(restored_difference, comm) /
         std::max(Norml2(states[n], comm), real_t(1.0)));

      BlockVector replay_local(checkpoint_state);
      AdjointODESolver::StepDataPtr replay_step = solver->NewStepData();
      real_t replay_time = adaptive.times[n];
      real_t replay_dt = adaptive.step_sizes[n];
      solver->Step(replay_local, replay_time, replay_dt, replay_step.get());
      HydroState replay_next(H1.GetTrueVSize(), L2.GetTrueVSize());
      ExtractTrueState(H1, L2, replay_local, replay_next);
      HydroState replay_difference(H1.GetTrueVSize(), L2.GetTrueVSize());
      Add(replay_next, -1.0, states[n + 1], replay_difference);
      replay_state_relative_error = std::max(
         replay_state_relative_error,
         Norml2(replay_difference, comm) /
         std::max(Norml2(states[n + 1], comm), real_t(1.0)));

      solver->Backpropagate(*replay_step, model, no_running_gradient,
                            lambda_next, checkpoint_lambda);
      Copy(checkpoint_lambda, lambda_next);
   }

   HydroState checkpoint_gradient_difference(H1.GetTrueVSize(),
                                              L2.GetTrueVSize());
   Add(checkpoint_lambda, -1.0, lambda_0, checkpoint_gradient_difference);
   const real_t checkpoint_gradient_relative_error =
      Norml2(checkpoint_gradient_difference, comm) /
      std::max(Norml2(lambda_0, comm), real_t(1.0));

   const real_t directional_adjoint = Dot(lambda_0, initial_direction, comm);
   real_t directional_fd = 0.0;
   real_t directional_relative_error = 0.0;
   real_t gradient_relative_error = 0.0;
   real_t gradient_max_error = 0.0;
   if (finite_difference_check)
   {
      if (myid == 0)
      {
         out << "\nFinite-difference verification\n"
             << "  directional check: run two complete forward trajectories\n"
             << std::flush;
      }
      HydroState plus(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState minus(H1.GetTrueVSize(), L2.GetTrueVSize());
      Add(state, fd_epsilon, initial_direction, plus);
      Add(state, -fd_epsilon, initial_direction, minus);
      directional_fd =
         (solver->TrajectoryObjective(model, plus, adaptive.step_sizes,
                                      false) -
          solver->TrajectoryObjective(model, minus, adaptive.step_sizes,
                                      false)) /
         (2.0 * fd_epsilon);
      const real_t directional_scale =
         std::max({std::abs(directional_fd), std::abs(directional_adjoint),
                   real_t(1.0)});
      directional_relative_error =
         std::abs(directional_fd - directional_adjoint) / directional_scale;

      HydroState finite_difference_gradient(H1.GetTrueVSize(),
                                             L2.GetTrueVSize());
      finite_difference_gradient.x = 0.0;
      finite_difference_gradient.v = 0.0;
      finite_difference_gradient.e = 0.0;

      if (myid == 0)
      {
         out << "  full-gradient check: perturb each unconstrained initial degree "
             << "of freedom and run two complete forward trajectories\n"
             << std::flush;
      }

      auto finite_difference_block = [&](Vector HydroState::*member,
                                         const Array<int> *excluded)
      {
         Vector &gradient_block = finite_difference_gradient.*member;
         const int local_size = gradient_block.Size();
         Array<char> local_skip(local_size);
         local_skip = 0;
         if (excluded)
         {
            for (int i = 0; i < excluded->Size(); i++)
            {
               local_skip[(*excluded)[i]] = 1;
            }
         }

         // Every objective evaluation is collective. Visit the true dofs
         // rank by rank so that exactly one owned dof is perturbed while all
         // ranks execute the same pair of trajectories.
         for (int owner = 0; owner < num_ranks; owner++)
         {
            int owner_size = (myid == owner) ? local_size : 0;
            MPI_Bcast(&owner_size, 1, MPI_INT, owner, comm);
            std::vector<char> owner_skip(owner_size);
            if (myid == owner)
            {
               for (int i = 0; i < owner_size; i++)
               {
                  owner_skip[i] = local_skip[i];
               }
            }
            MPI_Bcast(owner_skip.data(), owner_size, MPI_CHAR, owner, comm);

            for (int i = 0; i < owner_size; i++)
            {
               if (owner_skip[i]) { continue; }
               HydroState state_plus(H1.GetTrueVSize(), L2.GetTrueVSize());
               HydroState state_minus(H1.GetTrueVSize(), L2.GetTrueVSize());
               Copy(state, state_plus);
               Copy(state, state_minus);
               if (myid == owner)
               {
                  (state_plus.*member)[i] += fd_epsilon;
                  (state_minus.*member)[i] -= fd_epsilon;
               }
               const real_t derivative =
                  (solver->TrajectoryObjective(model, state_plus,
                                               adaptive.step_sizes, false) -
                   solver->TrajectoryObjective(model, state_minus,
                                               adaptive.step_sizes, false)) /
                  (2.0 * fd_epsilon);
               if (myid == owner) { gradient_block[i] = derivative; }
            }
         }
      };
      finite_difference_block(&HydroState::x, nullptr);
      finite_difference_block(&HydroState::v, &ess_tdofs_v);
      finite_difference_block(&HydroState::e, nullptr);

      HydroState gradient_difference(H1.GetTrueVSize(), L2.GetTrueVSize());
      Add(lambda_0, -1.0, finite_difference_gradient, gradient_difference);
      gradient_relative_error =
         Norml2(gradient_difference, comm) /
         std::max(Norml2(finite_difference_gradient, comm), real_t(1.0));
      gradient_max_error = std::max(
      {
         Normlinf(gradient_difference.x, comm),
         Normlinf(gradient_difference.v, comm),
         Normlinf(gradient_difference.e, comm)
      });
   }
   else if (myid == 0)
   {
      out << "\nFinite-difference verification disabled; use -tga-fd to enable.\n";
   }

   if (myid == 0)
   {
      const auto dt_range = std::minmax_element(adaptive.step_sizes.begin(),
                                                adaptive.step_sizes.end());
      out << std::setprecision(12)
          << "\nTaylor--Green adaptive RK2Avg adjoint verification\n"
          << "  final time                      = " << final_time << '\n'
          << "  initial CFL dt                  = " << adaptive.initial_dt << '\n'
          << "  accepted steps                  = " << accepted_steps << '\n'
          << "  accepted dt range               = " << *dt_range.first
          << " / " << *dt_range.second << '\n'
          << "  repeated attempts               = "
          << adaptive.repetitions << '\n'
          << "  production/recorded-state error = "
          << trajectory_relative_error << '\n'
          << "  objective J(S_N)                = " << objective_value << '\n'
          << "  checkpoint interval/count       = " << checkpoint_interval
          << " / " << checkpoints.Size() << '\n'
          << "  checkpoint replay state error   = "
          << replay_state_relative_error << '\n'
          << "  checkpoint/full adjoint error   = "
          << checkpoint_gradient_relative_error << '\n'
          << "  trajectory JVP dot              = " << jvp_dot << '\n'
          << "  trajectory lambda dot           = " << vjp_dot << '\n'
          << "  trajectory JVP/lambda error     = " << transpose_relative_error << '\n'
          << "  directional adjoint derivative  = " << directional_adjoint << '\n';
      if (finite_difference_check)
      {
         out << "  directional finite difference   = " << directional_fd << '\n'
             << "  directional relative error      = "
             << directional_relative_error << '\n'
             << "  full-gradient relative error    = "
             << gradient_relative_error << '\n'
             << "  full-gradient max abs error     = " << gradient_max_error << '\n';
      }
      else
      {
         out << "  finite-difference checks         = disabled\n";
      }
   }

   bool passed = trajectory_relative_error < 1e-8 &&
                 replay_state_relative_error < 1e-8 &&
                 checkpoint_gradient_relative_error < 1e-8 &&
                 transpose_relative_error < 1e-10;
   if (finite_difference_check)
   {
      passed = passed && directional_relative_error < 5e-7 &&
               gradient_relative_error < 5e-6;
   }
   if (myid == 0)
   {
      out << "  result                          = "
          << (passed ? "PASS" : "FAIL") << "\n\n";
   }

   if (visualization)
   {
      ParGridFunction initial_energy_gradient(&L2);
      initial_energy_gradient.SetFromTrueDofs(checkpoint_lambda.e);
      socketstream gradient_socket;
      const char vishost[] = "localhost";
      constexpr int visport = 19916;
      VisualizeField(gradient_socket, vishost, visport,
                     initial_energy_gradient,
                     "Gradient of J with respect to initial energy",
                     0, 0, 700, 700);
   }
   return passed;
}

bool VerifyTaylorGreenRK4Adjoint(ParFiniteElementSpace &H1,
                                 ParFiniteElementSpace &L2,
                                 const Array<int> &ess_tdofs_v,
                                 Coefficient &rho0_coefficient,
                                 const ParGridFunction &rho0,
                                 const ParGridFunction &material,
                                 const BlockVector &initial_state,
                                 LagrangianHydroOperator &hydro,
                                 real_t final_time, real_t fd_epsilon,
                                 bool finite_difference_check)
{
   MFEM_VERIFY(H1.GetComm() == MPI_COMM_WORLD,
               "Taylor--Green RK4 adjoint check expects MPI_COMM_WORLD");
   MFEM_VERIFY(H1.GetMesh()->Dimension() == 2,
               "Taylor--Green RK4 adjoint check requires a 2D mesh");
   MFEM_VERIFY(final_time > 0.0 && fd_epsilon > 0.0,
               "final time and finite-difference epsilon must be positive");

   MPI_Comm comm = H1.GetComm();
   int myid = 0;
   MPI_Comm_rank(comm, &myid);
   HydroState state(H1.GetTrueVSize(), L2.GetTrueVSize());
   ExtractTrueState(H1, L2, initial_state, state);
   DifferentiableHydroModel model(H1, L2, ess_tdofs_v, rho0_coefficient,
                                  rho0, material, state.x, hydro);

   std::unique_ptr<AdjointODESolver> solver = CreateAdjointODESolver(4);
   std::vector<AdjointODESolver::StepDataPtr> recorded_steps;
   const AdjointStepCallback record_step =
      [&recorded_steps](AdjointODESolver::StepDataPtr step_data)
   {
      recorded_steps.push_back(std::move(step_data));
   };
   HydroState production_final(H1.GetTrueVSize(), L2.GetTrueVSize());
   AdaptiveTrajectory adaptive = ProductionAdaptiveTrajectory(
      H1, L2, initial_state, hydro, *solver, final_time,
      production_final, record_step);
   LoadRecordedTrajectory(H1, L2, recorded_steps, adaptive);
   HydroState trajectory_difference(H1.GetTrueVSize(), L2.GetTrueVSize());
   Add(adaptive.states.back(), -1.0, production_final,
       trajectory_difference);
   const real_t trajectory_relative_error =
      Norml2(trajectory_difference, comm) /
      std::max(Norml2(production_final, comm), real_t(1.0));
   const int accepted_steps =
      static_cast<int>(adaptive.step_sizes.size());

   HydroState initial_direction(H1.GetTrueVSize(), L2.GetTrueVSize());
   HydroState lambda_next(H1.GetTrueVSize(), L2.GetTrueVSize());
   initial_direction.x.Randomize(3001);
   initial_direction.v.Randomize(3002);
   initial_direction.e.Randomize(3003);
   initial_direction.v.SetSubVector(ess_tdofs_v, 0.0);
   lambda_next.x.Randomize(4001);
   lambda_next.v.Randomize(4002);
   lambda_next.e.Randomize(4003);
   lambda_next.v.SetSubVector(ess_tdofs_v, 0.0);
   const real_t direction_norm = Norml2(initial_direction, comm);
   initial_direction.x /= direction_norm;
   initial_direction.v /= direction_norm;
   initial_direction.e /= direction_norm;

   // Forward.
   HydroState direction(H1.GetTrueVSize(), L2.GetTrueVSize());
   HydroState direction_next(H1.GetTrueVSize(), L2.GetTrueVSize());
   Copy(initial_direction, direction);
   for (int n = 0; n < accepted_steps; n++)
   {
      solver->PropagateTangent(*recorded_steps[n], model, direction,
                               direction_next);
      Copy(direction_next, direction);
   }
   const real_t jvp_dot = Dot(lambda_next, direction, comm);

   // Backward (for the transpose test).
   HydroState lambda(H1.GetTrueVSize(), L2.GetTrueVSize());
   const AdjointObjectiveGradient no_running_gradient;
   for (int n = accepted_steps - 1; n >= 0; n--)
   {
      solver->Backpropagate(*recorded_steps[n], model, no_running_gradient,
                            lambda_next, lambda);
      Copy(lambda, lambda_next);
   }
   const real_t vjp_dot = Dot(lambda_next, initial_direction, comm);

   const real_t transpose_scale =
      std::max({std::abs(jvp_dot), std::abs(vjp_dot), real_t(1.0)});
   const real_t transpose_relative_error =
      std::abs(jvp_dot - vjp_dot) / transpose_scale;

   // Backward (for the objective-gradient test).
   HydroState lambda_final(H1.GetTrueVSize(), L2.GetTrueVSize());
   model.ObjectiveGradient(adaptive.states.back(), lambda_final);
   Copy(lambda_final, lambda_next);
   const AdjointObjectiveGradient running_gradient =
      [&model](const AdjointState &stage, real_t, AdjointState &gradient)
   {
      model.ObjectiveGradient(stage, gradient);
   };
   for (int n = accepted_steps - 1; n >= 0; n--)
   {
      solver->Backpropagate(*recorded_steps[n], model, running_gradient,
                            lambda_next, lambda);
      Copy(lambda, lambda_next);
   }
   const real_t directional_adjoint =
      Dot(lambda_next, initial_direction, comm);
   const real_t objective_value =
      solver->TrajectoryObjective(model, state, adaptive.step_sizes, true);

   real_t directional_fd = 0.0;
   real_t directional_relative_error = 0.0;
   if (finite_difference_check)
   {
      HydroState plus(H1.GetTrueVSize(), L2.GetTrueVSize());
      HydroState minus(H1.GetTrueVSize(), L2.GetTrueVSize());
      Add(state, fd_epsilon, initial_direction, plus);
      Add(state, -fd_epsilon, initial_direction, minus);
      directional_fd =
         (solver->TrajectoryObjective(model, plus, adaptive.step_sizes,
                                      true) -
          solver->TrajectoryObjective(model, minus, adaptive.step_sizes,
                                      true)) /
         (2.0 * fd_epsilon);
      const real_t directional_scale =
         std::max({std::abs(directional_fd), std::abs(directional_adjoint),
                   real_t(1.0)});
      directional_relative_error =
         std::abs(directional_fd - directional_adjoint) / directional_scale;
   }

   bool passed = trajectory_relative_error < 1e-8 &&
                 transpose_relative_error < 1e-10;
   if (finite_difference_check)
   {
      passed = passed && directional_relative_error < 5e-7;
   }
   if (myid == 0)
   {
      const auto dt_range = std::minmax_element(adaptive.step_sizes.begin(),
                                                adaptive.step_sizes.end());
      out << std::setprecision(12)
          << "\nTaylor--Green adaptive RK4 adjoint verification\n"
          << "  final time                      = " << final_time << '\n'
          << "  initial CFL dt                  = " << adaptive.initial_dt << '\n'
          << "  accepted steps                  = " << accepted_steps << '\n'
          << "  accepted dt range               = " << *dt_range.first
          << " / " << *dt_range.second << '\n'
          << "  repeated attempts               = " << adaptive.repetitions << '\n'
          << "  production/recorded-state error = "
          << trajectory_relative_error << '\n'
          << "  objective J                     = " << objective_value << '\n'
          << "  trajectory JVP dot              = " << jvp_dot << '\n'
          << "  trajectory lambda dot           = " << vjp_dot << '\n'
          << "  trajectory JVP/lambda error     = "
          << transpose_relative_error << '\n'
          << "  directional adjoint derivative  = "
          << directional_adjoint << '\n';
      if (finite_difference_check)
      {
         out << "  directional finite difference   = " << directional_fd << '\n'
             << "  directional relative error      = "
             << directional_relative_error << '\n';
      }
      else
      {
         out << "  finite-difference check          = disabled\n";
      }
      out << "  result                          = "
          << (passed ? "PASS" : "FAIL") << "\n\n";
   }
   return passed;
}

} // namespace mfem::hydrodynamics
