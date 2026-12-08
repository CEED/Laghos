// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#include "laghos_tg_weighted_energy_manufactured.hpp"

#include "laghos_qf.hpp"
#include "laghos_solver.hpp"
#include "laghos_tg_adjoint.hpp"

#include <cmath>
#include <iomanip>
#include <memory>

namespace mfem::hydrodynamics
{

constexpr int WEIGHTED_ENERGY_VALUE = 24;
constexpr real_t WEIGHT_AMPLITUDE = 0.25;
constexpr real_t GAMMA = 5.0 / 3.0;

template <int DIM>
struct TaylorGreenWeightedEnergySourceQFunction
{
   static_assert(DIM == 2,
                 "the weighted-energy Taylor--Green source is two-dimensional");
   using dvec = vecd_t<DIM, dscalar_t>;
   using vec = vecd_t<DIM>;
   using dmat = matd_t<DIM, dscalar_t>;
   using mat = matd_t<DIM>;

   MFEM_HOST_DEVICE inline
   void operator()(const dvec &velocity, const real_t &rho0,
                   const mat &J0, const dvec &x, const dmat &J,
                   const real_t &, const dscalar_t &energy,
                   const real_t &quadrature_weight,
                   dscalar_t &source) const
   {
      using std::cos;
      using std::sin;
      const dscalar_t c1 = cos(2.0 * M_PI * x(0));
      const dscalar_t c2 = cos(2.0 * M_PI * x(1));
      const dscalar_t weight = 1.0 + WEIGHT_AMPLITUDE * c1 * c2;
      dvec weight_gradient;
      weight_gradient(0) = -2.0 * M_PI * WEIGHT_AMPLITUDE *
                           sin(2.0 * M_PI * x(0)) * c2;
      weight_gradient(1) = -2.0 * M_PI * WEIGHT_AMPLITUDE * c1 *
                           sin(2.0 * M_PI * x(1));

      const dscalar_t density = rho0 * det(J0) / det(J);
      const dscalar_t total_specific_energy =
         energy + 0.5 * (velocity * velocity);
      const dscalar_t pressure = (GAMMA - 1.0) * density * energy;
      const dscalar_t flux_scale = density * total_specific_energy + pressure;
      const dvec energy_flux = flux_scale * velocity;

      dvec exact_velocity;
      exact_velocity(0) = sin(M_PI * x(0)) * cos(M_PI * x(1));
      exact_velocity(1) = -cos(M_PI * x(0)) * sin(M_PI * x(1));
      const dscalar_t exact_pressure = 1.0 + 0.25 * (c1 + c2);
      const dscalar_t exact_energy = exact_pressure / (GAMMA - 1.0);
      const dscalar_t exact_total_specific_energy =
         exact_energy + 0.5 * (exact_velocity * exact_velocity);
      const dvec exact_energy_flux =
         (exact_total_specific_energy + exact_pressure) * exact_velocity;

      const dscalar_t taylor_green_source = 3.0 / 8.0 * M_PI *
         (cos(3.0 * M_PI * x(0)) * cos(M_PI * x(1)) -
          cos(M_PI * x(0)) * cos(3.0 * M_PI * x(1)));
      const dscalar_t correction =
         weight_gradient * (energy_flux - exact_energy_flux) / weight;
      source = (taylor_green_source - correction) * det(J) *
               quadrature_weight;
   }
};

template <int DIM>
struct TaylorGreenWeightedEnergyObjectiveQFunction
{
   static_assert(DIM == 2,
                 "the weighted-energy Taylor--Green objective is two-dimensional");
   using dvec = vecd_t<DIM, dscalar_t>;
   using mat = matd_t<DIM>;

   MFEM_HOST_DEVICE inline
   void operator()(const dvec &x, const dvec &velocity,
                   const dscalar_t &energy, const real_t &rho0,
                   const mat &J0, const real_t &quadrature_weight,
                   dscalar_t &value) const
   {
      using std::cos;
      const dscalar_t weight =
         1.0 + WEIGHT_AMPLITUDE *
         cos(2.0 * M_PI * x(0)) * cos(2.0 * M_PI * x(1));
      value = rho0 * weight *
              (energy + 0.5 * (velocity * velocity)) *
              det(J0) * quadrature_weight;
   }
};

std::shared_ptr<DifferentiableOperator> CreateWeightedEnergySource(
   ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
   ParGridFunction &material, const IntegrationRule &ir,
   int qfunction_backend)
{
   ParMesh &mesh = *H1.GetParMesh();
   Array<int> attributes(mesh.attributes.Max());
   attributes = 1;
   auto create = [&](auto backend)
   {
      using backend_t = decltype(backend);
      auto source = std::make_shared<DifferentiableOperator>(
                       QDataInputs(H1, L2, material),
                       std::vector{FieldDescriptor{INTERNAL_ENERGY, &L2}},
                       mesh);
      future::tuple inputs =
      {
         Value<VELOCITY>{}, Value<DENSITY0>{},
         Gradient<COORDINATES0>{}, Value<COORDINATES>{},
         Gradient<COORDINATES>{}, Value<MATERIAL>{},
         Value<INTERNAL_ENERGY>{}, Weight{}
      };
      future::tuple outputs = {Value<INTERNAL_ENERGY>{}};
      auto derivatives = std::integer_sequence<size_t, COORDINATES, VELOCITY,
           INTERNAL_ENERGY> {};
      TaylorGreenWeightedEnergySourceQFunction<2> qf;
      source->AddDomainIntegrator<
      backend_t, future::DerivativeKernels::Action |
      future::DerivativeKernels::ApplyTranspose>(
         qf, inputs, outputs, ir, attributes, derivatives);
      return source;
   };
   MFEM_VERIFY(qfunction_backend == LOCAL_QF ||
               qfunction_backend == GLOBAL_QF,
               "unknown Q-function backend");
   return qfunction_backend == GLOBAL_QF ?
          create(future::GlobalQFBackend{}) :
          create(future::LocalQFBackend{});
}

std::shared_ptr<DifferentiableOperator> CreateWeightedEnergyObjective(
   ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
   const IntegrationRule &ir, int qfunction_backend)
{
   ParMesh &mesh = *H1.GetParMesh();
   Array<int> attributes(mesh.attributes.Max());
   attributes = 1;
   auto create = [&](auto backend)
   {
      using backend_t = decltype(backend);
      std::vector inputs
      {
         FieldDescriptor{COORDINATES, &H1},
         FieldDescriptor{VELOCITY, &H1},
         FieldDescriptor{INTERNAL_ENERGY, &L2},
         FieldDescriptor{DENSITY0, &L2},
         FieldDescriptor{COORDINATES0, &H1}
      };
      std::vector outputs
      {
         FieldDescriptor{WEIGHTED_ENERGY_VALUE, &L2}
      };
      auto objective = std::make_shared<DifferentiableOperator>(
                          inputs, outputs, mesh);
      future::tuple kernel_inputs =
      {
         Value<COORDINATES>{}, Value<VELOCITY>{},
         Value<INTERNAL_ENERGY>{}, Value<DENSITY0>{},
         Gradient<COORDINATES0>{}, Weight{}
      };
      future::tuple kernel_outputs = {Value<WEIGHTED_ENERGY_VALUE>{}};
      auto derivatives = std::integer_sequence<size_t, COORDINATES, VELOCITY,
           INTERNAL_ENERGY> {};
      TaylorGreenWeightedEnergyObjectiveQFunction<2> qf;
      objective->AddDomainIntegrator<
      backend_t, future::DerivativeKernels::ApplyTranspose>(
         qf, kernel_inputs, kernel_outputs, ir, attributes, derivatives);
      return objective;
   };
   MFEM_VERIFY(qfunction_backend == LOCAL_QF ||
               qfunction_backend == GLOBAL_QF,
               "unknown Q-function backend");
   return qfunction_backend == GLOBAL_QF ?
          create(future::GlobalQFBackend{}) :
          create(future::LocalQFBackend{});
}

class TaylorGreenWeightedEnergyObjective
{
private:
   MPI_Comm comm;
   Vector rho0, initial_coordinates, output_ones, values;
   std::shared_ptr<DifferentiableOperator> objective;

   MultiVector Inputs(const TaylorGreenAdjointState &state)
   {
      return MultiVector{state.x, state.v, state.e, rho0,
                         initial_coordinates};
   }

public:
   TaylorGreenWeightedEnergyObjective(
      ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
      const ParGridFunction &rho0_gf, const Vector &initial_x,
      const IntegrationRule &ir, int qfunction_backend) :
      comm(H1.GetComm()), rho0(L2.GetTrueVSize()),
      initial_coordinates(initial_x),
      output_ones(L2.GetTrueVSize()), values(L2.GetTrueVSize()),
      objective(CreateWeightedEnergyObjective(H1, L2, ir,
                                               qfunction_backend))
   {
      rho0_gf.GetTrueDofs(rho0);
      output_ones = 1.0;
   }

   void Gradient(const TaylorGreenAdjointState &state,
                 TaylorGreenAdjointState &gradient)
   {
      gradient.x = 0.0;
      gradient.v = 0.0;
      gradient.e = 0.0;
      MultiVector inputs = Inputs(state);
      MultiVector output_lambda{output_ones};
      for (auto field :
           {
              std::pair{COORDINATES, &TaylorGreenAdjointState::x},
              std::pair{VELOCITY, &TaylorGreenAdjointState::v},
              std::pair{INTERNAL_ENERGY, &TaylorGreenAdjointState::e}
           })
      {
         MultiVector output{gradient.*field.second};
         objective->GetDerivative(field.first, inputs)->MultTranspose(
            output_lambda, output);
      }
   }

   real_t Value(const TaylorGreenAdjointState &state)
   {
      MultiVector inputs = Inputs(state);
      MultiVector output{values};
      objective->Mult(inputs, output);
      const real_t local_value = values.Sum();
      real_t global_value = 0.0;
      MPI_Allreduce(&local_value, &global_value, 1,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
      return global_value;
   }
};

void SetZeroGradient(const TaylorGreenAdjointState &,
                     real_t, TaylorGreenAdjointState &gradient)
{
   gradient.x = 0.0;
   gradient.v = 0.0;
   gradient.e = 0.0;
}

real_t ExactTotalSpecificEnergy(const Vector &a)
{
   const real_t c1 = std::cos(2.0 * M_PI * a(0));
   const real_t c2 = std::cos(2.0 * M_PI * a(1));
   return 7.0 / 4.0 + 3.0 / 8.0 * (c1 + c2) - 0.25 * c1 * c2;
}

real_t ExactWeight(const Vector &a)
{
   return 1.0 + WEIGHT_AMPLITUDE *
          std::cos(2.0 * M_PI * a(0)) *
          std::cos(2.0 * M_PI * a(1));
}

void ExactWeightedEnergyPositionAdjoint(const Vector &a, Vector &lambda)
{
   const real_t total_energy = ExactTotalSpecificEnergy(a);
   lambda.SetSize(2);
   lambda(0) = -2.0 * M_PI * WEIGHT_AMPLITUDE * total_energy *
               std::sin(2.0 * M_PI * a(0)) *
               std::cos(2.0 * M_PI * a(1));
   lambda(1) = -2.0 * M_PI * WEIGHT_AMPLITUDE * total_energy *
               std::cos(2.0 * M_PI * a(0)) *
               std::sin(2.0 * M_PI * a(1));
}

void ExactWeightedEnergyVelocityAdjoint(const Vector &a, Vector &lambda)
{
   const real_t weight = ExactWeight(a);
   lambda.SetSize(2);
   lambda(0) = weight * std::sin(M_PI * a(0)) *
               std::cos(M_PI * a(1));
   lambda(1) = -weight * std::cos(M_PI * a(0)) *
               std::sin(M_PI * a(1));
}

real_t ExactWeightedEnergyEnergyAdjoint(const Vector &a)
{
   return ExactWeight(a);
}

class SourceOverride
{
private:
   LagrangianHydroOperator &hydro;
   std::shared_ptr<DifferentiableOperator> original;

public:
   SourceOverride(LagrangianHydroOperator &hydro_,
                  std::shared_ptr<DifferentiableOperator> replacement) :
      hydro(hydro_), original(hydro_.taylor_source_mf)
   {
      hydro.taylor_source_mf = std::move(replacement);
   }

   ~SourceOverride() { hydro.taylor_source_mf = original; }
};

bool VerifyTaylorGreenWeightedEnergyManufacturedAdjoint(
   ParFiniteElementSpace &H1,
   ParFiniteElementSpace &L2,
   const Array<int> &ess_tdofs_v,
   Coefficient &rho0_coefficient,
   const ParGridFunction &rho0,
   ParGridFunction &material,
   const BlockVector &initial_state,
   const IntegrationRule &ir,
   int qfunction_backend,
   int ode_solver_type,
   LagrangianHydroOperator &hydro,
   real_t final_time)
{
   MFEM_VERIFY(final_time > 0.0,
               "weighted-energy manufactured-adjoint final time must be positive");
   MFEM_VERIFY(ode_solver_type == 4 || ode_solver_type == 7,
               "weighted-energy manufactured adjoint supports only "
               "RK4 (4) and RK2Avg (7)");
   const int h1_size = H1.GetTrueVSize();
   const int l2_size = L2.GetTrueVSize();

   Vector initial_x(h1_size);
   {
      ParGridFunction x(&H1);
      Vector &state = const_cast<BlockVector &>(initial_state);
      x.MakeRef(&H1, state, 0);
      x.SyncAliasMemory(state);
      x.GetTrueDofs(initial_x);
   }

   TaylorGreenWeightedEnergyObjective objective(
      H1, L2, rho0, initial_x, ir, qfunction_backend);
   const auto terminal_gradient =
      [&](const TaylorGreenAdjointState &state, real_t,
          TaylorGreenAdjointState &gradient)
   {
      objective.Gradient(state, gradient);
   };

   SourceOverride source_override(
      hydro, CreateWeightedEnergySource(H1, L2, material, ir,
                                        qfunction_backend));
   TaylorGreenAdjointState gradient(h1_size, l2_size);
   TaylorGreenAdjointState final_state(h1_size, l2_size);
   if (ode_solver_type == 4)
   {
      ComputeTaylorGreenRK4Adjoint(
         H1, L2, ess_tdofs_v, rho0_coefficient, rho0, material,
         initial_state, hydro, final_time, terminal_gradient,
         SetZeroGradient, gradient, &final_state);
   }
   else
   {
      ComputeTaylorGreenRK2AvgAdjoint(
         H1, L2, ess_tdofs_v, rho0_coefficient, rho0, material,
         initial_state, hydro, final_time, terminal_gradient,
         SetZeroGradient, gradient, &final_state);
   }

   TaylorGreenAdjointState adjoint_fields(h1_size, l2_size);
   Array<int> no_essential_dofs;
   Vector constrained_position_gradient(gradient.x);
   constrained_position_gradient.SetSubVector(ess_tdofs_v, 0.0);
   ApplyLagrangianInverseMass(H1, true, ir, ess_tdofs_v,
                              constrained_position_gradient,
                              adjoint_fields.x);
   adjoint_fields.x.SetSubVector(ess_tdofs_v, 0.0);
   ApplyLagrangianInverseMass(H1, true, ir, ess_tdofs_v,
                              gradient.v, adjoint_fields.v);
   ApplyLagrangianInverseMass(L2, false, ir, no_essential_dofs,
                              gradient.e, adjoint_fields.e);

   ParGridFunction lambda_x_gf(&H1), lambda_v_gf(&H1), lambda_e_gf(&L2);
   lambda_x_gf.SetFromTrueDofs(adjoint_fields.x);
   lambda_v_gf.SetFromTrueDofs(adjoint_fields.v);
   lambda_e_gf.SetFromTrueDofs(adjoint_fields.e);
   VectorFunctionCoefficient exact_x(
      2, ExactWeightedEnergyPositionAdjoint);
   VectorFunctionCoefficient exact_v(
      2, ExactWeightedEnergyVelocityAdjoint);
   FunctionCoefficient exact_e(ExactWeightedEnergyEnergyAdjoint);
   const real_t x_error = lambda_x_gf.ComputeL2Error(exact_x);
   const real_t v_error = lambda_v_gf.ComputeL2Error(exact_v);
   const real_t e_error = lambda_e_gf.ComputeL2Error(exact_e);
   const real_t combined_error =
      std::sqrt(x_error*x_error + v_error*v_error + e_error*e_error);
   const real_t objective_value = objective.Value(final_state);
   constexpr real_t exact_objective = 111.0 / 64.0;

   if (Mpi::Root())
   {
      out << std::scientific << std::setprecision(16)
          << "\nTaylor--Green endpoint-only weighted-energy "
          << "manufactured-adjoint sample\n"
          << "  elements                         = "
          << H1.GetMesh()->GetGlobalNE() << '\n'
          << "  H1 true dofs                     = "
          << H1.GlobalTrueVSize() << '\n'
          << "  L2 true dofs                     = "
          << L2.GlobalTrueVSize() << '\n'
          << "  time integrator                  = CFL-adaptive "
          << (ode_solver_type == 4 ? "RK4" : "RK2Avg") << '\n'
          << "  final time                       = " << final_time << '\n'
          << "  endpoint objective               = " << objective_value << '\n'
          << "  exact endpoint objective         = " << exact_objective << '\n'
          << "  endpoint objective error         = "
          << std::abs(objective_value - exact_objective) << '\n'
          << "  initial coordinate-adjoint error = " << x_error << '\n'
          << "  initial velocity-adjoint error   = " << v_error << '\n'
          << "  initial energy-adjoint error     = " << e_error << '\n'
          << "  combined initial-adjoint error   = " << combined_error << '\n';
   }

   return std::isfinite(combined_error) && std::isfinite(objective_value);
}

} // namespace mfem::hydrodynamics
