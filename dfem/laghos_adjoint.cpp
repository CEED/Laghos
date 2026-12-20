// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.

#include "laghos_adjoint.hpp"

#include "laghos_qf.hpp"
#include "laghos_tg_adjoint.hpp"

#include <cmath>
#include <iomanip>
#include <memory>

namespace mfem::hydrodynamics
{

constexpr int LAGRANGIAN_MANUFACTURED_TIME = 22;
constexpr int LAGRANGIAN_MANUFACTURED_VALUE = 23;

using ReferenceGradient = future::tensor<real_t, 2>;
using ReferenceJet1 = future::dual<real_t, ReferenceGradient>;
using ReferenceJet2Gradient = future::tensor<ReferenceJet1, 2>;
using ReferenceJet2 = future::dual<ReferenceJet1, ReferenceJet2Gradient>;

MFEM_HOST_DEVICE ReferenceJet2 ReferenceVariable(real_t value, int direction)
{
   ReferenceJet2 result{};
   result.value.value = value;
   result.value.gradient[direction] = 1.0;
   result.gradient[direction].value = 1.0;
   return result;
}

MFEM_HOST_DEVICE ReferenceJet2 ReferenceConstant(real_t value)
{
   ReferenceJet2 result{};
   result.value.value = value;
   return result;
}

MFEM_HOST_DEVICE real_t ReferenceValue(const ReferenceJet2 &a)
{
   return a.value.value;
}

MFEM_HOST_DEVICE ReferenceJet1 FirstJet(const ReferenceJet2 &a)
{
   return a.value;
}

MFEM_HOST_DEVICE ReferenceJet1 DerivativeJet(const ReferenceJet2 &a,
                                              int direction)
{
   return a.gradient[direction];
}

template <int ORDER = 24>
MFEM_HOST_DEVICE void JacobiEllipticSmallArgument(
   const ReferenceJet2 &parameter, real_t argument,
   ReferenceJet2 &sn, ReferenceJet2 &cn, ReferenceJet2 &dn)
{
   // Power-series solution of sn'=cn*dn, cn'=-sn*dn,
   // dn'=-m*sn*cn.  In this test |argument| <= pi/20, so ORDER=24
   // evaluates the Jacobi functions to roundoff while retaining analytic
   // first and second derivatives with respect to the parameter.
   ReferenceJet2 sn_coefficient[ORDER + 1]{};
   ReferenceJet2 cn_coefficient[ORDER + 1]{};
   ReferenceJet2 dn_coefficient[ORDER + 1]{};
   cn_coefficient[0] = 1.0;
   dn_coefficient[0] = 1.0;
   for (int n = 0; n < ORDER; n++)
   {
      ReferenceJet2 cn_dn{}, sn_dn{}, sn_cn{};
      for (int k = 0; k <= n; k++)
      {
         cn_dn = cn_dn + cn_coefficient[k] * dn_coefficient[n-k];
         sn_dn = sn_dn + sn_coefficient[k] * dn_coefficient[n-k];
         sn_cn = sn_cn + sn_coefficient[k] * cn_coefficient[n-k];
      }
      const real_t scale = 1.0 / (n + 1.0);
      sn_coefficient[n+1] = cn_dn * scale;
      cn_coefficient[n+1] = -sn_dn * scale;
      dn_coefficient[n+1] = -(parameter * sn_cn) * scale;
   }
   sn = sn_coefficient[ORDER];
   cn = cn_coefficient[ORDER];
   dn = dn_coefficient[ORDER];
   for (int n = ORDER - 1; n >= 0; n--)
   {
      sn = sn * argument + sn_coefficient[n];
      cn = cn * argument + cn_coefficient[n];
      dn = dn * argument + dn_coefficient[n];
   }
}

MFEM_HOST_DEVICE void JacobiElliptic(
   const ReferenceJet2 &parameter, real_t argument,
   ReferenceJet2 &sn, ReferenceJet2 &cn, ReferenceJet2 &dn)
{
   // Evaluate a long argument by composing short increments with the Jacobi
   // addition formulas. Each increment stays in the range where the analytic
   // power series above is accurate to roundoff.
   constexpr real_t max_increment = M_PI / 20.0;
   int increments = static_cast<int>(std::ceil(std::abs(argument) /
                                               max_increment));
   increments = increments > 0 ? increments : 1;
   ReferenceJet2 sn_increment, cn_increment, dn_increment;
   JacobiEllipticSmallArgument(parameter, argument / increments,
                               sn_increment, cn_increment, dn_increment);

   sn = 0.0;
   cn = 1.0;
   dn = 1.0;
   for (int i = 0; i < increments; i++)
   {
      const ReferenceJet2 denominator =
         1.0 - parameter * sn * sn * sn_increment * sn_increment;
      const ReferenceJet2 sn_next =
         (sn * cn_increment * dn_increment +
          sn_increment * cn * dn) / denominator;
      const ReferenceJet2 cn_next =
         (cn * cn_increment - sn * sn_increment * dn * dn_increment) /
         denominator;
      const ReferenceJet2 dn_next =
         (dn * dn_increment - parameter * sn * sn_increment * cn *
          cn_increment) / denominator;
      sn = sn_next;
      cn = cn_next;
      dn = dn_next;
   }
}

MFEM_HOST_DEVICE void ExactTaylorGreenTrajectory(
   const ReferenceJet2 initial_x[2], real_t time, ReferenceJet2 x[2])
{
   using std::cos;
   using std::sin;
   const ReferenceJet2 sin_x = future::sin(initial_x[0] * M_PI);
   const ReferenceJet2 cos_x = future::cos(initial_x[0] * M_PI);
   const ReferenceJet2 sin_y = future::sin(initial_x[1] * M_PI);
   const ReferenceJet2 cos_y = future::cos(initial_x[1] * M_PI);
   const ReferenceJet2 streamline = sin_x * sin_y;
   const ReferenceJet2 parameter = 1.0 - streamline * streamline;

   if (ReferenceValue(parameter) <= 1e-28)
   {
      // The vortex center is stationary.  Its flow-map gradient is the
      // rotation generated by the linearized Taylor--Green velocity, and
      // symmetry makes the second derivative zero at the center.
      const real_t cosine = cos(M_PI * time);
      const real_t sine = sin(M_PI * time);
      x[0] = ReferenceConstant(0.5);
      x[1] = ReferenceConstant(0.5);
      x[0].value.gradient[0] = cosine;
      x[0].value.gradient[1] = -sine;
      x[1].value.gradient[0] = sine;
      x[1].value.gradient[1] = cosine;
      x[0].gradient[0].value = cosine;
      x[0].gradient[1].value = -sine;
      x[1].gradient[0].value = sine;
      x[1].gradient[1].value = cosine;
      return;
   }

   const ReferenceJet2 modulus = future::sqrt(parameter);
   const ReferenceJet2 sn_initial = cos_x / modulus;
   const ReferenceJet2 cn_initial = sin_x * cos_y / modulus;
   const ReferenceJet2 dn_initial = sin_x;
   ReferenceJet2 sn_time, cn_time, dn_time;
   JacobiElliptic(parameter, M_PI * time, sn_time, cn_time, dn_time);
   const ReferenceJet2 denominator =
      1.0 - parameter * sn_initial * sn_initial * sn_time * sn_time;
   const ReferenceJet2 sn =
      (sn_initial * cn_time * dn_time -
       sn_time * cn_initial * dn_initial) / denominator;
   const ReferenceJet2 cn =
      (cn_initial * cn_time +
       sn_initial * sn_time * dn_initial * dn_time) / denominator;
   const ReferenceJet2 dn =
      (dn_initial * dn_time + parameter * sn_initial * sn_time *
       cn_initial * cn_time) / denominator;
   x[0] = future::acos(modulus * sn) / M_PI;
   x[1] = future::acos(modulus * cn / dn) / M_PI;
}

template <int DIM>
MFEM_HOST_DEVICE void TaylorGreenLagrangianManufacturedCoefficients(
   const vecd_t<DIM> &initial_position, real_t time, real_t final_time,
   vecd_t<DIM> &lambda_x, vecd_t<DIM> &lambda_v, real_t &lambda_e,
   vecd_t<DIM> &running_x, vecd_t<DIM> &running_v, real_t &running_e)
{
   static_assert(DIM == 2,
                 "the manufactured Lagrangian adjoint is two-dimensional");
   ReferenceJet2 initial_x[DIM] =
   {
      ReferenceVariable(initial_position(0), 0),
      ReferenceVariable(initial_position(1), 1)
   };
   ReferenceJet2 exact_x[DIM];
   ExactTaylorGreenTrajectory(initial_x, time, exact_x);

   const ReferenceJet2 sin_x = future::sin(exact_x[0] * M_PI);
   const ReferenceJet2 cos_x = future::cos(exact_x[0] * M_PI);
   const ReferenceJet2 sin_y = future::sin(exact_x[1] * M_PI);
   const ReferenceJet2 cos_y = future::cos(exact_x[1] * M_PI);
   ReferenceJet2 exact_v[DIM];
   exact_v[0] = sin_x * cos_y;
   exact_v[1] = -cos_x * sin_y;
   constexpr real_t gamma_minus_one = 2.0 / 3.0;
   const ReferenceJet2 exact_pressure =
      1.0 + 0.25 * (future::cos(exact_x[0] * (2.0*M_PI)) +
                    future::cos(exact_x[1] * (2.0*M_PI)));
   const ReferenceJet2 exact_energy = exact_pressure / gamma_minus_one;
   const ReferenceJet2 exact_source = 3.0 / 8.0 * M_PI *
      (future::cos(exact_x[0] * (3.0*M_PI)) *
       future::cos(exact_x[1] * M_PI) -
       future::cos(exact_x[0] * M_PI) *
       future::cos(exact_x[1] * (3.0*M_PI)));

   const ReferenceJet2 sin_initial_x = future::sin(initial_x[0] * M_PI);
   const ReferenceJet2 sin_initial_y = future::sin(initial_x[1] * M_PI);
   const ReferenceJet2 sin_initial_x2 = sin_initial_x * sin_initial_x;
   const ReferenceJet2 sin_initial_y2 = sin_initial_y * sin_initial_y;
   const ReferenceJet2 phi = sin_initial_x2 * sin_initial_x2 *
                             sin_initial_x2 * sin_initial_y2 *
                             sin_initial_y2 * sin_initial_y2;
   const real_t tau = time / final_time;
   ReferenceJet2 lambda_x_jet[DIM], lambda_v_jet[DIM];
   ReferenceJet2 lambda_e_jet = phi * (1.0 + 3.0*tau);
   for (int i = 0; i < DIM; i++)
   {
      const real_t direction = i == 0 ? 1.0 : -1.0;
      lambda_x_jet[i] = phi * ((1.0 + tau) * direction);
      lambda_v_jet[i] = phi * ((1.0 + 2.0*tau) * direction);
      lambda_x(i) = ReferenceValue(lambda_x_jet[i]);
      lambda_v(i) = ReferenceValue(lambda_v_jet[i]);
   }
   lambda_e = ReferenceValue(lambda_e_jet);

   ReferenceJet1 deformation[DIM][DIM];
   ReferenceJet1 velocity_gradient[DIM][DIM];
   ReferenceJet1 lambda_v_gradient[DIM][DIM];
   for (int i = 0; i < DIM; i++)
   {
      for (int j = 0; j < DIM; j++)
      {
         deformation[i][j] = DerivativeJet(exact_x[i], j);
         velocity_gradient[i][j] = DerivativeJet(exact_v[i], j);
         lambda_v_gradient[i][j] = DerivativeJet(lambda_v_jet[i], j);
      }
   }
   const ReferenceJet1 determinant =
      deformation[0][0] * deformation[1][1] -
      deformation[0][1] * deformation[1][0];
   ReferenceJet1 inverse_transpose[DIM][DIM];
   inverse_transpose[0][0] = deformation[1][1] / determinant;
   inverse_transpose[0][1] = -deformation[1][0] / determinant;
   inverse_transpose[1][0] = -deformation[0][1] / determinant;
   inverse_transpose[1][1] = deformation[0][0] / determinant;

   const ReferenceJet1 lambda_e_first = FirstJet(lambda_e_jet);
   const ReferenceJet1 energy_first = FirstJet(exact_energy);
   const ReferenceJet1 source_first = FirstJet(exact_source);
   ReferenceJet1 B[DIM][DIM], pressure_stress[DIM][DIM];
   for (int i = 0; i < DIM; i++)
   {
      for (int j = 0; j < DIM; j++)
      {
         B[i][j] = -lambda_v_gradient[i][j] +
                   lambda_e_first * velocity_gradient[i][j];
         pressure_stress[i][j] =
            -gamma_minus_one * energy_first * inverse_transpose[i][j];
      }
   }

   ReferenceJet1 coordinate_flux[DIM][DIM];
   for (int i = 0; i < DIM; i++)
   {
      for (int j = 0; j < DIM; j++)
      {
         ReferenceJet1 geometric_flux{};
         for (int k = 0; k < DIM; k++)
         {
            for (int l = 0; l < DIM; l++)
            {
               geometric_flux = geometric_flux +
                  inverse_transpose[i][k] * B[l][k] *
                  inverse_transpose[l][j];
            }
         }
         coordinate_flux[i][j] =
            gamma_minus_one * energy_first * geometric_flux +
            lambda_e_first * source_first * inverse_transpose[i][j];
      }
   }

   real_t source_spatial_gradient[DIM];
   for (int i = 0; i < DIM; i++)
   {
      source_spatial_gradient[i] = 0.0;
      for (int j = 0; j < DIM; j++)
      {
         source_spatial_gradient[i] += inverse_transpose[i][j].value *
                                       exact_source.value.gradient[j];
      }
   }
   for (int i = 0; i < DIM; i++)
   {
      real_t coordinate_divergence = 0.0;
      real_t velocity_divergence = 0.0;
      for (int j = 0; j < DIM; j++)
      {
         coordinate_divergence += coordinate_flux[i][j].gradient[j];
         const ReferenceJet1 velocity_flux =
            lambda_e_first * pressure_stress[i][j];
         velocity_divergence += velocity_flux.gradient[j];
      }
      const real_t adjoint_x = -coordinate_divergence +
                               lambda_e * source_spatial_gradient[i];
      const real_t adjoint_v = lambda_x(i) - velocity_divergence;
      const real_t direction = i == 0 ? 1.0 : -1.0;
      running_x(i) = -ReferenceValue(phi) / final_time * direction - adjoint_x;
      running_v(i) = -2.0 * ReferenceValue(phi) / final_time * direction -
                     adjoint_v;
   }
   real_t contraction = 0.0;
   for (int i = 0; i < DIM; i++)
   {
      for (int j = 0; j < DIM; j++)
      {
         contraction += B[i][j].value * inverse_transpose[i][j].value;
      }
   }
   const real_t adjoint_e = -gamma_minus_one * contraction;
   running_e = -3.0 * ReferenceValue(phi) / final_time - adjoint_e;
}

template <int DIM>
struct TaylorGreenLagrangianObjectiveQFunction
{
   static_assert(DIM == 2,
                 "the manufactured Lagrangian adjoint is two-dimensional");
   using dvec = vecd_t<DIM, dscalar_t>;
   using vec = vecd_t<DIM>;
   using mat = matd_t<DIM>;

   real_t final_time;
   real_t terminal;

   MFEM_HOST_DEVICE inline
   void operator()(const dvec &x, const dvec &v, const dscalar_t &energy,
                   const vec &initial_x, const mat &J0, const real_t &time,
                   const real_t &weight, dscalar_t &value) const
   {
      vec lambda_x, lambda_v, running_x, running_v;
      real_t lambda_e, running_e;
      TaylorGreenLagrangianManufacturedCoefficients<DIM>(
         initial_x, time, final_time, lambda_x, lambda_v, lambda_e,
         running_x, running_v, running_e);
      const real_t material_measure = det(J0) * weight;
      value = (terminal != 0.0 ? lambda_e : running_e) * energy;
      for (int i = 0; i < DIM; i++)
      {
         value += (terminal != 0.0 ? lambda_x(i) : running_x(i)) * x(i) +
                  (terminal != 0.0 ? lambda_v(i) : running_v(i)) * v(i);
      }
      value *= material_measure;
   }
};

std::shared_ptr<DifferentiableOperator> CreateLagrangianObjective(
   ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
   const IntegrationRule &ir, int qfunction_backend,
   real_t final_time, bool terminal)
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
         FieldDescriptor{COORDINATES0, &H1},
         FieldDescriptor{LAGRANGIAN_MANUFACTURED_TIME, &L2}
      };
      std::vector outputs
      {
         FieldDescriptor{LAGRANGIAN_MANUFACTURED_VALUE, &L2}
      };
      auto objective = std::make_shared<DifferentiableOperator>(
                          inputs, outputs, mesh);
      future::tuple kernel_inputs =
      {
         Value<COORDINATES>{}, Value<VELOCITY>{},
         Value<INTERNAL_ENERGY>{},
         Value<COORDINATES0>{}, Gradient<COORDINATES0>{},
         Value<LAGRANGIAN_MANUFACTURED_TIME>{}, Weight{}
      };
      future::tuple kernel_outputs =
      {
         Value<LAGRANGIAN_MANUFACTURED_VALUE>{}
      };
      auto derivatives = std::integer_sequence<size_t, COORDINATES, VELOCITY,
           INTERNAL_ENERGY> {};
      TaylorGreenLagrangianObjectiveQFunction<2> qf
      {
         final_time, terminal ? 1.0 : 0.0
      };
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

class TaylorGreenLagrangianObjective
{
private:
   Vector initial_coordinates, time_values, output_ones;
   std::shared_ptr<DifferentiableOperator> terminal, running;

   MultiVector Inputs(const AdjointState &state, real_t time)
   {
      time_values = time;
      return MultiVector{state.x, state.v, state.e,
                         initial_coordinates, time_values};
   }

   void Gradient(DifferentiableOperator &objective,
                 const AdjointState &state, real_t time,
                 AdjointState &gradient)
   {
      gradient.x = 0.0;
      gradient.v = 0.0;
      gradient.e = 0.0;
      MultiVector inputs = Inputs(state, time);
      MultiVector output_lambda{output_ones};
      for (auto field :
           {
              std::pair{COORDINATES, &AdjointState::x},
              std::pair{VELOCITY, &AdjointState::v},
              std::pair{INTERNAL_ENERGY, &AdjointState::e}
           })
      {
         MultiVector output{gradient.*field.second};
         objective.GetDerivative(field.first, inputs)->MultTranspose(
            output_lambda, output);
      }
   }

public:
   TaylorGreenLagrangianObjective(
      ParFiniteElementSpace &H1, ParFiniteElementSpace &L2,
      const Vector &initial_x, const IntegrationRule &ir,
      int qfunction_backend, real_t final_time) :
      initial_coordinates(initial_x), time_values(L2.GetTrueVSize()),
      output_ones(L2.GetTrueVSize()),
      terminal(CreateLagrangianObjective(H1, L2, ir, qfunction_backend,
                                         final_time, true)),
      running(CreateLagrangianObjective(H1, L2, ir, qfunction_backend,
                                        final_time, false))
   {
      output_ones = 1.0;
   }

   void TerminalGradient(const AdjointState &state, real_t time,
                         AdjointState &gradient)
   {
      Gradient(*terminal, state, time, gradient);
   }

   void RunningGradient(const AdjointState &state, real_t time,
                        AdjointState &gradient)
   {
      Gradient(*running, state, time, gradient);
   }
};

void ExactInitialLagrangianVectorAdjoint(const Vector &a, Vector &lambda)
{
   const real_t phi = std::pow(std::sin(M_PI * a(0)), 6) *
                      std::pow(std::sin(M_PI * a(1)), 6);
   lambda.SetSize(2);
   lambda(0) = phi;
   lambda(1) = -phi;
}

real_t ExactInitialLagrangianEnergyAdjoint(const Vector &a)
{
   return std::pow(std::sin(M_PI * a(0)), 6) *
          std::pow(std::sin(M_PI * a(1)), 6);
}

constexpr int WEIGHTED_ENERGY_VALUE = 24;
constexpr real_t WEIGHT_AMPLITUDE = 0.25;
constexpr real_t GAMMA = 5.0 / 3.0;

template <typename T>
MFEM_HOST_DEVICE T TaylorGreenWeight(const T &x1, const T &x2)
{
   using std::sin;
   const T s1 = sin(M_PI * x1), s2 = sin(M_PI * x2);
   const T s1_squared = s1 * s1, s2_squared = s2 * s2;
   return 1.0 + WEIGHT_AMPLITUDE *
          s1_squared * s1_squared * s1_squared *
          s2_squared * s2_squared * s2_squared;
}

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
      const dscalar_t weight = TaylorGreenWeight(x(0), x(1));
      const dscalar_t s1 = sin(M_PI * x(0)), s2 = sin(M_PI * x(1));
      const dscalar_t s1_squared = s1 * s1, s2_squared = s2 * s2;
      const dscalar_t s1_fourth = s1_squared * s1_squared;
      const dscalar_t s2_fourth = s2_squared * s2_squared;
      dvec weight_gradient;
      weight_gradient(0) = 6.0 * M_PI * WEIGHT_AMPLITUDE *
                           s1_fourth * s1 * cos(M_PI * x(0)) *
                           s2_fourth * s2_squared;
      weight_gradient(1) = 6.0 * M_PI * WEIGHT_AMPLITUDE *
                           s1_fourth * s1_squared *
                           s2_fourth * s2 * cos(M_PI * x(1));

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
      const dscalar_t weight = TaylorGreenWeight(x(0), x(1));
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

   MultiVector Inputs(const AdjointState &state)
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

   void Gradient(const AdjointState &state, AdjointState &gradient)
   {
      gradient.x = 0.0;
      gradient.v = 0.0;
      gradient.e = 0.0;
      MultiVector inputs = Inputs(state);
      MultiVector output_lambda{output_ones};
      for (auto field :
           {
              std::pair{COORDINATES, &AdjointState::x},
              std::pair{VELOCITY, &AdjointState::v},
              std::pair{INTERNAL_ENERGY, &AdjointState::e}
           })
      {
         MultiVector output{gradient.*field.second};
         objective->GetDerivative(field.first, inputs)->MultTranspose(
            output_lambda, output);
      }
   }

   real_t Value(const AdjointState &state)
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

void SetZeroGradient(const AdjointState &,
                     real_t, AdjointState &gradient)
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
   return TaylorGreenWeight(a(0), a(1));
}

void ExactWeightedEnergyPositionAdjoint(const Vector &a, Vector &lambda)
{
   const real_t total_energy = ExactTotalSpecificEnergy(a);
   lambda.SetSize(2);
   lambda(0) = 6.0 * M_PI * WEIGHT_AMPLITUDE * total_energy *
               std::pow(std::sin(M_PI * a(0)), 5) *
               std::cos(M_PI * a(0)) *
               std::pow(std::sin(M_PI * a(1)), 6);
   lambda(1) = 6.0 * M_PI * WEIGHT_AMPLITUDE * total_energy *
               std::pow(std::sin(M_PI * a(0)), 6) *
               std::pow(std::sin(M_PI * a(1)), 5) *
               std::cos(M_PI * a(1));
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

void ZeroVectorCoefficient(const Vector &x, Vector &value)
{
   value.SetSize(x.Size());
   value = 0.0;
}

real_t ZeroCoefficient(const Vector &)
{
   return 0.0;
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

bool RunAdjoint(AdjointODESolver &solver, const bool kinetic_energy,
                const bool weighted_energy, ParFiniteElementSpace &H1,
                ParFiniteElementSpace &L2,
                const Array<int> &essential_velocity_tdofs,
                Coefficient &rho0_coefficient, const ParGridFunction &rho0,
                ParGridFunction &material, const BlockVector &initial_state,
                const IntegrationRule &ir, const int qfunction_backend,
                LagrangianHydroOperator &hydro, const real_t final_time,
                const int checkpoint_interval,
                const bool save_gradients, const bool visualization)
{
   MFEM_VERIFY(!kinetic_energy || !hydro.taylor_source,
               "the triple-point kinetic-energy adjoint must not use the "
               "Taylor--Green source");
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

   std::unique_ptr<TaylorGreenLagrangianObjective> lagrangian_objective;
   std::unique_ptr<TaylorGreenWeightedEnergyObjective> weighted_objective;
   std::unique_ptr<KineticEnergyObjective> kinetic_objective;
   if (kinetic_energy)
   {
      kinetic_objective = std::make_unique<KineticEnergyObjective>(
                             H1, L2, rho0, initial_x, hydro);
   }
   else if (weighted_energy)
   {
      weighted_objective = std::make_unique<TaylorGreenWeightedEnergyObjective>(
                              H1, L2, rho0, initial_x, ir, qfunction_backend);
   }
   else
   {
      lagrangian_objective = std::make_unique<TaylorGreenLagrangianObjective>(
                                H1, L2, initial_x, ir, qfunction_backend,
                                final_time);
   }
   const auto terminal_gradient =
      [&](const AdjointState &state, real_t time, AdjointState &gradient)
   {
      if (kinetic_energy) { kinetic_objective->Gradient(state, gradient); }
      else if (weighted_energy)
      {
         weighted_objective->Gradient(state, gradient);
      }
      else { lagrangian_objective->TerminalGradient(state, time, gradient); }
   };
   const auto running_gradient =
      [&](const AdjointState &state, real_t time, AdjointState &gradient)
   {
      if (kinetic_energy || weighted_energy)
      {
         SetZeroGradient(state, time, gradient);
      }
      else { lagrangian_objective->RunningGradient(state, time, gradient); }
   };
   std::shared_ptr<DifferentiableOperator> source = hydro.taylor_source_mf;
   if (weighted_energy)
   {
      source = CreateWeightedEnergySource(H1, L2, material, ir,
                                          qfunction_backend);
   }
   SourceOverride source_override(hydro, source);

   AdjointState gradient(h1_size, l2_size), final_state(h1_size, l2_size);
   ComputeAdjoint(solver, H1, L2, essential_velocity_tdofs,
                  rho0_coefficient, rho0, material, initial_state,
                  hydro, final_time, checkpoint_interval,
                  terminal_gradient, running_gradient, gradient, &final_state);

   AdjointState adjoint_fields(h1_size, l2_size);
   Array<int> no_essential_dofs;
   const bool constrain_position = kinetic_energy || weighted_energy;
   const Array<int> &position_essential_tdofs =
      constrain_position ? essential_velocity_tdofs : no_essential_dofs;
   Vector position_gradient(gradient.x);
   if (constrain_position)
   {
      position_gradient.SetSubVector(essential_velocity_tdofs, 0.0);
   }
   ApplyLagrangianInverseMass(H1, true, ir, position_essential_tdofs,
                              position_gradient, adjoint_fields.x);
   if (constrain_position)
   {
      adjoint_fields.x.SetSubVector(essential_velocity_tdofs, 0.0);
   }
   ApplyLagrangianInverseMass(H1, true, ir, essential_velocity_tdofs,
                              gradient.v, adjoint_fields.v);
   if (kinetic_energy)
   {
      adjoint_fields.v.SetSubVector(essential_velocity_tdofs, 0.0);
   }
   ApplyLagrangianInverseMass(L2, false, ir, no_essential_dofs,
                              gradient.e, adjoint_fields.e);

   ParGridFunction lambda_x_gf(&H1), lambda_v_gf(&H1), lambda_e_gf(&L2);
   lambda_x_gf.SetFromTrueDofs(adjoint_fields.x);
   lambda_v_gf.SetFromTrueDofs(adjoint_fields.v);
   lambda_e_gf.SetFromTrueDofs(adjoint_fields.e);

   if (kinetic_energy)
   {
      VectorFunctionCoefficient zero_vector(H1.GetVDim(),
                                            ZeroVectorCoefficient);
      FunctionCoefficient zero_scalar(ZeroCoefficient);
      const real_t x_norm = lambda_x_gf.ComputeL2Error(zero_vector);
      const real_t v_norm = lambda_v_gf.ComputeL2Error(zero_vector);
      const real_t e_norm = lambda_e_gf.ComputeL2Error(zero_scalar);
      const real_t kinetic_value = kinetic_objective->Value(final_state);
      if (Mpi::Root())
      {
         out << std::scientific << std::setprecision(16)
             << "\nViscous Lagrangian kinetic-energy adjoint\n"
             << "  final time                       = " << final_time << '\n'
             << "  time integrator                  = CFL-adaptive "
             << solver.Name() << '\n'
             << "  terminal kinetic energy          = "
             << kinetic_value << '\n'
             << "  initial position-gradient L2     = " << x_norm << '\n'
             << "  initial velocity-gradient L2     = " << v_norm << '\n'
             << "  initial energy-gradient L2       = " << e_norm << '\n';
      }

      if (visualization)
      {
         const char vishost[] = "localhost";
         constexpr int visport = 19916;
         constexpr int window_size = 500;

         // Show the final density on the deformed mesh.
         ParGridFunction final_coordinates(&H1), final_density(&L2);
         final_coordinates.SetFromTrueDofs(final_state.x);
         H1.GetParMesh()->NewNodes(final_coordinates, false);
         hydro.ComputeDensity(final_density);
         socketstream final_socket;
         VisualizeField(final_socket, vishost, visport, final_density,
                        "Final density", 0, 0, window_size, window_size);

         // Initial gradients belong on the initial mesh.
         hydro.UpdateMesh(initial_state);
         hydro.ResetQuadratureData();
         socketstream gradient_socket;
         VisualizeField(gradient_socket, vishost, visport, lambda_e_gf,
                        "Gradient of final kinetic energy with respect to "
                        "initial energy",
                        window_size + 10, 0, window_size, window_size);

         socketstream position_gradient_socket;
         VisualizeField(position_gradient_socket, vishost, visport,
                        lambda_x_gf,
                        "Gradient of final kinetic energy with respect to "
                        "initial position",
                        2 * (window_size + 10), 0, window_size, window_size,
                        true);
      }

      if (save_gradients)
      {
         H1.GetParMesh()->SaveAsOne("triple-point-adjoint.mesh");
         lambda_x_gf.SaveAsOne("triple-point-initial-gradient-x.gf");
         lambda_v_gf.SaveAsOne("triple-point-initial-gradient-v.gf");
         lambda_e_gf.SaveAsOne("triple-point-initial-gradient-e.gf");
         if (Mpi::Root())
         {
            out << "  saved initial-gradient fields    = "
                << "triple-point-initial-gradient-{x,v,e}.gf\n";
         }
      }

      return std::isfinite(kinetic_value) && std::isfinite(x_norm) &&
             std::isfinite(v_norm) && std::isfinite(e_norm);
   }

   VectorFunctionCoefficient exact_x(
      2, weighted_energy ? ExactWeightedEnergyPositionAdjoint :
         ExactInitialLagrangianVectorAdjoint);
   VectorFunctionCoefficient exact_v(
      2, weighted_energy ? ExactWeightedEnergyVelocityAdjoint :
         ExactInitialLagrangianVectorAdjoint);
   FunctionCoefficient exact_e(
      weighted_energy ? ExactWeightedEnergyEnergyAdjoint :
                        ExactInitialLagrangianEnergyAdjoint);
   const real_t x_error = lambda_x_gf.ComputeL2Error(exact_x);
   const real_t v_error = lambda_v_gf.ComputeL2Error(exact_v);
   const real_t e_error = lambda_e_gf.ComputeL2Error(exact_e);
   const real_t combined_error =
      std::sqrt(x_error*x_error + v_error*v_error + e_error*e_error);
   const real_t objective_value =
      weighted_energy ? weighted_objective->Value(final_state) : 0.0;
   constexpr real_t exact_objective = 7.0 / 4.0 +
                                    WEIGHT_AMPLITUDE * 1675.0 / 16384.0;
   const long long global_elements = H1.GetMesh()->GetGlobalNE();
   const HYPRE_BigInt global_h1_size = H1.GlobalTrueVSize();
   const HYPRE_BigInt global_l2_size = L2.GlobalTrueVSize();

   if (Mpi::Root())
   {
      out << std::scientific << std::setprecision(16)
          << "\nTaylor--Green "
          << (weighted_energy ? "endpoint-only weighted-energy" :
                                "direct Lagrangian")
          << " manufactured-adjoint sample\n"
          << "  elements                         = " << global_elements << '\n'
          << "  H1 true dofs                     = " << global_h1_size << '\n'
          << "  L2 true dofs                     = " << global_l2_size << '\n'
          << "  time integrator                  = CFL-adaptive "
          << solver.Name() << '\n'
          << "  final time                       = " << final_time << '\n';
      if (weighted_energy)
      {
         out << "  endpoint objective               = " << objective_value << '\n'
             << "  exact endpoint objective         = " << exact_objective << '\n'
             << "  endpoint objective error         = "
             << std::abs(objective_value - exact_objective) << '\n';
      }
      out << "  initial coordinate-adjoint error = " << x_error << '\n'
          << "  initial velocity-adjoint error   = " << v_error << '\n'
          << "  initial energy-adjoint error     = " << e_error << '\n'
          << "  combined initial-adjoint error   = " << combined_error << '\n';
   }

   return std::isfinite(combined_error) &&
          (!weighted_energy || std::isfinite(objective_value));
}

} // namespace mfem::hydrodynamics
