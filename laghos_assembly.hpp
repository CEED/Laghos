// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.
//
// This file is part of CEED, a collection of benchmarks, miniapps, software
// libraries and APIs for efficient high-order finite element and spectral
// element discretizations for exascale applications. For more information and
// source code availability see http://github.com/ceed.
//
// The CEED research is supported by the Exascale Computing Project 17-SC-20-SC,
// a collaborative effort of two U.S. Department of Energy organizations (Office
// of Science and the National Nuclear Security Administration) responsible for
// the planning and preparation of a capable exascale ecosystem, including
// software, applications, hardware, advanced system engineering and early
// testbed platforms, in support of the nation's exascale computing imperative.

#ifndef MFEM_LAGHOS_ASSEMBLY
#define MFEM_LAGHOS_ASSEMBLY

#include "mfem.hpp"
#include "general/forall.hpp"
#include "linalg/dtensor.hpp"

namespace mfem
{

namespace hydrodynamics
{

// Container for all data needed at quadrature points.
struct QuadratureData
{
   // Reference to physical Jacobian for the initial mesh.
   // These are computed only at time zero and stored here.
   DenseTensor Jac0inv;

   // Quadrature data used for full/partial assembly of the force operator.
   // At each quadrature point, it combines the stress, inverse Jacobian,
   // determinant of the Jacobian and the integration weight.
   // It must be recomputed in every time step.
   DenseTensor stressJinvT;

   // Quadrature data used for full/partial assembly of the mass matrices.
   // At time zero, we compute and store (rho0 * det(J0) * qp_weight) at each
   // quadrature point. Note the at any other time, we can compute
   // rho = rho0 * det(J0) / det(J), representing the notion of pointwise mass
   // conservation.
   Vector rho0DetJ0w;

   // Initial length scale. This represents a notion of local mesh size.
   // We assume that all initial zones have similar size.
   double h0;

   // Estimate of the minimum time step over all quadrature points. This is
   // recomputed at every time step to achieve adaptive time stepping.
   double dt_est;

   QuadratureData(int dim, int NE, int quads_per_el)
      : Jac0inv(dim, dim, NE * quads_per_el),
        stressJinvT(NE * quads_per_el, dim, dim),
        rho0DetJ0w(NE * quads_per_el) { }
};

// This class is used only for visualization. It assembles (rho, phi) in each
// zone, which is used by LagrangianHydroOperator::ComputeDensity to do an L2
// projection of the density.
class DensityIntegrator : public LinearFormIntegrator
{
   using LinearFormIntegrator::AssembleRHSElementVect;
private:
   const QuadratureData &qdata;

public:
   DensityIntegrator(QuadratureData &qdata) : qdata(qdata) { }
   virtual void AssembleRHSElementVect(const FiniteElement &fe,
                                       ElementTransformation &Tr,
                                       Vector &elvect);
};

// Performs full assembly for the force operator.
class ForceIntegrator : public BilinearFormIntegrator
{
private:
   const QuadratureData &qdata;
public:
   ForceIntegrator(QuadratureData &qdata) : qdata(qdata) { }
   virtual void AssembleElementMatrix2(const FiniteElement &trial_fe,
                                       const FiniteElement &test_fe,
                                       ElementTransformation &Tr,
                                       DenseMatrix &elmat);
};

// Precision profiling of PA kernels: compares the double and float results
// of a kernel per element (sensitivity) and collects the per-element maximum
// since the profiling was last enabled. Report() prints the elements with the
// highest and lowest collected sensitivity.
class PrecisionProfiler
{
   const ParMesh &pmesh;
   const int NE;
   bool enabled = false;
   Vector sens;
public:
   PrecisionProfiler(const ParMesh &pmesh, int NE) : pmesh(pmesh), NE(NE) { }
   // Enabling the profiling resets the collected element sensitivities.
   void Enable(bool enable)
   {
      enabled = enable;
      if (enable) { sens.SetSize(NE); sens = 0.0; }
   }
   bool Enabled() const { return enabled; }
   const Vector &GetSensitivity() const { return sens; }
   // Compares the element vectors out_d (double) and out_f (float) computed
   // from the element vector in.
   void Profile(const Vector &in, const Vector &out_d, const Vector &out_f);
   // Prints the extremes of the collected sensitivities (collective in MPI).
   void Report(const char *name) const;
};

// Performs partial assembly for the force operator.
class ForcePAOperator : public Operator
{
private:
   const int dim, NE;
   const QuadratureData &qdata;
   const ParFiniteElementSpace &H1, &L2;
   const Operator *H1R, *L2R;
   const IntegrationRule &ir1D;
   const int D1D, Q1D, L1D, H1sz, L2sz;
   const DofToQuad *L2D2Q, *H1D2Q;
   mutable Vector X, Y;
   // Precision profiling: compare the double and float kernel results.
   mutable PrecisionProfiler prof;
   mutable Vector Rf; // float result
public:
   ForcePAOperator(const QuadratureData&,
                   ParFiniteElementSpace&,
                   ParFiniteElementSpace&,
                   const IntegrationRule&);
   virtual void Mult(const Vector&, Vector&) const;
   virtual void MultTranspose(const Vector&, Vector&) const;
   // When enabled, every Mult/MultTranspose also runs the kernels in double
   // and float precision and collects the relative difference of the results.
   // Enabling the profiling resets the collected element sensitivities.
   void SetPrecisionProfiling(bool enable) { prof.Enable(enable); }
   // Element sensitivities collected since profiling was last enabled.
   const Vector &GetPrecisionSensitivity() const
   { return prof.GetSensitivity(); }
   // Reports the extremes of the collected sensitivities.
   void ReportPrecisionProfiling() const { prof.Report("Force"); }
};

// Performs partial assembly for the velocity mass matrix.
class MassPAOperator : public Operator
{
private:
   const MPI_Comm comm;
   const int dim, NE, vsize;
   const ParFiniteElementSpace &fes;
   int ess_tdofs_count;
   Array<int> ess_tdofs;
   // Partial assembly of the mass integrator (imported from MFEM).
   const Operator *P, *ER;
   const DofToQuad *maps;
   const int D1D, Q1D;
   Vector pa_data;
   mutable Vector Xl, Yl, Xe, Ye;
   void AssemblePA(const IntegrationRule &ir, Coefficient &Q);
   // Precision profiling: compare the double and float kernel results.
   const char *prof_name;
   mutable PrecisionProfiler prof;
   mutable Vector Rf; // float result
public:
   MassPAOperator(ParFiniteElementSpace&, const IntegrationRule&, Coefficient&);
   virtual void Mult(const Vector&, Vector&) const;
   // Applies the mass matrix without the essential boundary conditions.
   void MultFull(const Vector &x, Vector &y) const;
   // Assembles the diagonal on the true dofs, without the essential boundary
   // conditions.
   virtual void AssembleDiagonal(Vector &diag) const;
   virtual void SetEssentialTrueDofs(Array<int>&);
   virtual void EliminateRHS(Vector&) const;
   // When enabled, every Mult/MultFull also runs the kernels in double and
   // float precision and collects the relative difference of the results.
   // Enabling the profiling resets the collected element sensitivities.
   void SetPrecisionProfiling(bool enable) { prof.Enable(enable); }
   // Element sensitivities collected since profiling was last enabled.
   const Vector &GetPrecisionSensitivity() const
   { return prof.GetSensitivity(); }
   // Reports the extremes of the collected sensitivities.
   void ReportPrecisionProfiling() const { prof.Report(prof_name); }
};

} // namespace hydrodynamics

} // namespace mfem

#endif // MFEM_LAGHOS_ASSEMBLY
