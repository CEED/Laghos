// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.
//
// This file is part of CEED, a collection of benchmarks, miniapps, software
// libraries and APIs for efficient high-order finite element and spectral
// element discretizations for exascale applications. For more information and
// source code availability see http://github.com/ceed.
//
// The CEED research is supported by the Exascale Computing Project (17-SC-20-SC)
// a collaborative effort of two U.S. Department of Energy organizations (Office
// of Science and the National Nuclear Security Administration) responsible for
// the planning and preparation of a capable exascale ecosystem, including
// software, applications, hardware, advanced system engineering and early
// testbed platforms, in support of the nation's exascale computing imperative.

#include "laghos_assembly.hpp"
#include <unordered_map>
#include <type_traits>

namespace mfem
{

namespace hydrodynamics
{

void DensityIntegrator::AssembleRHSElementVect(const FiniteElement &fe,
                                               ElementTransformation &Tr,
                                               Vector &elvect)
{
   const int nqp = IntRule->GetNPoints();
   Vector shape(fe.GetDof());
   elvect.SetSize(fe.GetDof());
   elvect = 0.0;
   for (int q = 0; q < nqp; q++)
   {
      fe.CalcShape(IntRule->IntPoint(q), shape);
      // Note that rhoDetJ = rho0DetJ0.
      shape *= qdata.rho0DetJ0w(Tr.ElementNo*nqp + q);
      elvect += shape;
   }
}

void ForceIntegrator::AssembleElementMatrix2(const FiniteElement &trial_fe,
                                             const FiniteElement &test_fe,
                                             ElementTransformation &Tr,
                                             DenseMatrix &elmat)
{
   const int e = Tr.ElementNo;
   const int nqp = IntRule->GetNPoints();
   const int dim = trial_fe.GetDim();
   const int h1dofs_cnt = test_fe.GetDof();
   const int l2dofs_cnt = trial_fe.GetDof();
   elmat.SetSize(h1dofs_cnt*dim, l2dofs_cnt);
   elmat = 0.0;
   DenseMatrix vshape(h1dofs_cnt, dim), loc_force(h1dofs_cnt, dim);
   Vector shape(l2dofs_cnt), Vloc_force(loc_force.Data(), h1dofs_cnt*dim);
   for (int q = 0; q < nqp; q++)
   {
      const IntegrationPoint &ip = IntRule->IntPoint(q);
      // Form stress:grad_shape at the current point.
      test_fe.CalcDShape(ip, vshape);
      for (int i = 0; i < h1dofs_cnt; i++)
      {
         for (int vd = 0; vd < dim; vd++) // Velocity components.
         {
            loc_force(i, vd) = 0.0;
            for (int gd = 0; gd < dim; gd++) // Gradient components.
            {
               const int eq = e*nqp + q;
               const double stressJinvT = qdata.stressJinvT(vd)(eq, gd);
               loc_force(i, vd) +=  stressJinvT * vshape(i,gd);
            }
         }
      }
      trial_fe.CalcShape(ip, shape);
      AddMultVWt(Vloc_force, shape, elmat);
   }
}

// Mass integrator kernels, imported from MFEM (fem/integ/
// bilininteg_mass_kernels.hpp), specialized for compile-time sizes.
namespace mass
{
constexpr int ipow(int x, int p) { return p == 0 ? 1 : x*ipow(x, p-1); }
constexpr int D(int D1D) { return (11 - D1D) / 2; }
constexpr int NBZ(int D1D)
{
   return ipow(2, D(D1D) >= 0 ? D(D1D) : 0);
}
constexpr int NBZ3D(int MDQ)
{
   return MDQ > 0 ? std::min<int>(
             (128 + MDQ * MDQ * MDQ - 1) / (MDQ * MDQ * MDQ), 64)
          : 1;
}
} // namespace mass

// Provides the data passed to the PA kernels as Array<fp_t>. When fp_t
// matches real_t, the original data is used directly (possibly through a
// non-owning alias) and no copy is made; otherwise, the data is converted
// to/from a temporary array.
template<typename fp_t>
class KernelData
{
   static constexpr bool native = std::is_same<fp_t, real_t>::value;
   Array<fp_t> arr;

   // Fills arr with the first size entries of mem converted to fp_t.
   void Convert(const Memory<real_t> &mem, const int size)
   {
      const real_t *src = mfem::Read(mem, size);
      arr.SetSize(size, Device::GetMemoryType());
      fp_t *dst = arr.Write();
      mfem::forall(size, [=] MFEM_HOST_DEVICE (int i)
      { dst[i] = static_cast<fp_t>(src[i]); });
   }

public:
   // Returns the array a as Array<fp_t>.
   const Array<fp_t> &Read(const Array<real_t> &a)
   {
      if constexpr (native) { return a; }
      else
      {
         Convert(a.GetMemory(), a.Size());
         return arr;
      }
   }

   // Returns the first size entries of mem as Array<fp_t>.
   const Array<fp_t> &Read(const Memory<real_t> &mem, const int size)
   {
      if constexpr (native) { arr.NewMemoryAndSize(mem, size, false); }
      else { Convert(mem, size); }
      return arr;
   }

   // Returns an Array<fp_t> of the given size for the kernel output. The
   // result must be stored back to mem with WriteBack().
   Array<fp_t> &Write(const Memory<real_t> &mem, const int size)
   {
      if constexpr (native) { arr.NewMemoryAndSize(mem, size, false); }
      else { arr.SetSize(size, Device::GetMemoryType()); }
      return arr;
   }

   // Stores the result written to the array from Write() into mem.
   void WriteBack(Memory<real_t> &mem, const int size)
   {
      // The alias was written instead of mem, so update the validity flags
      // of mem (both share the same host/device pointers).
      if constexpr (native) { mem.Sync(arr.GetMemory()); }
      else
      {
         const fp_t *src = arr.Read();
         real_t *dst = mfem::Write(mem, size);
         mfem::forall(size, [=] MFEM_HOST_DEVICE (int i)
         { dst[i] = static_cast<real_t>(src[i]); });
      }
   }
};


template<typename fp_t, int D1D, int Q1D, int NBZ>
MFEM_HOST_DEVICE inline
void SmemPAMassApply2D_Element(const int e,
                               const int NE,
                               const fp_t *b_,
                               const fp_t *d_,
                               const fp_t *x_,
                               fp_t *y_)
{
   constexpr int MQ1 = Q1D;
   constexpr int MD1 = D1D;
   constexpr int MDQ = (MQ1 > MD1) ? MQ1 : MD1;

   auto b = DeviceTensor<2,const fp_t>(b_, Q1D, D1D);
   auto D = DeviceTensor<3,const fp_t>(d_, Q1D, Q1D, NE);
   auto x = DeviceTensor<3,const fp_t>(x_, D1D, D1D, NE);
   auto Y = DeviceTensor<3,fp_t>(y_, D1D, D1D, NE);

   const int tidz = MFEM_THREAD_ID(z);

   MFEM_SHARED fp_t BBt[MQ1*MD1];
   fp_t (*B)[MD1] = (fp_t (*)[MD1]) BBt;
   fp_t (*Bt)[MQ1] = (fp_t (*)[MQ1]) BBt;
   MFEM_SHARED fp_t sm0[NBZ][MDQ*MDQ];
   MFEM_SHARED fp_t sm1[NBZ][MDQ*MDQ];
   fp_t (*X)[MD1] = (fp_t (*)[MD1]) (sm0 + tidz);
   fp_t (*DQ)[MQ1] = (fp_t (*)[MQ1]) (sm1 + tidz);
   fp_t (*QQ)[MQ1] = (fp_t (*)[MQ1]) (sm0 + tidz);
   fp_t (*QD)[MD1] = (fp_t (*)[MD1]) (sm1 + tidz);

   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         X[dy][dx] = x(dx,dy,e);
      }
   }
   if (tidz == 0)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(q,x,Q1D)
         {
            B[q][dy] = b(q,dy);
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         fp_t dq = 0.0;
         for (int dx = 0; dx < D1D; ++dx)
         {
            dq += X[dy][dx] * B[qx][dx];
         }
         DQ[dy][qx] = dq;
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(qy,y,Q1D)
   {
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         fp_t qq = 0.0;
         for (int dy = 0; dy < D1D; ++dy)
         {
            qq += DQ[dy][qx] * B[qy][dy];
         }
         QQ[qy][qx] = qq * D(qx, qy, e);
      }
   }
   MFEM_SYNC_THREAD;
   if (tidz == 0)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(q,x,Q1D)
         {
            Bt[dy][q] = b(q,dy);
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(qy,y,Q1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         fp_t dq = 0.0;
         for (int qx = 0; qx < Q1D; ++qx)
         {
            dq += QQ[qy][qx] * Bt[dx][qx];
         }
         QD[qy][dx] = dq;
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         fp_t dd = 0.0;
         for (int qy = 0; qy < Q1D; ++qy)
         {
            dd += (QD[qy][dx] * Bt[dy][qy]);
         }
         Y(dx, dy, e) = dd;
      }
   }
}

template<typename fp_t, int D1D, int Q1D, int TBATCH>
MFEM_HOST_DEVICE inline
void SmemPAMassApply3D_Element(const int e, const int NE, const fp_t *b_,
                               const fp_t *d_, const fp_t *x_, fp_t *y_)
{
   static_assert(TBATCH > 0, "TBATCH must be positive");
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
   constexpr int tbatch = TBATCH;
   const int tidz = MFEM_THREAD_ID(z);
#else
   // host always batch size 1
   constexpr int tbatch = 1;
   constexpr int tidz = 0;
#endif
   constexpr int MQ1 = Q1D;
   constexpr int MD1 = D1D;
   constexpr int MDQ = (MQ1 > MD1) ? MQ1 : MD1;

   auto b = DeviceTensor<2,const fp_t>(b_, Q1D, D1D);
   auto d = DeviceTensor<4,const fp_t>(d_, Q1D, Q1D, Q1D, NE);
   auto x = DeviceTensor<4,const fp_t>(x_, D1D, D1D, D1D, NE);
   auto y = DeviceTensor<4,fp_t>(y_, D1D, D1D, D1D, NE);

   MFEM_SHARED fp_t sDQ[MQ1*MD1];
   fp_t (*B)[MD1] = (fp_t (*)[MD1]) sDQ;
   fp_t (*Bt)[MQ1] = (fp_t (*)[MQ1]) sDQ;
   MFEM_SHARED fp_t sm0[tbatch][MDQ*MDQ*MDQ];
   MFEM_SHARED fp_t sm1[tbatch][MDQ*MDQ*MDQ];
   fp_t (*X)[MD1][MD1]   = (fp_t (*)[MD1][MD1]) (sm0+tidz);
   fp_t (*DDQ)[MD1][MQ1] = (fp_t (*)[MD1][MQ1]) (sm1+tidz);
   fp_t (*DQQ)[MQ1][MQ1] = (fp_t (*)[MQ1][MQ1]) (sm0+tidz);
   fp_t (*QQQ)[MQ1][MQ1] = (fp_t (*)[MQ1][MQ1]) (sm1+tidz);
   fp_t (*QQD)[MQ1][MD1] = (fp_t (*)[MQ1][MD1]) (sm0+tidz);
   fp_t (*QDD)[MD1][MD1] = (fp_t (*)[MD1][MD1]) (sm1+tidz);
   MFEM_FOREACH_THREAD(dy, y, D1D)
   {
      MFEM_FOREACH_THREAD(dx, x, D1D)
      {
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; ++dz)
         {
            X[dz][dy][dx] = x(dx, dy, dz, e);
         }
      }
      MFEM_FOREACH_THREAD(dx, x, Q1D) { B[dx][dy] = b(dx, dy); }
   }
   if (tidz == 0)
   {
      MFEM_FOREACH_THREAD(dy, y, D1D)
      {
         MFEM_FOREACH_THREAD(dx, x, Q1D) { B[dx][dy] = b(dx, dy); }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(dy, y, D1D)
   {
      MFEM_FOREACH_THREAD(qx, x, Q1D)
      {
         fp_t u[D1D];
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; dz++)
         {
            u[dz] = 0;
         }
         MFEM_UNROLL(MD1)
         for (int dx = 0; dx < D1D; ++dx)
         {
            MFEM_UNROLL(MD1)
            for (int dz = 0; dz < D1D; ++dz)
            {
               u[dz] += X[dz][dy][dx] * B[qx][dx];
            }
         }
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; ++dz)
         {
            DDQ[dz][dy][qx] = u[dz];
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(qy, y, Q1D)
   {
      MFEM_FOREACH_THREAD(qx, x, Q1D)
      {
         fp_t u[D1D];
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; dz++)
         {
            u[dz] = 0;
         }
         MFEM_UNROLL(MD1)
         for (int dy = 0; dy < D1D; ++dy)
         {
            MFEM_UNROLL(MD1)
            for (int dz = 0; dz < D1D; dz++)
            {
               u[dz] += DDQ[dz][dy][qx] * B[qy][dy];
            }
         }
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; dz++)
         {
            DQQ[dz][qy][qx] = u[dz];
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(qy, y, Q1D)
   {
      MFEM_FOREACH_THREAD(qx, x, Q1D)
      {
         fp_t u[Q1D];
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; qz++)
         {
            u[qz] = 0;
         }
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; ++dz)
         {
            MFEM_UNROLL(MQ1)
            for (int qz = 0; qz < Q1D; qz++)
            {
               u[qz] += DQQ[dz][qy][qx] * B[qz][dz];
            }
         }
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; qz++)
         {
            QQQ[qz][qy][qx] = u[qz] * d(qx, qy, qz, e);
         }
      }
   }
   MFEM_SYNC_THREAD;
   if (tidz == 0)
   {
      MFEM_FOREACH_THREAD(di, y, D1D)
      {
         MFEM_FOREACH_THREAD(q, x, Q1D) { Bt[di][q] = b(q, di); }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(qy, y, Q1D)
   {
      MFEM_FOREACH_THREAD(dx, x, D1D)
      {
         fp_t u[Q1D];
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; ++qz)
         {
            u[qz] = 0;
         }
         MFEM_UNROLL(MQ1)
         for (int qx = 0; qx < Q1D; ++qx)
         {
            MFEM_UNROLL(MQ1)
            for (int qz = 0; qz < Q1D; ++qz)
            {
               u[qz] += QQQ[qz][qy][qx] * Bt[dx][qx];
            }
         }
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; ++qz)
         {
            QQD[qz][qy][dx] = u[qz];
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(dy, y, D1D)
   {
      MFEM_FOREACH_THREAD(dx, x, D1D)
      {
         fp_t u[Q1D];
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; ++qz)
         {
            u[qz] = 0;
         }
         MFEM_UNROLL(MQ1)
         for (int qy = 0; qy < Q1D; ++qy)
         {
            MFEM_UNROLL(MQ1)
            for (int qz = 0; qz < Q1D; ++qz)
            {
               u[qz] += QQD[qz][qy][dx] * Bt[dy][qy];
            }
         }
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; ++qz)
         {
            QDD[qz][dy][dx] = u[qz];
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(dy, y, D1D)
   {
      MFEM_FOREACH_THREAD(dx, x, D1D)
      {
         fp_t u[D1D];
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; ++dz)
         {
            u[dz] = 0;
         }
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; ++qz)
         {
            MFEM_UNROLL(MD1)
            for (int dz = 0; dz < D1D; ++dz)
            {
               u[dz] += QDD[qz][dy][dx] * Bt[dz][qz];
            }
         }
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; ++dz)
         {
            y(dx, dy, dz, e) = u[dz];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

// Shared memory PA Mass Apply 2D kernel
template<typename fp_t, int D1D, int Q1D>
static void SmemPAMassApply2DKernel(const int NE,
                                    const Array<fp_t> &b_,
                                    const Array<fp_t> &d_,
                                    const Array<fp_t> &x_,
                                    Array<fp_t> &y_)
{
   static constexpr int NBZ = mass::NBZ(D1D);
   const auto b = b_.Read();
   const auto D = d_.Read();
   const auto x = x_.Read();
   auto Y = y_.Write();
   mfem::forall_2D_batch(NE, Q1D, Q1D, NBZ, [=] MFEM_HOST_DEVICE (int e)
   {
      SmemPAMassApply2D_Element<fp_t,D1D,Q1D,NBZ>(e, NE, b, D, x, Y);
   });
}

// Shared memory PA Mass Apply 3D kernel
template<typename fp_t, int D1D, int Q1D>
static void SmemPAMassApply3DKernel(const int NE,
                                    const Array<fp_t> &b_,
                                    const Array<fp_t> &d_,
                                    const Array<fp_t> &x_,
                                    Array<fp_t> &y_)
{
   static constexpr int TBATCH = mass::NBZ3D(D1D >= Q1D ? D1D : Q1D);
   const auto b = b_.Read();
   const auto d = d_.Read();
   const auto x = x_.Read();
   auto y = y_.Write();
   mfem::forall_2D_batch<Q1D * Q1D * TBATCH>(NE, Q1D, Q1D, TBATCH,
                                             [=] MFEM_HOST_DEVICE(int e)
   {
      SmemPAMassApply3D_Element<fp_t, D1D, Q1D, TBATCH>(e, NE, b, d, x, y);
   });
}

template<typename fp_t, int D1D, int Q1D>
static void SmemPAMassApply2D(const int NE,
                              const Array<real_t> &B,
                              const Vector &D,
                              const Vector &x, Vector &y)
{
   KernelData<fp_t> b, d, xe, ye;
   const int ysize = D1D*D1D*NE;
   SmemPAMassApply2DKernel<fp_t, D1D, Q1D>(
      NE,
      b.Read(B),
      d.Read(D.GetMemory(), Q1D*Q1D*NE),
      xe.Read(x.GetMemory(), D1D*D1D*NE),
      ye.Write(y.GetMemory(), ysize));
   ye.WriteBack(y.GetMemory(), ysize);
}

template<typename fp_t, int D1D, int Q1D>
static void SmemPAMassApply3D(const int NE,
                              const Array<real_t> &B,
                              const Vector &D,
                              const Vector &x, Vector &y)
{
   KernelData<fp_t> b, d, xe, ye;
   const int ysize = D1D*D1D*D1D*NE;
   SmemPAMassApply3DKernel<fp_t, D1D, Q1D>(
      NE,
      b.Read(B),
      d.Read(D.GetMemory(), Q1D*Q1D*Q1D*NE),
      xe.Read(x.GetMemory(), D1D*D1D*D1D*NE),
      ye.Write(y.GetMemory(), ysize));
   ye.WriteBack(y.GetMemory(), ysize);
}

typedef void (*fMassApply)(const int NE, const Array<real_t> &B,
                           const Vector &D, const Vector &X, Vector &Y);

template<typename fp_t>
static void MassApply(const int DIM, const int D1D, const int Q1D,
                      const int NE, const Array<real_t> &B,
                      const Vector &D, const Vector &X, Vector &Y)
{
   const int id = ((DIM)<<8)|(D1D)<<4|(Q1D);
   static std::unordered_map<int, fMassApply> call =
   {
      // 2D, H1 (D1D, Q1D = 2*(D1D-1)) and L2 (D1D-1, Q1D) spaces
      {0x222,&SmemPAMassApply2D<fp_t,2,2>}, {0x212,&SmemPAMassApply2D<fp_t,1,2>},
      {0x234,&SmemPAMassApply2D<fp_t,3,4>}, {0x224,&SmemPAMassApply2D<fp_t,2,4>},
      {0x246,&SmemPAMassApply2D<fp_t,4,6>}, {0x236,&SmemPAMassApply2D<fp_t,3,6>},
      {0x258,&SmemPAMassApply2D<fp_t,5,8>}, {0x248,&SmemPAMassApply2D<fp_t,4,8>},
      {0x26A,&SmemPAMassApply2D<fp_t,6,10>}, {0x25A,&SmemPAMassApply2D<fp_t,5,10>},
      // 3D
      {0x322,&SmemPAMassApply3D<fp_t,2,2>}, {0x312,&SmemPAMassApply3D<fp_t,1,2>},
      {0x334,&SmemPAMassApply3D<fp_t,3,4>}, {0x324,&SmemPAMassApply3D<fp_t,2,4>},
      {0x346,&SmemPAMassApply3D<fp_t,4,6>}, {0x336,&SmemPAMassApply3D<fp_t,3,6>},
      {0x358,&SmemPAMassApply3D<fp_t,5,8>}, {0x348,&SmemPAMassApply3D<fp_t,4,8>},
   };
   if (!call[id])
   {
      mfem::out << "Unknown kernel 0x" << std::hex << id << std::endl;
      MFEM_ABORT("Unknown kernel");
   }
   call[id](NE, B, D, X, Y);
}

// Shared memory PA Mass Diagonal 2D kernel
template<int D1D, int Q1D>
static void SmemPAMassAssembleDiagonal2D(const int NE,
                                         const Array<real_t> &b_,
                                         const Vector &d_,
                                         Vector &y_)
{
   static constexpr int NBZ = mass::NBZ(D1D);
   auto b = Reshape(b_.Read(), Q1D, D1D);
   auto D = Reshape(d_.Read(), Q1D, Q1D, NE);
   auto Y = Reshape(y_.ReadWrite(), D1D, D1D, NE);
   mfem::forall_2D_batch(NE, Q1D, Q1D, NBZ, [=] MFEM_HOST_DEVICE (int e)
   {
      const int tidz = MFEM_THREAD_ID(z);
      constexpr int MQ1 = Q1D;
      constexpr int MD1 = D1D;
      MFEM_SHARED real_t B[MQ1][MD1];
      MFEM_SHARED real_t QDZ[NBZ][MQ1][MD1];
      real_t (*QD)[MD1] = (real_t (*)[MD1])(QDZ + tidz);
      if (tidz == 0)
      {
         MFEM_FOREACH_THREAD(d,y,D1D)
         {
            MFEM_FOREACH_THREAD(q,x,Q1D)
            {
               B[q][d] = b(q,d);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         MFEM_FOREACH_THREAD(dy,y,D1D)
         {
            QD[qx][dy] = 0.0;
            for (int qy = 0; qy < Q1D; ++qy)
            {
               QD[qx][dy] += B[qy][dy] * B[qy][dy] * D(qx, qy, e);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            for (int qx = 0; qx < Q1D; ++qx)
            {
               // might need absolute values on next line
               Y(dx,dy,e) += B[qx][dx] * B[qx][dx] * QD[qx][dy];
            }
         }
      }
   });
}

// Shared memory PA Mass Diagonal 3D kernel
template<int D1D, int Q1D>
static void SmemPAMassAssembleDiagonal3D(const int NE,
                                         const Array<real_t> &b_,
                                         const Vector &d_,
                                         Vector &y_)
{
   auto b = Reshape(b_.Read(), Q1D, D1D);
   auto D = Reshape(d_.Read(), Q1D, Q1D, Q1D, NE);
   auto Y = Reshape(y_.ReadWrite(), D1D, D1D, D1D, NE);
   mfem::forall_3D(NE, Q1D, Q1D, Q1D, [=] MFEM_HOST_DEVICE (int e)
   {
      const int tidz = MFEM_THREAD_ID(z);
      constexpr int MD1 = D1D;
      constexpr int MQ1 = Q1D;
      MFEM_SHARED real_t B[MQ1][MD1];
      MFEM_SHARED real_t QQD[MQ1][MQ1][MD1];
      MFEM_SHARED real_t QDD[MQ1][MD1][MD1];
      if (tidz == 0)
      {
         MFEM_FOREACH_THREAD(d,y,D1D)
         {
            MFEM_FOREACH_THREAD(q,x,Q1D)
            {
               B[q][d] = b(q,d);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         MFEM_FOREACH_THREAD(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD(dz,z,D1D)
            {
               QQD[qx][qy][dz] = 0.0;
               for (int qz = 0; qz < Q1D; ++qz)
               {
                  QQD[qx][qy][dz] += B[qz][dz] * B[qz][dz] * D(qx, qy, qz, e);
               }
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         MFEM_FOREACH_THREAD(dz,z,D1D)
         {
            MFEM_FOREACH_THREAD(dy,y,D1D)
            {
               QDD[qx][dy][dz] = 0.0;
               for (int qy = 0; qy < Q1D; ++qy)
               {
                  QDD[qx][dy][dz] += B[qy][dy] * B[qy][dy] * QQD[qx][qy][dz];
               }
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(dz,z,D1D)
      {
         MFEM_FOREACH_THREAD(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD(dx,x,D1D)
            {
               real_t t = 0.0;
               for (int qx = 0; qx < Q1D; ++qx)
               {
                  t += B[qx][dx] * B[qx][dx] * QDD[qx][dy][dz];
               }
               Y(dx, dy, dz, e) += t;
            }
         }
      }
   });
}

typedef void (*fMassDiagonal)(const int NE, const Array<real_t> &B,
                              const Vector &D, Vector &Y);

// Adds the element diagonals of the mass matrix to Y.
static void MassAssembleDiagonal(const int DIM, const int D1D, const int Q1D,
                                 const int NE, const Array<real_t> &B,
                                 const Vector &D, Vector &Y)
{
   const int id = ((DIM)<<8)|(D1D)<<4|(Q1D);
   static std::unordered_map<int, fMassDiagonal> call =
   {
      // 2D, H1 (D1D, Q1D = 2*(D1D-1)) and L2 (D1D-1, Q1D) spaces
      {0x222,&SmemPAMassAssembleDiagonal2D<2,2>},
      {0x212,&SmemPAMassAssembleDiagonal2D<1,2>},
      {0x234,&SmemPAMassAssembleDiagonal2D<3,4>},
      {0x224,&SmemPAMassAssembleDiagonal2D<2,4>},
      {0x246,&SmemPAMassAssembleDiagonal2D<4,6>},
      {0x236,&SmemPAMassAssembleDiagonal2D<3,6>},
      {0x258,&SmemPAMassAssembleDiagonal2D<5,8>},
      {0x248,&SmemPAMassAssembleDiagonal2D<4,8>},
      {0x26A,&SmemPAMassAssembleDiagonal2D<6,10>},
      {0x25A,&SmemPAMassAssembleDiagonal2D<5,10>},
      // 3D
      {0x322,&SmemPAMassAssembleDiagonal3D<2,2>},
      {0x312,&SmemPAMassAssembleDiagonal3D<1,2>},
      {0x334,&SmemPAMassAssembleDiagonal3D<3,4>},
      {0x324,&SmemPAMassAssembleDiagonal3D<2,4>},
      {0x346,&SmemPAMassAssembleDiagonal3D<4,6>},
      {0x336,&SmemPAMassAssembleDiagonal3D<3,6>},
      {0x358,&SmemPAMassAssembleDiagonal3D<5,8>},
      {0x348,&SmemPAMassAssembleDiagonal3D<4,8>},
   };
   if (!call[id])
   {
      mfem::out << "Unknown kernel 0x" << std::hex << id << std::endl;
      MFEM_ABORT("Unknown kernel");
   }
   call[id](NE, B, D, Y);
}

MassPAOperator::MassPAOperator(ParFiniteElementSpace &pfes,
                               const IntegrationRule &ir,
                               Coefficient &Q) :
   Operator(pfes.GetTrueVSize()),
   comm(pfes.GetParMesh()->GetComm()),
   dim(pfes.GetMesh()->Dimension()),
   NE(pfes.GetMesh()->GetNE()),
   vsize(pfes.GetVSize()),
   fes(pfes),
   ess_tdofs_count(0),
   ess_tdofs(0),
   P(pfes.GetProlongationMatrix()),
   ER(pfes.GetElementRestriction(ElementDofOrdering::LEXICOGRAPHIC)),
   maps(&pfes.GetTypicalFE()->GetDofToQuad(ir, DofToQuad::TENSOR)),
   D1D(maps->ndof),
   Q1D(maps->nqpt),
   Xl(vsize), Yl(vsize),
   Xe(ER->Height()), Ye(ER->Height()),
   prof_name(dynamic_cast<const L2_FECollection*>(pfes.FEColl()) ?
             "Energy mass" : "Velocity mass"),
   prof(*pfes.GetParMesh(), NE)
{
   AssemblePA(ir, Q);
}

// Imported from MFEM, MassIntegrator::AssemblePA().
void MassPAOperator::AssemblePA(const IntegrationRule &ir, Coefficient &Q)
{
   const MemoryType mt = Device::GetDeviceMemoryType();
   Mesh *mesh = fes.GetMesh();
   const FiniteElement &el = *fes.GetTypicalFE();
   const int map_type = el.GetMapType();
   const int nq = ir.GetNPoints();
   const GeometricFactors *geom =
      mesh->GetGeometricFactors(ir, GeometricFactors::DETERMINANTS, mt);
   pa_data.SetSize(NE*nq, mt);

   QuadratureSpace qs(*mesh, ir);
   CoefficientVector coeff(Q, qs, CoefficientStorage::COMPRESSED);

   const int NQ = nq;
   const bool const_c = coeff.Size() == 1;
   const bool by_val = map_type == FiniteElement::VALUE;
   const auto W = Reshape(ir.GetWeights().Read(), NQ);
   const auto J = Reshape(geom->detJ.Read(), NQ, NE);
   const auto C =
      const_c ? Reshape(coeff.Read(), 1, 1) : Reshape(coeff.Read(), NQ, NE);
   auto v = Reshape(pa_data.Write(), NQ, NE);
   mfem::forall(NQ, NE, [=] MFEM_HOST_DEVICE(int q, int e)
   {
      const real_t detJ = J(q, e);
      const real_t coeff = const_c ? C(0, 0) : C(q, e);
      v(q, e) = W(q) * coeff * (by_val ? detJ : 1.0 / detJ);
   });
}

void MassPAOperator::SetEssentialTrueDofs(Array<int> &dofs)
{
   ess_tdofs_count = dofs.Size();
   if (ess_tdofs.Size() == 0)
   {
      int ess_tdofs_sz;
      MPI_Allreduce(&ess_tdofs_count,&ess_tdofs_sz, 1, MPI_INT, MPI_SUM, comm);
      MFEM_ASSERT(ess_tdofs_sz > 0, "ess_tdofs_sz should be positive!");
      ess_tdofs.SetSize(ess_tdofs_sz);
   }
   if (ess_tdofs_count == 0) { return; }
   ess_tdofs = dofs;
}

void MassPAOperator::EliminateRHS(Vector &b) const
{
   if (ess_tdofs_count > 0) { b.SetSubVector(ess_tdofs, 0.0); }
}

void MassPAOperator::Mult(const Vector &x, Vector &y) const
{
   MultFull(x, y);
   if (ess_tdofs_count > 0) { y.SetSubVector(ess_tdofs, 0.0); }
}

void MassPAOperator::MultFull(const Vector &x, Vector &y) const
{
   // True dofs -> local dofs -> element dofs, and back (transposed).
   if (P) { P->Mult(x, Xl); }
   else { Xl = x; }
   ER->Mult(Xl, Xe);
   MassApply<double>(dim, D1D, Q1D, NE, maps->B, pa_data, Xe, Ye);
   if (prof.Enabled())
   {
      Rf.SetSize(Ye.Size());
      MassApply<float>(dim, D1D, Q1D, NE, maps->B, pa_data, Xe, Rf);
      prof.Profile(Xe, Ye, Rf);
   }
   ER->MultTranspose(Ye, Yl);
   if (P) { P->MultTranspose(Yl, y); }
   else { y = Yl; }
}

// Imported from MFEM, ParBilinearForm::AssembleDiagonal() with
// PABilinearFormExtension::AssembleDiagonal() and
// MassIntegrator::AssembleDiagonalPA().
void MassPAOperator::AssembleDiagonal(Vector &diag) const
{
   MFEM_ASSERT(diag.Size() == Height(), "Vector for holding diagonal has "
               "wrong size!");
   Ye = 0.0;
   MassAssembleDiagonal(dim, D1D, Q1D, NE, maps->B, pa_data, Ye);
   const ElementRestriction *H1ER = dynamic_cast<const ElementRestriction*>(ER);
   if (H1ER) { H1ER->AbsMultTranspose(Ye, Yl); }
   else { ER->MultTranspose(Ye, Yl); }

   if (IsIdentityProlongation(P)) { diag = Yl; return; }
   if (fes.Conforming()) { P->MultTranspose(Yl, diag); return; }
   // For an AMR mesh, a convergent diagonal is assembled with |P^T| d_l,
   // where |P^T| has the entry-wise absolute values of the conforming
   // prolongation transpose operator.
   const HypreParMatrix *HP = dynamic_cast<const HypreParMatrix*>(P);
   MFEM_VERIFY(HP, "unsupported prolongation matrix type.");
   HP->AbsMultTranspose(1.0, Yl, 0.0, diag);
}

ForcePAOperator::ForcePAOperator(const QuadratureData &qdata,
                                 ParFiniteElementSpace &h1,
                                 ParFiniteElementSpace &l2,
                                 const IntegrationRule &ir) :
   Operator(),
   dim(h1.GetMesh()->Dimension()),
   NE(h1.GetMesh()->GetNE()),
   qdata(qdata),
   H1(h1),
   L2(l2),
   H1R(H1.GetElementRestriction(ElementDofOrdering::LEXICOGRAPHIC)),
   L2R(L2.GetElementRestriction(ElementDofOrdering::LEXICOGRAPHIC)),
   ir1D(IntRules.Get(Geometry::SEGMENT, ir.GetOrder())),
   D1D(H1.GetFE(0)->GetOrder()+1),
   Q1D(ir1D.GetNPoints()),
   L1D(L2.GetFE(0)->GetOrder()+1),
   H1sz(H1.GetVDim() * H1.GetFE(0)->GetDof() * NE),
   L2sz(L2.GetFE(0)->GetDof() * NE),
   L2D2Q(&L2.GetFE(0)->GetDofToQuad(ir, DofToQuad::TENSOR)),
   H1D2Q(&H1.GetFE(0)->GetDofToQuad(ir, DofToQuad::TENSOR)),
   X(L2sz), Y(H1sz),
   prof(*h1.GetParMesh(), NE) { }

template<typename fp_t, int DIM, int D1D, int Q1D, int L1D, int NBZ = 1>
static void ForceMult2DKernel(const int NE,
                              const Array<fp_t> &B_,
                              const Array<fp_t> &Bt_,
                              const Array<fp_t> &Gt_,
                              const Array<fp_t> &sJit_,
                              const Array<fp_t> &x, Array<fp_t> &y)
{
   auto b = Reshape(B_.Read(), Q1D, L1D);
   auto bt = Reshape(Bt_.Read(), D1D, Q1D);
   auto gt = Reshape(Gt_.Read(), D1D, Q1D);
   auto sJit = Reshape(sJit_.Read(), Q1D, Q1D, NE, DIM, DIM);
   auto energy = Reshape(x.Read(), L1D, L1D, NE);
   const fp_t eps1 = std::numeric_limits<fp_t>::epsilon();
   const fp_t eps2 = eps1*eps1;
   auto velocity = Reshape(y.Write(), D1D, D1D, DIM, NE);

   MFEM_FORALL_2D(e, NE, Q1D, Q1D, 1,
   {
      const int z = MFEM_THREAD_ID(z);

      MFEM_SHARED fp_t B[Q1D][L1D];
      MFEM_SHARED fp_t Bt[D1D][Q1D];
      MFEM_SHARED fp_t Gt[D1D][Q1D];

      MFEM_SHARED fp_t Ez[NBZ][L1D][L1D];
      fp_t (*E)[L1D] = (fp_t (*)[L1D])(Ez + z);

      MFEM_SHARED fp_t LQz[2][NBZ][D1D][Q1D];
      fp_t (*LQ0)[Q1D] = (fp_t (*)[Q1D])(LQz[0] + z);
      fp_t (*LQ1)[Q1D] = (fp_t (*)[Q1D])(LQz[1] + z);

      MFEM_SHARED fp_t QQz[3][NBZ][Q1D][Q1D];
      fp_t (*QQ)[Q1D] = (fp_t (*)[Q1D])(QQz[0] + z);
      fp_t (*QQ0)[Q1D] = (fp_t (*)[Q1D])(QQz[1] + z);
      fp_t (*QQ1)[Q1D] = (fp_t (*)[Q1D])(QQz[2] + z);

      if (z == 0)
      {
         MFEM_FOREACH_THREAD(q,x,Q1D)
         {
            MFEM_FOREACH_THREAD(l,y,Q1D)
            {
               if (l < L1D) { B[q][l] = b(q,l); }
               if (l < D1D) { Bt[l][q] = bt(l,q); }
               if (l < D1D) { Gt[l][q] = gt(l,q); }
            }
         }
      }
      MFEM_SYNC_THREAD;

      MFEM_FOREACH_THREAD(lx,x,L1D)
      {
         MFEM_FOREACH_THREAD(ly,y,L1D)
         {
            E[lx][ly] = energy(lx,ly,e);
         }
      }
      MFEM_SYNC_THREAD;

      MFEM_FOREACH_THREAD(ly,y,L1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            fp_t u = 0.0;
            for (int lx = 0; lx < L1D; ++lx)
            {
               u += B[qx][lx] * E[lx][ly];
            }
            LQ0[ly][qx] = u;
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            fp_t u = 0.0;
            for (int ly = 0; ly < L1D; ++ly)
            {
               u += B[qy][ly] * LQ0[ly][qx];
            }
            QQ[qy][qx] = u;
         }
      }
      MFEM_SYNC_THREAD;

      for (int c = 0; c < DIM; ++c)
      {
         MFEM_FOREACH_THREAD(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD(qx,x,Q1D)
            {
               const fp_t esx = QQ[qy][qx] * sJit(qx,qy,e,0,c);
               const fp_t esy = QQ[qy][qx] * sJit(qx,qy,e,1,c);
               QQ0[qy][qx] = esx;
               QQ1[qy][qx] = esy;
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD(dx,x,D1D)
            {
               fp_t u = 0.0;
               fp_t v = 0.0;
               for (int qx = 0; qx < Q1D; ++qx)
               {
                  u += Gt[dx][qx] * QQ0[qy][qx];
                  v += Bt[dx][qx] * QQ1[qy][qx];
               }
               LQ0[dx][qy] = u;
               LQ1[dx][qy] = v;
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD(dx,x,D1D)
            {
               fp_t u = 0.0;
               fp_t v = 0.0;
               for (int qy = 0; qy < Q1D; ++qy)
               {
                  u += LQ0[dx][qy] * Bt[dy][qy];
                  v += LQ1[dx][qy] * Gt[dy][qy];
               }
               velocity(dx,dy,c,e) = u + v;
            }
         }
         MFEM_SYNC_THREAD;
      }
      for (int c = 0; c < DIM; ++c)
      {
         MFEM_FOREACH_THREAD(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD(dx,x,D1D)
            {
               const fp_t v = velocity(dx,dy,c,e);
               if (fabs(v) < eps2)
               {
                  velocity(dx,dy,c,e) = 0.0;
               }
            }
         }
         MFEM_SYNC_THREAD;
      }
   });
}

template<typename fp_t, int DIM, int D1D, int Q1D, int L1D>
static void ForceMult3DKernel(const int NE,
                              const Array<fp_t> &B_,
                              const Array<fp_t> &Bt_,
                              const Array<fp_t> &Gt_,
                              const Array<fp_t> &sJit_,
                              const Array<fp_t> &x, Array<fp_t> &y)
{
   auto b = Reshape(B_.Read(), Q1D, L1D);
   auto bt = Reshape(Bt_.Read(), D1D, Q1D);
   auto gt = Reshape(Gt_.Read(), D1D, Q1D);
   auto sJit = Reshape(sJit_.Read(), Q1D, Q1D, Q1D, NE, DIM, DIM);
   auto energy = Reshape(x.Read(), L1D, L1D, L1D, NE);
   const fp_t eps1 = std::numeric_limits<fp_t>::epsilon();
   const fp_t eps2 = eps1*eps1;
   auto velocity = Reshape(y.Write(), D1D, D1D, D1D, DIM, NE);

   MFEM_FORALL_3D(e, NE, Q1D, Q1D, Q1D,
   {
      const int z = MFEM_THREAD_ID(z);

      MFEM_SHARED fp_t B[Q1D][L1D];
      MFEM_SHARED fp_t Bt[D1D][Q1D];
      MFEM_SHARED fp_t Gt[D1D][Q1D];

      MFEM_SHARED fp_t E[L1D][L1D][L1D];

      MFEM_SHARED fp_t sm0[3][Q1D*Q1D*Q1D];
      MFEM_SHARED fp_t sm1[3][Q1D*Q1D*Q1D];

      fp_t (*MMQ0)[D1D][Q1D] = (fp_t (*)[D1D][Q1D]) (sm0+0);
      fp_t (*MMQ1)[D1D][Q1D] = (fp_t (*)[D1D][Q1D]) (sm0+1);
      fp_t (*MMQ2)[D1D][Q1D] = (fp_t (*)[D1D][Q1D]) (sm0+2);

      fp_t (*MQQ0)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm1+0);
      fp_t (*MQQ1)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm1+1);
      fp_t (*MQQ2)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm1+2);

      MFEM_SHARED fp_t QQQ[Q1D][Q1D][Q1D];
      fp_t (*QQQ0)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm0+0);
      fp_t (*QQQ1)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm0+1);
      fp_t (*QQQ2)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm0+2);

      if (z == 0)
      {
         MFEM_FOREACH_THREAD(q,x,Q1D)
         {
            MFEM_FOREACH_THREAD(l,y,Q1D)
            {
               if (l < L1D) { B[q][l] = b(q,l); }
               if (l < D1D) { Bt[l][q] = bt(l,q); }
               if (l < D1D) { Gt[l][q] = gt(l,q); }
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(lx,x,L1D)
      {
         MFEM_FOREACH_THREAD(ly,y,L1D)
         {
            MFEM_FOREACH_THREAD(lz,z,L1D)
            {
               E[lx][ly][lz] = energy(lx,ly,lz,e);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(lz,z,L1D)
      {
         MFEM_FOREACH_THREAD(ly,y,L1D)
         {
            MFEM_FOREACH_THREAD(qx,x,Q1D)
            {
               fp_t u = 0.0;
               for (int lx = 0; lx < L1D; ++lx)
               {
                  u += B[qx][lx] * E[lx][ly][lz];
               }
               MMQ0[lz][ly][qx] = u;
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(lz,z,L1D)
      {
         MFEM_FOREACH_THREAD(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD(qx,x,Q1D)
            {
               fp_t u = 0.0;
               for (int ly = 0; ly < L1D; ++ly)
               {
                  u += B[qy][ly] * MMQ0[lz][ly][qx];
               }
               MQQ0[lz][qy][qx] = u;
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qz,z,Q1D)
      {
         MFEM_FOREACH_THREAD(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD(qx,x,Q1D)
            {
               fp_t u = 0.0;
               for (int lz = 0; lz < L1D; ++lz)
               {
                  u += B[qz][lz] * MQQ0[lz][qy][qx];
               }
               QQQ[qz][qy][qx] = u;
            }
         }
      }
      MFEM_SYNC_THREAD;
      for (int c = 0; c < 3; ++c)
      {
         MFEM_FOREACH_THREAD(qz,z,Q1D)
         {
            MFEM_FOREACH_THREAD(qy,y,Q1D)
            {
               MFEM_FOREACH_THREAD(qx,x,Q1D)
               {
                  const fp_t esx = QQQ[qz][qy][qx] * sJit(qx,qy,qz,e,0,c);
                  const fp_t esy = QQQ[qz][qy][qx] * sJit(qx,qy,qz,e,1,c);
                  const fp_t esz = QQQ[qz][qy][qx] * sJit(qx,qy,qz,e,2,c);
                  QQQ0[qz][qy][qx] = esx;
                  QQQ1[qz][qy][qx] = esy;
                  QQQ2[qz][qy][qx] = esz;
               }
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(qz,z,Q1D)
         {
            MFEM_FOREACH_THREAD(qy,y,Q1D)
            {
               MFEM_FOREACH_THREAD(hx,x,D1D)
               {
                  fp_t u = 0.0;
                  fp_t v = 0.0;
                  fp_t w = 0.0;
                  for (int qx = 0; qx < Q1D; ++qx)
                  {
                     u += Gt[hx][qx] * QQQ0[qz][qy][qx];
                     v += Bt[hx][qx] * QQQ1[qz][qy][qx];
                     w += Bt[hx][qx] * QQQ2[qz][qy][qx];
                  }
                  MQQ0[hx][qy][qz] = u;
                  MQQ1[hx][qy][qz] = v;
                  MQQ2[hx][qy][qz] = w;
               }
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(qz,z,Q1D)
         {
            MFEM_FOREACH_THREAD(hy,y,D1D)
            {
               MFEM_FOREACH_THREAD(hx,x,D1D)
               {
                  fp_t u = 0.0;
                  fp_t v = 0.0;
                  fp_t w = 0.0;
                  for (int qy = 0; qy < Q1D; ++qy)
                  {
                     u += MQQ0[hx][qy][qz] * Bt[hy][qy];
                     v += MQQ1[hx][qy][qz] * Gt[hy][qy];
                     w += MQQ2[hx][qy][qz] * Bt[hy][qy];
                  }
                  MMQ0[hx][hy][qz] = u;
                  MMQ1[hx][hy][qz] = v;
                  MMQ2[hx][hy][qz] = w;
               }
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(hz,z,D1D)
         {
            MFEM_FOREACH_THREAD(hy,y,D1D)
            {
               MFEM_FOREACH_THREAD(hx,x,D1D)
               {
                  fp_t u = 0.0;
                  fp_t v = 0.0;
                  fp_t w = 0.0;
                  for (int qz = 0; qz < Q1D; ++qz)
                  {
                     u += MMQ0[hx][hy][qz] * Bt[hz][qz];
                     v += MMQ1[hx][hy][qz] * Bt[hz][qz];
                     w += MMQ2[hx][hy][qz] * Gt[hz][qz];
                  }
                  velocity(hx,hy,hz,c,e) = u + v + w;
               }
            }
         }
         MFEM_SYNC_THREAD;
      }
      for (int c = 0; c < 3; ++c)
      {
         MFEM_FOREACH_THREAD(hz,z,D1D)
         {
            MFEM_FOREACH_THREAD(hy,y,D1D)
            {
               MFEM_FOREACH_THREAD(hx,x,D1D)
               {
                  const fp_t v = velocity(hx,hy,hz,c,e);
                  if (fabs(v) < eps2)
                  {
                     velocity(hx,hy,hz,c,e) = 0.0;
                  }
               }
            }
         }
         MFEM_SYNC_THREAD;
      }
   });
}

template<typename fp_t, int DIM, int D1D, int Q1D, int L1D, int NBZ = 1>
static void ForceMult2D(const int NE,
                        const Array<real_t> &B,
                        const Array<real_t> &Bt,
                        const Array<real_t> &Gt,
                        const DenseTensor &sJit,
                        const Vector &x, Vector &y)
{
   KernelData<fp_t> b, bt, gt, s, e, v;
   const int vsize = D1D*D1D*DIM*NE;
   ForceMult2DKernel<fp_t, DIM, D1D, Q1D, L1D, NBZ>(
      NE,
      b.Read(B),
      bt.Read(Bt),
      gt.Read(Gt),
      s.Read(sJit.GetMemory(), Q1D*Q1D*NE*DIM*DIM),
      e.Read(x.GetMemory(), L1D*L1D*NE),
      v.Write(y.GetMemory(), vsize));
   v.WriteBack(y.GetMemory(), vsize);
}

template<typename fp_t, int DIM, int D1D, int Q1D, int L1D>
static void ForceMult3D(const int NE,
                        const Array<real_t> &B,
                        const Array<real_t> &Bt,
                        const Array<real_t> &Gt,
                        const DenseTensor &sJit,
                        const Vector &x, Vector &y)
{
   KernelData<fp_t> b, bt, gt, s, e, v;
   const int vsize = D1D*D1D*D1D*DIM*NE;
   ForceMult3DKernel<fp_t, DIM, D1D, Q1D, L1D>(
      NE,
      b.Read(B),
      bt.Read(Bt),
      gt.Read(Gt),
      s.Read(sJit.GetMemory(), Q1D*Q1D*Q1D*NE*DIM*DIM),
      e.Read(x.GetMemory(), L1D*L1D*L1D*NE),
      v.Write(y.GetMemory(), vsize));
   v.WriteBack(y.GetMemory(), vsize);
}

typedef void (*fForceMult)(const int E,
                           const Array<real_t> &B,
                           const Array<real_t> &Bt,
                           const Array<real_t> &Gt,
                           const DenseTensor &stressJinvT,
                           const Vector &X, Vector &Y);

template<typename fp_t>
static void ForceMult(const int DIM, const int D1D, const int Q1D,
                      const int L1D, const int H1D, const int NE,
                      const Array<real_t> &B,
                      const Array<real_t> &Bt,
                      const Array<real_t> &Gt,
                      const DenseTensor &stressJinvT,
                      const Vector &e,
                      Vector &v)
{
   MFEM_VERIFY(D1D==H1D, "D1D!=H1D");
   MFEM_VERIFY(L1D==D1D-1,"L1D!=D1D-1");
   const int id = ((DIM)<<8)|(D1D)<<4|(Q1D);
   static std::unordered_map<int, fForceMult> call =
   {
      // 2D
      {0x222,&ForceMult2D<fp_t,2,2,2,1>},
      {0x234,&ForceMult2D<fp_t,2,3,4,2>},
      {0x246,&ForceMult2D<fp_t,2,4,6,3>},
      {0x258,&ForceMult2D<fp_t,2,5,8,4>},
      {0x26A,&ForceMult2D<fp_t,2,6,10,5>},
      // 3D
      {0x322,&ForceMult3D<fp_t,3,2,2,1>},
      {0x334,&ForceMult3D<fp_t,3,3,4,2>},
      {0x346,&ForceMult3D<fp_t,3,4,6,3>},
      {0x358,&ForceMult3D<fp_t,3,5,8,4>},
   };
   if (!call[id])
   {
      mfem::out << "Unknown kernel 0x" << std::hex << id << std::endl;
      MFEM_ABORT("Unknown kernel");
   }
   call[id](NE, B, Bt, Gt, stressJinvT, e, v);
}

void ForcePAOperator::Mult(const Vector &x, Vector &y) const
{
   if (L2R) { L2R->Mult(x, X); }
   else { X = x; }
   ForceMult<double>(dim, D1D, Q1D, L1D, D1D, NE,
                     L2D2Q->B, H1D2Q->Bt, H1D2Q->Gt,
                     qdata.stressJinvT, X, Y);
   if (prof.Enabled())
   {
      Rf.SetSize(H1sz);
      ForceMult<float>(dim, D1D, Q1D, L1D, D1D, NE,
                       L2D2Q->B, H1D2Q->Bt, H1D2Q->Gt,
                       qdata.stressJinvT, X, Rf);
      prof.Profile(X, Y, Rf);
   }
   H1R->MultTranspose(Y, y);
}

template<typename fp_t, int DIM, int D1D, int Q1D, int L1D, int NBZ = 1>
static void ForceMultTranspose2DKernel(const int NE,
                                       const Array<fp_t> &Bt_,
                                       const Array<fp_t> &B_,
                                       const Array<fp_t> &G_,
                                       const Array<fp_t> &sJit_,
                                       const Array<fp_t> &x, Array<fp_t> &y)
{
   auto b = Reshape(B_.Read(), Q1D, D1D);
   auto g = Reshape(G_.Read(), Q1D, D1D);
   auto bt = Reshape(Bt_.Read(), L1D, Q1D);
   auto sJit = Reshape(sJit_.Read(), Q1D, Q1D, NE, DIM, DIM);
   auto velocity = Reshape(x.Read(), D1D, D1D, DIM, NE);
   auto energy = Reshape(y.Write(), L1D, L1D, NE);

   MFEM_FORALL_2D(e, NE, Q1D, Q1D, NBZ,
   {
      const int z = MFEM_THREAD_ID(z);

      MFEM_SHARED fp_t Bt[L1D][Q1D];
      MFEM_SHARED fp_t B[Q1D][D1D];
      MFEM_SHARED fp_t G[Q1D][D1D];

      MFEM_SHARED fp_t Vz[NBZ][D1D*D1D];
      fp_t (*V)[D1D] = (fp_t (*)[D1D])(Vz + z);

      MFEM_SHARED fp_t DQz[DIM][NBZ][D1D*Q1D];
      fp_t (*DQ0)[Q1D] = (fp_t (*)[Q1D])(DQz[0] + z);
      fp_t (*DQ1)[Q1D] = (fp_t (*)[Q1D])(DQz[1] + z);

      MFEM_SHARED fp_t QQz[3][NBZ][Q1D*Q1D];
      fp_t (*QQ)[Q1D] = (fp_t (*)[Q1D])(QQz[0] + z);
      fp_t (*QQ0)[Q1D] = (fp_t (*)[Q1D])(QQz[1] + z);
      fp_t (*QQ1)[Q1D] = (fp_t (*)[Q1D])(QQz[2] + z);

      MFEM_SHARED fp_t QLz[NBZ][Q1D*L1D];
      fp_t (*QL)[L1D] = (fp_t (*)[L1D]) (QLz + z);

      if (z == 0)
      {
         MFEM_FOREACH_THREAD(q,x,Q1D)
         {
            MFEM_FOREACH_THREAD(h,y,Q1D)
            {
               if (h < D1D) { B[q][h] = b(q,h); }
               if (h < D1D) { G[q][h] = g(q,h); }
               const int l = h;
               if (l < L1D) { Bt[l][q] = bt(l,q); }
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            QQ[qy][qx] = 0.0;
         }
      }
      MFEM_SYNC_THREAD;

      for (int c = 0; c < DIM; ++c)
      {

         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            MFEM_FOREACH_THREAD(dy,y,D1D)
            {
               V[dx][dy] = velocity(dx,dy,c,e);
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD(qx,x,Q1D)
            {
               fp_t u = 0.0;
               fp_t v = 0.0;
               for (int dx = 0; dx < D1D; ++dx)
               {
                  const fp_t input = V[dx][dy];
                  u += B[qx][dx] * input;
                  v += G[qx][dx] * input;
               }
               DQ0[dy][qx] = u;
               DQ1[dy][qx] = v;
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD(qx,x,Q1D)
            {
               fp_t u = 0.0;
               fp_t v = 0.0;
               for (int dy = 0; dy < D1D; ++dy)
               {
                  u += DQ1[dy][qx] * B[qy][dy];
                  v += DQ0[dy][qx] * G[qy][dy];
               }
               QQ0[qy][qx] = u;
               QQ1[qy][qx] = v;
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD(qx,x,Q1D)
            {
               const fp_t esx = QQ0[qy][qx] * sJit(qx,qy,e,0,c);
               const fp_t esy = QQ1[qy][qx] * sJit(qx,qy,e,1,c);
               QQ[qy][qx] += esx + esy;
            }
         }
         MFEM_SYNC_THREAD;
      }
      MFEM_SYNC_THREAD;

      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(lx,x,L1D)
         {
            fp_t u = 0.0;
            for (int qx = 0; qx < Q1D; ++qx)
            {
               u += QQ[qy][qx] * Bt[lx][qx];
            }
            QL[qy][lx] = u;
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(ly,y,L1D)
      {
         MFEM_FOREACH_THREAD(lx,x,L1D)
         {
            fp_t u = 0.0;
            for (int qy = 0; qy < Q1D; ++qy)
            {
               u += QL[qy][lx] * Bt[ly][qy];
            }
            energy(lx,ly,e) = u;
         }
      }
      MFEM_SYNC_THREAD;
   });
}

template<typename fp_t, int DIM, int D1D, int Q1D, int L1D>
static void ForceMultTranspose3DKernel(const int NE,
                                       const Array<fp_t> &Bt_,
                                       const Array<fp_t> &B_,
                                       const Array<fp_t> &G_,
                                       const Array<fp_t> &sJit_,
                                       const Array<fp_t> &v_,
                                       Array<fp_t> &e_)
{
   auto b = Reshape(B_.Read(), Q1D, D1D);
   auto g = Reshape(G_.Read(), Q1D, D1D);
   auto bt = Reshape(Bt_.Read(), L1D, Q1D);
   auto sJit = Reshape(sJit_.Read(), Q1D, Q1D, Q1D, NE, DIM, DIM);
   auto velocity = Reshape(v_.Read(), D1D, D1D, D1D, DIM, NE);
   auto energy = Reshape(e_.Write(), L1D, L1D, L1D, NE);

   MFEM_FORALL_3D(e, NE, Q1D, Q1D, Q1D,
   {
      const int z = MFEM_THREAD_ID(z);

      MFEM_SHARED fp_t Bt[L1D][Q1D];
      MFEM_SHARED fp_t B[Q1D][D1D];
      MFEM_SHARED fp_t G[Q1D][D1D];

      MFEM_SHARED fp_t sm0[3][Q1D*Q1D*Q1D];
      MFEM_SHARED fp_t sm1[3][Q1D*Q1D*Q1D];
      fp_t (*V)[D1D][D1D]    = (fp_t (*)[D1D][D1D]) (sm0+0);
      fp_t (*MMQ0)[D1D][Q1D] = (fp_t (*)[D1D][Q1D]) (sm0+1);
      fp_t (*MMQ1)[D1D][Q1D] = (fp_t (*)[D1D][Q1D]) (sm0+2);

      fp_t (*MQQ0)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm1+0);
      fp_t (*MQQ1)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm1+1);
      fp_t (*MQQ2)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm1+2);

      fp_t (*QQQ0)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm0+0);
      fp_t (*QQQ1)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm0+1);
      fp_t (*QQQ2)[Q1D][Q1D] = (fp_t (*)[Q1D][Q1D]) (sm0+2);

      MFEM_SHARED fp_t QQQ[Q1D][Q1D][Q1D];

      if (z == 0)
      {
         MFEM_FOREACH_THREAD(q,x,Q1D)
         {
            MFEM_FOREACH_THREAD(h,y,Q1D)
            {
               if (h < D1D) { B[q][h] = b(q,h); }
               if (h < D1D) { G[q][h] = g(q,h); }
               const int l = h;
               if (l < L1D) { Bt[l][q] = bt(l,q); }
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qz,z,Q1D)
      {
         MFEM_FOREACH_THREAD(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD(qx,x,Q1D)
            {
               QQQ[qz][qy][qx] = 0.0;
            }
         }
      }
      MFEM_SYNC_THREAD;

      for (int c = 0; c < DIM; ++c)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            MFEM_FOREACH_THREAD(dy,y,D1D)
            {
               MFEM_FOREACH_THREAD(dz,z,D1D)
               {
                  V[dx][dy][dz] = velocity(dx,dy,dz,c,e);
               }
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(dz,z,D1D)
         {
            MFEM_FOREACH_THREAD(dy,y,D1D)
            {
               MFEM_FOREACH_THREAD(qx,x,Q1D)
               {
                  fp_t u = 0.0;
                  fp_t v = 0.0;
                  for (int dx = 0; dx < D1D; ++dx)
                  {
                     const fp_t input = V[dx][dy][dz];
                     u += G[qx][dx] * input;
                     v += B[qx][dx] * input;
                  }
                  MMQ0[dz][dy][qx] = u;
                  MMQ1[dz][dy][qx] = v;
               }
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(dz,z,D1D)
         {
            MFEM_FOREACH_THREAD(qy,y,Q1D)
            {
               MFEM_FOREACH_THREAD(qx,x,Q1D)
               {
                  fp_t u = 0.0;
                  fp_t v = 0.0;
                  fp_t w = 0.0;
                  for (int dy = 0; dy < D1D; ++dy)
                  {
                     u += MMQ0[dz][dy][qx] * B[qy][dy];
                     v += MMQ1[dz][dy][qx] * G[qy][dy];
                     w += MMQ1[dz][dy][qx] * B[qy][dy];
                  }
                  MQQ0[dz][qy][qx] = u;
                  MQQ1[dz][qy][qx] = v;
                  MQQ2[dz][qy][qx] = w;
               }
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(qz,z,Q1D)
         {
            MFEM_FOREACH_THREAD(qy,y,Q1D)
            {
               MFEM_FOREACH_THREAD(qx,x,Q1D)
               {
                  fp_t u = 0.0;
                  fp_t v = 0.0;
                  fp_t w = 0.0;
                  for (int dz = 0; dz < D1D; ++dz)
                  {
                     u += MQQ0[dz][qy][qx] * B[qz][dz];
                     v += MQQ1[dz][qy][qx] * B[qz][dz];
                     w += MQQ2[dz][qy][qx] * G[qz][dz];
                  }
                  QQQ0[qz][qy][qx] = u;
                  QQQ1[qz][qy][qx] = v;
                  QQQ2[qz][qy][qx] = w;
               }
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(qz,z,Q1D)
         {
            MFEM_FOREACH_THREAD(qy,y,Q1D)
            {
               MFEM_FOREACH_THREAD(qx,x,Q1D)
               {
                  const fp_t esx = QQQ0[qz][qy][qx] * sJit(qx,qy,qz,e,0,c);
                  const fp_t esy = QQQ1[qz][qy][qx] * sJit(qx,qy,qz,e,1,c);
                  const fp_t esz = QQQ2[qz][qy][qx] * sJit(qx,qy,qz,e,2,c);
                  QQQ[qz][qy][qx] += esx + esy + esz;
               }
            }
         }
         MFEM_SYNC_THREAD;
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qz,z,Q1D)
      {
         MFEM_FOREACH_THREAD(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD(lx,x,L1D)
            {
               fp_t u = 0.0;
               for (int qx = 0; qx < Q1D; ++qx)
               {
                  u += QQQ[qz][qy][qx] * Bt[lx][qx];
               }
               MQQ0[qz][qy][lx] = u;
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qz,z,Q1D)
      {
         MFEM_FOREACH_THREAD(ly,y,L1D)
         {
            MFEM_FOREACH_THREAD(lx,x,L1D)
            {
               fp_t u = 0.0;
               for (int qy = 0; qy < Q1D; ++qy)
               {
                  u += MQQ0[qz][qy][lx] * Bt[ly][qy];
               }
               MMQ0[qz][ly][lx] = u;
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(lz,z,L1D)
      {
         MFEM_FOREACH_THREAD(ly,y,L1D)
         {
            MFEM_FOREACH_THREAD(lx,x,L1D)
            {
               fp_t u = 0.0;
               for (int qz = 0; qz < Q1D; ++qz)
               {
                  u += MMQ0[qz][ly][lx] * Bt[lz][qz];
               }
               energy(lx,ly,lz,e) = u;
            }
         }
      }
      MFEM_SYNC_THREAD;
   });
}

template<typename fp_t, int DIM, int D1D, int Q1D, int L1D, int NBZ = 1>
static void ForceMultTranspose2D(const int NE,
                                 const Array<real_t> &Bt,
                                 const Array<real_t> &B,
                                 const Array<real_t> &G,
                                 const DenseTensor &sJit,
                                 const Vector &x, Vector &y)
{
   KernelData<fp_t> bt, b, g, s, v, e;
   const int esize = L1D*L1D*NE;
   ForceMultTranspose2DKernel<fp_t, DIM, D1D, Q1D, L1D, NBZ>(
      NE,
      bt.Read(Bt),
      b.Read(B),
      g.Read(G),
      s.Read(sJit.GetMemory(), Q1D*Q1D*NE*DIM*DIM),
      v.Read(x.GetMemory(), D1D*D1D*DIM*NE),
      e.Write(y.GetMemory(), esize));
   e.WriteBack(y.GetMemory(), esize);
}

template<typename fp_t, int DIM, int D1D, int Q1D, int L1D>
static void ForceMultTranspose3D(const int NE,
                                 const Array<real_t> &Bt,
                                 const Array<real_t> &B,
                                 const Array<real_t> &G,
                                 const DenseTensor &sJit,
                                 const Vector &x, Vector &y)
{
   KernelData<fp_t> bt, b, g, s, v, e;
   const int esize = L1D*L1D*L1D*NE;
   ForceMultTranspose3DKernel<fp_t, DIM, D1D, Q1D, L1D>(
      NE,
      bt.Read(Bt),
      b.Read(B),
      g.Read(G),
      s.Read(sJit.GetMemory(), Q1D*Q1D*Q1D*NE*DIM*DIM),
      v.Read(x.GetMemory(), D1D*D1D*D1D*DIM*NE),
      e.Write(y.GetMemory(), esize));
   e.WriteBack(y.GetMemory(), esize);
}

typedef void (*fForceMultTranspose)(const int NE,
                                    const Array<real_t> &Bt,
                                    const Array<real_t> &B,
                                    const Array<real_t> &G,
                                    const DenseTensor &sJit,
                                    const Vector &X, Vector &Y);

template<typename fp_t>
static void ForceMultTranspose(const int DIM, const int D1D, const int Q1D,
                               const int L1D, const int NE,
                               const Array<real_t> &L2Bt,
                               const Array<real_t> &H1B,
                               const Array<real_t> &H1G,
                               const DenseTensor &stressJinvT,
                               const Vector &v,
                               Vector &e)
{
   // DIM, D1D, Q1D, L1D(=D1D-1)
   MFEM_VERIFY(L1D==D1D-1, "L1D!=D1D-1");
   const int id = ((DIM)<<8)|(D1D)<<4|(Q1D);
   static std::unordered_map<int, fForceMultTranspose> call =
   {
      {0x222,&ForceMultTranspose2D<fp_t,2,2,2,1>},
      {0x234,&ForceMultTranspose2D<fp_t,2,3,4,2>},
      {0x246,&ForceMultTranspose2D<fp_t,2,4,6,3>},
      {0x258,&ForceMultTranspose2D<fp_t,2,5,8,4>},
      {0x26A,&ForceMultTranspose2D<fp_t,2,6,10,5>},
      {0x322,&ForceMultTranspose3D<fp_t,3,2,2,1>},
      {0x334,&ForceMultTranspose3D<fp_t,3,3,4,2>},
      {0x346,&ForceMultTranspose3D<fp_t,3,4,6,3>},
      {0x358,&ForceMultTranspose3D<fp_t,3,5,8,4>}
   };
   if (!call[id])
   {
      mfem::out << "Unknown kernel 0x" << std::hex << id << std::endl;
      MFEM_ABORT("Unknown kernel");
   }
   call[id](NE, L2Bt, H1B, H1G, stressJinvT, v, e);
}

void ForcePAOperator::MultTranspose(const Vector &x, Vector &y) const
{
   H1R->Mult(x, Y);
   ForceMultTranspose<double>(dim, D1D, Q1D, L1D, NE,
                              L2D2Q->Bt, H1D2Q->B, H1D2Q->G,
                              qdata.stressJinvT, Y, X);
   if (prof.Enabled())
   {
      Rf.SetSize(L2sz);
      ForceMultTranspose<float>(dim, D1D, Q1D, L1D, NE,
                                L2D2Q->Bt, H1D2Q->B, H1D2Q->G,
                                qdata.stressJinvT, Y, Rf);
      prof.Profile(Y, X, Rf);
   }
   if (L2R) { L2R->MultTranspose(X, y); }
   else { y = X; }
}

void PrecisionProfiler::Profile(const Vector &in,
                                const Vector &out_d, const Vector &out_f)
{
   // Element-level relative difference: the l2 norm of the difference of the
   // element output vectors, divided by the mean absolute value of the
   // element input vector.
   const int in_sz = in.Size() / NE, out_sz = out_d.Size() / NE;
   const real_t *x = in.HostRead();
   const real_t *yd = out_d.HostRead(), *yf = out_f.HostRead();
   real_t *el_sens = sens.HostReadWrite();
   for (int e = 0; e < NE; e++)
   {
      double diff = 0.0, avg = 0.0;
      for (int i = 0; i < out_sz; i++)
      {
         const double d = yd[e*out_sz + i] - yf[e*out_sz + i];
         diff += d * d;
      }
      for (int i = 0; i < in_sz; i++) { avg += fabs(x[e*in_sz + i]); }
      diff = sqrt(diff / out_sz);
      avg /= in_sz;
      const double rel = (avg > 0.0) ? diff / avg :
                         (diff > 0.0 ? HUGE_VAL : 0.0);
      el_sens[e] = std::max(el_sens[e], static_cast<real_t>(rel));
   }
}

void PrecisionProfiler::Report(const char *name) const
{
   // Elements with the highest and lowest collected sensitivity.
   struct { double val; int rank; } loc_max{-1.0, 0}, loc_min{HUGE_VAL, 0};
   int e_max = -1, e_min = -1;
   const real_t *el_sens = sens.HostRead();
   for (int e = 0; e < sens.Size(); e++)
   {
      if (el_sens[e] > loc_max.val) { loc_max.val = el_sens[e]; e_max = e; }
      if (el_sens[e] < loc_min.val) { loc_min.val = el_sens[e]; e_min = e; }
   }

   const MPI_Comm comm = pmesh.GetComm();
   int rank;
   MPI_Comm_rank(comm, &rank);
   loc_max.rank = loc_min.rank = rank;
   auto glob_max = loc_max, glob_min = loc_min;
   MPI_Allreduce(&loc_max, &glob_max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, comm);
   MPI_Allreduce(&loc_min, &glob_min, 1, MPI_DOUBLE_INT, MPI_MINLOC, comm);

   // Global element numbers, sent from the ranks owning the elements.
   long long ge_max = (e_max >= 0) ? pmesh.GetGlobalElementNum(e_max) : -1;
   long long ge_min = (e_min >= 0) ? pmesh.GetGlobalElementNum(e_min) : -1;
   MPI_Bcast(&ge_max, 1, MPI_LONG_LONG, glob_max.rank, comm);
   MPI_Bcast(&ge_min, 1, MPI_LONG_LONG, glob_min.rank, comm);

   if (rank == 0)
   {
      mfem::out << name << " sensitivity: max "
                << glob_max.val << " (element " << ge_max << "), min "
                << glob_min.val << " (element " << ge_min << ")" << std::endl;
   }
}

} // namespace hydrodynamics

} // namespace mfem
