#pragma once

#include "edge_mg_cplx.h"
#include "edge_mg_csr.h"
#include "edge_mg_geo.h"

//  The operator / solver seam.  The implicit step asks one
//  question: solve A x = b, A = M1 + dt K ( SPD, compact ).
//  The operator side knows nothing of the backend; the
//  backend
//  ( mf_t ) reaches A only through a matvec, improves a
//  warm
//  start, and reports the true residual and the reduction
//  count.

namespace mhd_ee::ni::edge_mg
{
using type::float_t;

#if PRECISION == 2
constexpr float_t edge_mg_default_tol = 1.e-10;
constexpr float_t edge_mg_default_ee_tol = 1.e-12;
#else
constexpr float_t edge_mg_default_tol = 1.e-6;
constexpr float_t edge_mg_default_ee_tol = 1.e-5;
#endif

//////////////////////////////////////////////////////////
//  Knobs, per solve. There is one backend, so no `method`.
struct solve_par_t
{
    int       it_max { 200 };
    float_t       tol { edge_mg_default_tol };
};

//  The Krylov statistics a device solve returns:
//  iterations,
//  dot products ( the quantity that caps scalability ) and
//  the
//  recursive residual.  The one statistics type the device
//  solvers share; the face solve computes its own scalars
//  on
//  the device ( `edge_mg_rep_dev.h` ).
struct pcg_stat_t
{
    int        it { 0 };
    int     n_red { 0 };
    float_t   res { 0. };
};

struct solve_stat_t
{
    int         it   { 0 };
    int       n_red  { 0 };  // scalar dot products
    int       n_comm { 0 };  // batch readbacks on device
    float_t     res   { 0. };
    //  The tail's constitutive ( EMF ) solve is reported
    //  separately: it is a post-processing projection, not
    //  part of the linear solve, and its iteration count
    //  must
    //  not be charged to the convergence test.
    int      emf_it  { 0 };
    float_t emf_res  { 0. };
};

};  // namespace mhd_ee::ni::edge_mg