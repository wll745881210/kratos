#pragma once

#include "../../../../../../src/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

////////////////////////////////////////////////////////////
//  Minimal host linear algebra:  a CSR matrix built from
//  ( row, col, value ) triplets,  its matvec,  a Jacobi-
//  preconditioned conjugate gradient,  and the Galerkin
//  triple product. Host-only: nothing here is device code.
//
//  Why CG and not LU:  at PRECISION=2 a converged CG IS a
//  reference solution ( rtol 1e-13 ),  and it scales.

namespace mhd_ee::ni::edge_mg
{
using type::float_t;

struct csr_t
{
    ////////// Data //////////
    int                   n;
    //  The COLUMN count. A square operator has ncol == n,
    //  but
    //  G ( edges x nodes ) and C ( edges x faces ) are
    //  rectangular,
    //  and a Galerkin product needs the COLUMN count of the
    //  transfer.
    int                ncol;
    std::vector< int   >  ptr;   // n + 1
    std::vector< int   >  idx;
    std::vector< float_t > val;

    ////////// Functions //////////
    __host__ void build( const int & n_,
                std::vector< int    > & rows,
                std::vector< int    > & cols,
                std::vector< float_t > & vals );
    //  the same, with the column count given by the caller.
    __host__ void build( const int & n_, const int & ncol_,
                std::vector< int > & rows,
                std::vector< int > & cols,
                std::vector< float_t > & vals );
    __host__ void mul( const std::vector< float_t > & x,
              std::vector< float_t > & y ) const;
    //  y = A^T x
    __host__ void mul_t( const std::vector< float_t > & x,
                std::vector< float_t > & y ) const;
    __host__ std::vector< float_t > diag(  ) const;
    //  Jacobi-preconditioned CG.  Returns the TRUE residual
    //  |b - A x| / |b|;  `it` is the iteration count.
    __host__ float_t cg( const std::vector< float_t > & b,
                std::vector< float_t > & x, const float_t & tol,
                const int & it_max, int & it ) const;
    //  A_c = P^T A P, the Galerkin image on the coarse
    //  space.
    __host__ csr_t galerkin( const csr_t & P, const int & nc ) const;
    __host__ static float_t _dot( const std::vector< float_t > & a,
                const std::vector< float_t > & b );
};

};  // namespace mhd_ee::ni::edge_mg
