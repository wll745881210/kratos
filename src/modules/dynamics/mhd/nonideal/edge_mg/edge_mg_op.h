#pragma once
//
//  edge_mg_op.h -- the ASSEMBLED operators of a hierarchy,
//  built
//  from per-cell blocks so the matrix-free operator can be
//  checked
//  against an independently assembled one.  Nothing in the
//  production step solves with these.

#include <vector>

#include "edge_mg_hier.h"
#include "edge_mg_global.h"

namespace mhd_ee::ni::edge_mg
{
using type::float_t;

////////////////////////////////////////////////////////////
//  One level's assembled triple,  and the construction of a
//  whole stack of them.

struct op_lvl_t
{
    ////////// Data //////////
    csr_t                   M1, K;   // compact space
    csr_t                      A;   // M1 + dt K
    ////////// Functions //////////
    //  M1, K and A = M1 + dt K of one level, from the
    //  per-cell
    //  blocks and the compact numbering ( the three share
    //  their
    //  sparsity by construction ).
    __host__ void assemble
    ( const cplx_t & c, const cell_blk_t * p_blk,
      const std::vector< int > & keep, const std::vector< int > & comp,
      const int & n_compact, const drop_t & mode, const float_t & dt );
    //  A = M1 + dt K,  in the same pattern as M1 ( a plain
    //  elementwise blend;  the buffers are not shared ).
    __host__ void form_a( const float_t & dt );
    //  Build every level from the blocks and the transfers.
    //  Level 0 is assembled straight from the blocks; every
    //  coarse level is the Galerkin image of the one below,
    //  M1
    //  and K carried SEPARATELY so dt is never baked into
    //  P.
    __host__ static void build
    ( const hier_t & h, const cell_blk_t * p_blk, const float_t & dt,
      std::vector< op_lvl_t > & op );
};

}   //  namespace mhd_ee::ni::edge_mg
