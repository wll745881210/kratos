#pragma once
//
//  edge_mg_hier.h -- the GEOMETRIC half of the multigrid
//  hierarchy.
//
//  A matrix-free V-cycle does not need an assembled
//  operator, but it
//  does need the geometry: which cells the coarsening
//  keeps, the
//  canonical prolongation P ( fine rows x coarse columns ),
//  and the
//  compact numbering that every level shares with the
//  device. Those
//  are topology plus the three per-direction weight rules,
//  so they
//  live here, where they can be built without touching a
//  solver.
//
//  What is NOT here: the assembled operators, the HX
//  auxiliary spaces,
//  the site blocks, the Chebyshev workspaces, the dense
//  coarsest
//  factorisation and the host V-cycle. Those belong to the
//  assembled
//  path;  method 5 does not need them.
//
//  The three rules of build_P are written out one by one,
//  because
//  getting one wrong is catastrophic: the uncoarsened own
//  axis must
//  NOT be halved.

#include <vector>
#include <stdexcept>

#include "edge_mg_cplx.h"
#include "edge_mg_csr.h"

namespace mhd_ee::ni::edge_mg
{
using type::float_t;

//  The geometric half of the multigrid hierarchy: which
//  cells
//  the coarsening keeps, the canonical prolongation P (
//  fine rows
//  x coarse columns ), and the compact numbering every
//  level
//  shares with the device.  No assembled operator here.

struct mg_lvl_t
{
    idx_t                  n_ceff;
    cplx_t                      c;
    dof_map_t                 dof;   // the 1-form ( edge ) space
    dof_map_t               dof_f;   // the 2-form ( face ) space
    csr_t                      P;   // fine x coarse ( compact ),  l -> l+1
    //  The prolongation to the next ( coarse ) level: this
    //  fine
    //  level's twelve edges map only onto their parent
    //  coarse
    //  cell's twelve edges.
    __host__ csr_t build_P
    ( const mg_lvl_t & coarse, const int ( & cdir )[ 3 ] ) const;
};


////////////////////////////////////////////////////////////
//  Coarsening. n_lvl is a COLLECTIVE quantity in a
//  multi-block
//  run ( reduce it across blocks ); a single block does not
//  need
//  the reduction.



////////////////////////////////////////////////////////////
//  A_c = P^T A P


////////////////////////////////////////////////////////////
//  Site-block data for block Chebyshev.
//
//  A SITE is the set of edges that START at one node -- up
//  to three, one per direction.  The 3x3 diagonal block of
//  those dofs is inverted once and applied as a block
//  Jacobi preconditioner inside the Chebyshev polynomial.
//
//  The eight buckets are only a STORAGE partition ( parity
//  of the node indices ).  Block Chebyshev does not sweep
//  them sequentially and never updates a residual between
//  buckets:  the name `col` below is historical.
//
//  The representative of an edge is its LOWER node, which
//  is exactly what cplx_t::edge_key returns.


////////////////////////////////////////////////////////////
//  diag( B^T S B ) and the Gershgorin radius of its rows,
//  WITHOUT forming
//  the product.
//
//  B has at most four nonzeros per row ( d0: 2, d1: 3 ), so
//  the incident
//  list E( i ) of a space index is tiny and
//
//      (B^T S B)_ii = sum_{a,b in E(i)} B_a B_b S_{j_a j_b}
//  radius_i = sum_{a != b} |B_a B_b S_{j_a j_b}|
//
//  -- the same triangle inequality gershgorin_max uses, so
//  the two agree by
//  construction. Each S entry is a
//  binary search in a
//  row whose columns are sorted ( csr_t::build guarantees
//  it ).

////////////////////////////////////////////////////////////
//  The hierarchy: levels, numberings, transfers. Built once
//  per shape;  a step only refills the per-cell blocks.

struct hier_t
{
    std::vector< mg_lvl_t > L;
    //  the compact numbering of level 0 ( `make_keep` may
    //  permute it
    //  with site_major ), kept here so every caller agrees
    //  on it
    int                site_major { 1 };
    int                   bc_edge { 0 };

    __host__ void build
    ( const idx_t & n0, const bool ( & per )[ 3 ],
      const int ( & cdir )[ 3 ], const int & n_lvl_max,
      const bool & pole_lo = false,
      const bool & pole_hi = false,
      const int ( * wall )[ 2 ] = nullptr );
    //  The coarsening shape rules ( n_lvl is collective
    //  over blocks ).
    __host__ static int can_coarsen
    ( const idx_t & n, const int ( & cdir )[ 3 ] );
    __host__ static idx_t coarsen
    ( const idx_t & n, const int ( & cdir )[ 3 ] );
};

}   //  namespace mhd_ee::ni::edge_mg
