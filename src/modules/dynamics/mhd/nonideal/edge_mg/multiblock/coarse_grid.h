#pragma once

#include <vector>

#include "../../../../../../../src/device/device.h"
#include "../edge_mg_hier.h"
#include "../edge_mg_mf.h"

namespace comm
{
class base_t;
}

namespace mhd_ee::ni::edge_mg::multiblock
{

//  The coarse grid over the blocks of a mesh: level 0 is
//  one
//  grid over the whole mesh ( the coarsest cells of every
//  block ),
//  its operator the Galerkin image of the mesh operator.
//  The
//  blocks restrict down to it, it solves on the summed
//  residual,
//  and every block takes the correction back.

class coarse_grid_t
{
public:
    ////////// Types //////////
    //  What a block brings to the grid.
    struct block_t
    {
        mf_t *             mf { nullptr };
        //  its index among the blocks of the mesh
        int             g_blk { 0 };
        //  its first coarse cell,  in cells of the grid
        mesh::idx_t        off;
    };
    ////////// Functions //////////
    __host__ coarse_grid_t( );
    __host__ ~coarse_grid_t( );
    coarse_grid_t( const coarse_grid_t & ) = delete;
    coarse_grid_t & operator =
        ( const coarse_grid_t & ) = delete;
    //  The grid,  once the blocks are built.  `blk` holds
    //  the blocks of one rank,  all with one number of
    //  levels and one coarsest shape;  `n_blk_all` is the
    //  number of the blocks of the mesh.  `n_top` are the
    //  cells of the grid,  `per` its periodic axes,  `wall`
    //  its physical walls and `pole_lo` / `pole_hi` its
    //  poles --  those of the mesh.  `cdir`,  `n_lvl_max`
    //  and `bc_edge` are the coarsening the blocks were
    //  built with.  The cycle of `gm` takes the larger of
    //  the settings of the blocks.  `p_com` is the
    //  communicator of the mesh.
    __host__ void build
    ( device::base_t & dev,
      const std::vector< block_t > & blk,
      const int & n_blk_all, const mesh::idx_t & n_top,
      const bool ( & per )[ 3 ],
          const int ( & wall )[ 3 ][ 2 ],
      const bool & pole_lo, const bool & pole_hi,
      const int ( & cdir )[ 3 ], const int & n_lvl_max,
      const int & bc_edge, const float_t & coarse_tol,
      comm::base_t * p_com = nullptr );
    __host__ void free( );
    //  Level 0 of the grid from the coarsest blocks of the
    //  blocks,  then its coarser levels.  Once per solve of
    //  the edge state.  The first call also settles the
    //  solve:  it raises the cap of the coarsest solve and
    //  the number of stationary cycles until a solve
    //  contracts on a test residual,  and throws when
    //  neither does.
    __host__ void refill( );
    //  The solve the blocks share,  between the descent
    //  and the ascent of the cycle over the mesh:
    //  `n_cyc` stationary cycles of the grid on the summed
    //  residual of the coarsest levels of the blocks.  The
    //  count is fixed at the first `refill`,  so the solve
    //  is one linear operator.
    __host__ void solve( );
    //  The settings the grid kept:  the stationary cycles
    //  of a solve,  the cap of the coarsest solve,  and the
    //  contraction of a solve on the test residual.
    __host__ int n_smooth( ) const;
    __host__ int n_cyc( ) const;
    __host__ int coarse_iter( ) const;
    __host__ float_t contraction( ) const;
    //  Counts,  since the build:  the solves,  the
    //  V-cycles of the grid and the iterations of its
    //  coarsest solve.
    int            n_solve;
    int             n_vcyc;
    int         n_coarse_it;
    //  whether the first `refill` prints the settings
    bool                    verb;
private:
    ////////// Data //////////
    device::base_t *         p_dev;
    comm::base_t *           p_com;
    bool                     ready;
    bool                    filled;
    //  the hierarchy of the grid,  on the host and on the
    //  device;  level 0 of `gm` holds the coarsest cells of
    //  the blocks,  as dense per-cell blocks
    hier_t                       h;
    mf_t                        gm;
    //  the blocks of this rank
    std::vector< mf_t * >        mf;
    std::vector< int >        g_blk;
    int                  n_lvl_blk;
    int                  n_cell_blk;
    int                   n_blk_all;
    int                       n_dof0;
    int                     n_cyc_;
    int                 coarse_iter_;
    float_t              contraction_;
    //  per block:  compact unknown of its coarsest level
    //  ->  unknown of level 0 of the grid
    std::vector< std::vector< int > > h_map;
    std::vector< int * >              p_map;
    //  cell of the grid  ->  ( block of the mesh,  cell )
    std::vector< int >                h_cmap;
    int *                           p_cmap;
    //  the gathered blocks of every block of the mesh
    //  ( block by block ),  the residual,  the iterate and
    //  a scratch vector,  on the device
    float_t *                     p_src;
    float_t *                      p_r;
    float_t *                      p_w;
    float_t *                      p_y;
    //  the same gathered blocks and the residual,  on the
    //  host ( more than one rank )
    std::vector< float_t >         h_src;
    std::vector< float_t >            h_r;
    ////////// Functions //////////
    //  w after n stationary cycles of the grid on r;  the
    //  iterate is `p_w`.
    __host__ void _stationary
    ( const float_t * p_r, const int & n );
    //  | r - A w | / | r | after n cycles on a test
    //  residual r.
    __host__ float_t _contraction( const int & n );
    //  The coarsest operator of block `b` into a region of
    //  the mesh's cells:  its dense coarsest matrix,  or --
    //  for a block that ends on its level 0 -- its cells'
    //  `m1 + dt k`.
    __host__ void _put_coarse
        ( const std::size_t & b, float_t * p_dst );
    __host__ void _check( );
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
