#pragma once

#include <tuple>
#include <vector>

#include "../../../../../../../src/device/device.h"
#include "../edge_mg_mf.h"
#include "../edge_mg_solve.h"
#include "coarse_grid.h"
#include "edge_map.h"
#include "face_sync.h"
#include "rank_plan.h"

namespace mhd_ee::ni::edge_mg::multiblock
{

//  The solve over the edge space of the blocks of one rank
//  ( and
//  over the ranks ): S = P^T ( sum_b S_b ) P. The PCG runs
//  on
//  global vectors; the preconditioner is the blocks'
//  V-cycles
//  summed ( additive ), with a mesh coarse grid when set.
//  The
//  exit test is the true residual of the global operator.

class global_solve_t
{
public:
    ////////// Types //////////
    //  What a block offers:  its matrix-free hierarchy
    //  ( M1 + dt K on the blocks of the step ),  the table
    //  local edge -> compact unknown,  and -- for the
    //  constitutive EMF --  the hierarchy whose operator is
    //  M1 ( null when the block has none ).
    struct block_t
    {
        mf_t *                           mf { nullptr };
        mf_t *                        mf_m1 { nullptr };
        const std::vector< int > *      comp { nullptr };
    };
    ////////// Functions //////////
    __host__ global_solve_t( );
    __host__ ~global_solve_t( );
    global_solve_t( const global_solve_t & ) = delete;
    global_solve_t & operator =
        ( const global_solve_t & ) = delete;
    //  The tables and the scratch,  once the blocks are
    //  built.  The blocks keep their hierarchies;  the
    //  order of `blk` is the order of the edge map's.
    //  `plan` is the share of this rank in the edge
    //  spaces;  null when the blocks lie on one rank.
    __host__ void build
    ( device::base_t & dev, const edge_map_t & map,
      const std::vector< block_t > & blk,
      rank_plan_t * plan = nullptr );
    __host__ void free( );
    //  The coarse grids over the blocks,  one per system;
    //  both null on a mesh of one block.  A `free` forgets
    //  them,  so they are set again after every build.
    __host__ void set_coarse
        ( coarse_grid_t * cg, coarse_grid_t * cg_m1,
          face_sync_t * fs, face_sync_t * fs_m1 );
    //  The right-hand side of a step:  every block has put
    //  M1 a_old into its level-0 vector b ( gather,  rhs_m1
    // ),  and the copies are summed into the global
    //  vector.
    //  `dt` is the step the blocks were refilled for.
    __host__ void rhs( const float_t & dt );
    //  The PCG on the global vectors.  `warm` starts from
    //  the solution of the previous call.
    __host__ pcg_stat_t solve
    ( const float_t & tol, const int & it_max,
      const bool & warm );
    //  The solution into every block's level-0 vector x.
    __host__ void scatter( );
    //  The constitutive EMF,  M1 E = b,  on the same
    //  tables:  every block has put its right-hand side
    //  into the level-0 vector b of its M1 hierarchy,  the
    //  operator is the blocks' apply at dt = 0 and the
    //  preconditioner their cycles.  The EMF has a solution
    //  vector of its own,  so a warm start continues from
    //  the previous EMF,  not from the edge state.
    __host__ void rhs_emf( );
    __host__ pcg_stat_t solve_emf
        ( const float_t & tol, const int & it_max,
          const bool & warm );
    __host__ void scatter_emf( );
    __host__ int n_dof( ) const;
    //  y = S x,  on the device vectors ( for a gate ).
    __host__ void apply
    ( const float_t * p_x, float_t * p_y ) const;
    //  The global right-hand side and solution ( device ),
    //  of the edge system and of the constitutive EMF.  The
    //  two right-hand sides share one buffer:  it holds the
    //  one assembled last.
    __host__ const float_t * rhs( ) const;
    __host__ const float_t * solution( ) const;
    __host__ const float_t * rhs_emf( ) const;
    //  The work of the mesh V-cycles since the build,  for
    //  the record:  the cycles,  the sums of the partial
    //  residuals over the holders,  the reductions over the
    //  ranks and the solves on the coarse grid.
    __host__ int n_cyc( const int & k ) const;
    __host__ int n_sum( const int & k ) const;
    __host__ int n_red( const int & k ) const;
    __host__ int n_solve( const int & k ) const;
    __host__ const float_t * solution_emf( ) const;
    //  Write-back mode 0:  the strong EMF of an edge is
    //  the mean of eta J . dl over the cells around it, and
    //  around an edge on a block face the cells lie in two
    //  blocks.  Every block hands over its partial sum per
    //  edge  ( p_acc_b,  over its complex edges )  and the
    //  number of its cells around the edge  ( p_n_b );  the
    //  copies are summed on the edge space and the mean
    //  goes to the blocks' compact buffers  ( emf0 ).  An
    //  edge with no degree of freedom takes no part:  the
    //  block keeps its own mean.  The cells around an edge
    //  of a 2:1 interface lie on both levels:  the sum of a
    //  fine half is taken over the length of the coarse
    //  edge,  the mean over the cells of the group is the
    //  line integral of the coarse edge,  and a half takes
    //  its share of it,  one half.
    __host__ void emf0_average
    ( device::base_t & dev,
      const std::vector< float_t * > & p_acc_b,
      const std::vector< float_t * > & p_n_b );
    //  the mean of block b per local edge  ( device ),
    //  after emf0_average;  it stands until the next call
    __host__ const float_t * emf0( const std::size_t & b )
        const;
    //  the global edge of the compact unknown c of block b
    __host__ int cid( const std::size_t & b,
                      const int & c ) const;
    //  the group of the block's local edge e:  its place
    //  among all the global edges once every fine half
    //  is taken to its coarse edge,  those no block keeps
    //  included.  emf0_average sums and gathers by it.
    __host__ int cid_all( const std::size_t & b,
                          const int & e ) const;
    //  On the host, for the listed global edges: the
    //  blocks'
    //  sums around the edge and the number of their cells
    //  ( emf0_pick, after emf0_average ), and the
    //  constitutive
    //  EMF ( emf1_pick,  after scatter_emf ).  Over more
    //  than one rank,  an entry this rank does not own
    //  holds what its blocks summed ( emf0_pick )  or the
    //  value of the last gather ( emf1_pick ).
    __host__ void emf0_pick
    ( device::base_t & dev, const std::vector< int > & g,
      std::vector< float_t > & acc,
      std::vector< float_t > & n );
    __host__ void emf1_pick
    ( device::base_t & dev, const std::vector< int > & g,
      std::vector< float_t > & e );
private:
    ////////// Data //////////
    device::base_t *            p_dev;
    bool                        ready;
    int                        n_dof_;
    int                  n_cyc_[ 2 ];
    //  the share of this rank in the edge spaces,  and the
    //  entries a reduction runs over ( all of them on one
    //  rank )
    rank_plan_t *                   pl;
    //  the coarse grid over the blocks,  per system
    coarse_grid_t *               cg[ 2 ];
    face_sync_t *                 fs[ 2 ];
    int                         n_red_;
    real_vec_t                 vec;
    int                        n_all;   // unknowns
    float_t                        dt;
    std::vector< block_t >        blk;
    std::vector< int >             off;   // block -> buffer
    std::vector< int * >          p_cid;   // block -> cid
    //  the copies:  a CSR over the global edges
    int *                     p_cp_ptr;
    int *                     p_cp_b;
    int *                     p_cp_c;
    //  the weight of every copy,  in the order of the copy
    //  lists:  1 on a same-level share,  1/2 on a fine half
    float_t *                 p_cp_w;
    //  the source of a sum over the copies,  per block
    const float_t * *          p_src;
    //  the blocks' buffers
    float_t *                   p_xb;
    float_t *                   p_yb;
    float_t *                   p_zb;
    //  the global vectors;  p_xe is the solution of the
    //  constitutive EMF
    float_t *                    p_x;
    float_t *                   p_xe;
    float_t *                    p_b;
    float_t *                    p_r;
    float_t *                    p_p;
    float_t *                   p_ap;
    float_t *                    p_z;
    float_t *                 p_part;
    //  every global edge,  the dropped ones included:
    //  their number,  the offset of each block's edge
    //  buffer,  the table of each block  ( host and
    //  device ),  and the copies as a CSR over them
    int                           n_eg;
    std::vector< int >             off_e;
    std::vector< std::vector< int > > h_gida;
    std::vector< int * >           p_gida;
    //  the group of every local edge  ( host and device ):
    //  the entry of the edge space whose copies span the
    //  cells of both levels around a 2:1 interface edge.
    //  The blocks' partial sums are packed by their place
    //  among all the edges,  and summed and gathered by
    //  the group.
    std::vector< std::vector< int > > h_gidg;
    std::vector< int * >           p_gidg;
    int *                       p_ce_ptr;
    int *                       p_ce_b;
    int *                       p_ce_c;
    float_t *                   p_ce_w;
    //  the weight of every compact unknown of a block,  and
    //  of every edge of its all-edge table  ( device )
    std::vector< float_t * >      p_cw;
    std::vector< float_t * >     p_wall;
    //  the factor that turns a copy's partial sum into a
    //  line integral over its coarse edge:  1,  and 2 on
    //  a fine half  ( device,  per block )
    std::vector< float_t * >       p_em_s;
    //  write-back mode 0 over every edge:  the blocks'
    //  sums around an edge and the number of their cells
    //  around it  ( per block ),  their sums and mean over
    //  the copies  ( global ),  and the mean per block
    float_t *                  p_em_xb;
    float_t *                  p_em_yb;
    float_t *                  p_em_zb;
    float_t * p_em_acc;
    float_t * p_em_n;
    float_t * p_em_mean;
    //  the compact table of each block,  on the host,  and
    //  the scratch of the two picks
    std::vector< std::vector< int > > h_cid;
    int         * p_pick_i;
    float_t     * p_pick_a;
    float_t     * p_pick_b;
    int           n_pick_cap;
    //  The entries `g` of one space of a device vector.
    __host__ void _pick( device::base_t & dev,
                         const float_t * p_src,
                         const int & space,
                         const std::vector< int > & g,
                         float_t * p_out, int & cap,
                         float_t * & p_buf );
    //  the scalars of the iteration,  on the device:
    //  0 rz,  1 rn,  2 al,  3 be,  4 rr,
    //  5 b2s,  6 ok,  7 res
    float_t *              p_sc_all;
    float_t *                 p_sc[ 8 ];   // into p_sc_all
    ////////// Functions //////////
    //  The two systems share the tables:  `k` is 0 for
    //  the edge state and 1 for the constitutive EMF.
    __host__ mf_t & _mf( const std::size_t & b,
                         const int & k ) const;
    //  x_b = P x  for every block
    __host__ void _gather( const float_t * p_x,
                           float_t * p_xb,
                           const int & k ) const;
    //  the same over every edge:  the blocks' buffers are
    //  indexed by the local edge
    __host__ void _gather_e( const float_t * p_x,
                             float_t * p_xb ) const;
    __host__ void _sum_e( const float_t * const * p_src,
                          float_t * p_y ) const;
    //  y = P^T y_b  ( a plain sum over the copies )
    __host__ void _sum( const float_t * const * p_src,
                        float_t * p_y ) const;
    //  y = S x  ( k = 1:  M1 x )  and the preconditioner,
    //  the blocks' V-cycles summed
    __host__ void _apply
        ( const float_t * p_x, float_t * p_y,
          const int & k ) const;
    __host__ const float_t * _pre( const float_t * p_r,
                                   const int & k );
    __host__ void _rhs( const int & k );
    __host__ pcg_stat_t _pcg
        ( const float_t & tol, const int & it_max,
          const bool & warm, const int & k );
    __host__ void _scatter( const int & k );
    __host__ void _alloc( const int & n );
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
