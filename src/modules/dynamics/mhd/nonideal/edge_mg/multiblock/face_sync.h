#pragma once

#include <array>
#include <map>
#include <vector>

#include "../../../../../../../src/device/device.h"
#include "../edge_mg_mf.h"
#include "topology.h"

namespace comm
{
    class base_t;
}

namespace mhd_ee::ni::edge_mg::multiblock
{

//  The shared unknowns of a mesh of blocks: the sync_t of
//  the
//  blocks' hierarchies. A smoothing sweep keeps the copies
//  equal
//  when the residual is the sum of the holders' partial
//  residuals
//  and the diagonal the sum of theirs. Shared edges are
//  numbered
//  per level from the mesh shape, identically on every
//  rank.

class face_sync_t : public sync_t
{
public:
    ////////// Types //////////
    //  A block of this rank:  its hierarchy and its
    //  region in the mesh.
    struct block_t
    {
        mf_t *              mf { nullptr };
        int              reg[ 3 ] { 0, 0, 0 };
    };
    ////////// Functions //////////
    __host__ face_sync_t( );
    __host__ ~face_sync_t( );
    face_sync_t( const face_sync_t & ) = delete;
    face_sync_t & operator =
        ( const face_sync_t & ) = delete;
    //  The tables,  once the blocks are built.  `n_reg`
    //  are the regions of the mesh and `per` its periodic
    //  axes;  the cells of a block at a level are those of
    //  its complex there.  A block may hold no unknown.
    __host__ void build
    ( device::base_t & dev,
      const std::vector< block_t > & blk,
      const index3_t & n_reg,
      const bool ( & per )[ 3 ],
      comm::base_t * p_com = nullptr );
    __host__ void free( );
    __host__ void diag_sync
        ( mf_t & m, const int & l ) override;
    __host__ void scale
        ( mf_t & m, const int & l, float_t * p_v ) override;
    //  The partial residuals of level `l` of every block
    //  ( mf_t::cycle_resid ),  summed over the holders and
    //  the ranks into every block.  A collective over the
    //  ranks.
    __host__ void sum_residuals( const int & l );
    //  Counts,  since the build:  the sums over the
    //  holders,  and the reductions over the ranks.
    int               n_sum;
    int               n_red;
private:
    ////////// Data //////////
    device::base_t *          p_dev;
    comm::base_t *            p_com;
    bool                       ready;
    std::vector< block_t >         blk;
    //  one level:  the shared edges of the mesh at that
    //  level and their sum;  per block,  the pairs
    //  ( unknown of the block,  shared edge ),  as offsets
    //  into one list
    struct lvl_t
    {
        int                 n_shared { 0 };
        //  the partial diagonals changed since the last
        //  sum ( the blocks refill one after another )
        bool                    dirty { true };
        float_t *               p_sum { nullptr };
        //  per shared edge,  one over its number of holders
        float_t *                 p_n { nullptr };
        std::vector< int >            u;
        std::vector< int * >        p_u;
        std::vector< int * >        p_g;
        std::vector< float_t >     h_sum;
    };
    std::vector< lvl_t >               lv;
    ////////// Functions //////////
    //  The inverse diagonals (`diag`) or the partial
    //  residuals of level `l` of every block replaced by
    //  their sum over the holders and the ranks.
    __host__ void _all( const int & l, const bool & diag );
    //  The damping factor of level `l` of every block set
    //  to the smallest of them,  its lam to the largest.
    __host__ void _damping( const int & l );
    //  A pass over the n entries of its lists.
    template< class op_T >
    __host__ static void _pass
    ( device::base_t & d, const op_T & op, const int & n );
    //  The global key of local edge e of cell i of a block
    //  at
    //  reg: direction plus the three node coordinates on
    //  the
    //  mesh lattice ( folded on a periodic axis ).
    __host__ static std::array< int, 4 > _edge_key
    ( const idx_t & i, const int & e,
      const int ( & reg )[ 3 ],
      const int ( & nb )[ 3 ], const int ( & na )[ 3 ],
      const bool ( & per )[ 3 ] );
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
