#pragma once

#include <cstddef>
#include <map>
#include <vector>

#include "../edge_mg_cplx.h"
#include "topology.h"

//  The global edge space of a same-level block grid and
//  each
//  block's place in it. An edge leaves the space only where
//  every
//  holder drops it; the dofs are numbered in key order. The
//  mesh
//  operator is the sum of the blocks' contributions over
//  this map:
//  S = P^T ( sum_b S_b ) P.

namespace mhd_ee::ni::edge_mg::multiblock
{

class edge_map_t
{
public:
    ////////// Types //////////
    //  One block's edges in the global space.
    struct block_t
    {
        //  local edge -> dof,  -1 = dropped
        std::vector< int >  gid;
        //  local edge -> its place among all the global
        //  edges,  the dropped ones included
        std::vector< int >  gid_all;
        //  local edge -> its place among all the global
        //  edges once every fine half is taken to its
        //  coarse edge:  the coarse edge and its two
        //  halves are one entry,  where by `gid_all`
        //  the second half is an entry of its own.  A
        //  mean over the copies of such an entry spans
        //  the cells of both levels around one edge.
        std::vector< int >  gid_grp;
        //  The weight of the block's copy in its global
        //  degree of freedom: 1 on a copy of the same
        //  level,
        //  and 1/2 on a fine half of a 2:1 interface, whose
        //  degree of freedom is the coarse edge.  The value
        //  and the residual of a copy are both taken times
        //  this weight,  which keeps the assembled operator
        //  symmetric:  P and P^T are the same map.
        std::vector< float_t > w;
    };
    ////////// Data //////////
    ////////// Functions //////////
    __host__ edge_map_t( );
    //  Place the edges of one block.  `drop[ e ]` is the
    //  block's own verdict on its local edge e ( nonzero:
    //  not a degree of freedom ).  The block must be a
    //  leaf of the grid:  a masked one offers no cells.
    __host__ void add_block
    ( const global_topology_t & g, const cplx_t & c,
      const mesh::region_logic_t & reg,
      const std::vector< int > & drop );
    //  Place the edges of one block given their keys ( the
    //  keys of `global_topology_t` on a same-level grid, or
    //  of `refine_t` on a 2:1 one ). The two forms fill the
    //  same tables; the key form exists so that a
    //  mixed-level
    //  mesh can use the map at all.
    __host__ void add_block_keys
    ( const std::vector< key_t > & key,
      const std::vector< int > & drop );
    //  Find the copy of a key in `b`'s table: the interface
    //  relation of a 2:1 mesh names its members that way.
    __host__ bool find_copy
    ( const std::size_t & b, const key_t & k,
      int & e ) const;
    //  One interface edge of a 2:1 grid. `coarse` is the
    //  key
    //  of the coarse edge and `half1` the key of its SECOND
    //  fine half; the first fine half carries the coarse
    //  key
    //  itself, so it needs no alias. A copy is named by its
    //  block and the index of the edge in that block, which
    //  is how the weights tell the coarse copy from the
    //  fine
    //  ones.  Declared before `close( )`.
    __host__ void add_interface
    ( const key_t & coarse, const key_t & half1,
      const std::size_t & b_c, const int & e_c,
      const std::size_t & b_f0, const int & e_f0,
      const std::size_t & b_f1, const int & e_f1 );
    //  One more copy of a fine half.  An interface edge on
    //  a seam of two fine leaves is held by both,  and one
    //  on a periodic seam twice by a single leaf:  every
    //  copy of a half is that half,  so every copy takes
    //  the half weight.  Declared before close( ).
    __host__ void add_half
    ( const std::size_t & b, const int & e );
    //  Number the degrees of freedom.  Throws
    //  std::logic_error when two blocks disagree about an
    //  edge,  and std::runtime_error when no block came.
    __host__ void close( );
    __host__ std::size_t n_dof( ) const;
    //  every global edge,  the dropped ones included
    __host__ std::size_t n_all( ) const;
    //  The global edges every block dropped.
    __host__ std::size_t n_dropped( ) const;
    __host__ std::size_t n_block( ) const;
    __host__ const block_t & block
        ( const std::size_t & b ) const;
    //  The canonical key of every degree of freedom,  in
    //  the order of the numbering.  Empty until close( ).
    __host__ const std::vector< key_t > & keys( ) const;
    //  The keys of the copies one degree of freedom holds:
    //  one on a same-level share,  three on a 2:1 interface
    //  ( the coarse edge and its two fine halves, the first
    //  of which carries the coarse key ).
    __host__ std::vector< key_t >
        copies( const key_t & k ) const;
    //  The weight of the copy `e` of block `b`:  1 on a
    //  same-level share,  1/2 on a fine half.
    __host__ float_t weight
        ( const std::size_t & b, const int & e ) const;
    //  The canonical key of every edge,  the dropped ones
    //  included,  in the order of their places among all
    //  the edges.  Empty until close( ).
    __host__ const std::vector< key_t > & keys_all( )
        const;
private:
    //  Declare the weight of one copy.  A copy named
    //  twice must agree with itself.
    __host__ void _put
    ( const std::size_t & b, const int & e,
      const float_t & w );
    //  -1:  dropped by every block so far;  1:  kept.
    //  std::map orders the keys,  which IS the numbering.
    std::map< key_t, int >       state;
    //  the global key of every local edge,  per block
    std::vector< std::vector< key_t > > lkey;
    //  the weight of every local edge,  per block
    std::vector< std::vector< float_t > > lw;
    //  the weight declared for one copy:  ( block, edge )
    std::map< std::pair< std::size_t, int >, float_t > wt;
    //  a fine half's key -> the key of its coarse edge
    std::map< key_t, key_t >     alias;
    std::vector< block_t >     blocks;
    std::vector< key_t >        key_v;
    std::vector< key_t >   key_all_v;
    bool                        closed;
};

};  // namespace mhd_ee::ni::edge_mg::multiblock
