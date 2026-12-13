#pragma once

#include <cstddef>
#include <vector>

#include "topology.h"

namespace mhd_ee::ni::edge_mg::multiblock
{

//  The keys and interface incidence of a static 2:1 block
//  grid.
//  Keys live on the finest lattice; an interface edge is
//  one
//  coarse edge and two fine halves.  Separate from
//  global_topology_t: the same-level grid keeps its own
//  path.

class refine_t
{
public:
    ////////// Types //////////
    //  One interface entity:  the coarse edge and the two
    //  fine edges that cover it.
    struct pair_t
    {
        key_t         coarse;
        key_t          fine[ 2 ];
    };
    ////////// Functions //////////
    //  Throws unless the leaves sit at one or two levels
    //  and
    //  the tree tiles the domain on the finest lattice.
    __host__ refine_t( const mesh::tree_t & tree,
                       const mesh::idx_t & n_cell_block );
    __host__ int lvl_min( ) const;
    __host__ int lvl_max( ) const;
    __host__ std::size_t n_leaf( ) const;
    //  The cells of the finest lattice along each axis.
    __host__ const index3_t & n_cell( ) const;
    //  The finest-lattice key of an entity of a leaf.
    __host__ key_t cell
    ( const mesh::region_logic_t & reg,
      const mesh::idx_t & i ) const;
    __host__ key_t edge
    ( const mesh::region_logic_t & reg,
      const mesh::idx_t & i, const int & axis ) const;
    //  Every edge key a leaf holds,  in the order the class
    //  enumerates them:  the nodes of its cells,  and for
    //  each node the edges that start there -- the ones of
    //  its +1 face included, since an interface edge of the
    //  coarse side is often exactly that row. Along its own
    //  axis an edge starts before the last node:  one named
    //  by that node belongs to the neighbour.
    __host__ void leaf_edges
    ( const mesh::region_logic_t & reg,
      std::vector< key_t > & out ) const;
    //  Every coarse-side edge that has two fine
    //  counterparts,
    //  with those counterparts.  Sorted by the coarse key.
    __host__ const std::vector< pair_t > &
        interface_edges( ) const;
    //  Periodic wrap of a key:  the node N of a periodic
    //  axis IS the node 0,  on the finest lattice.
    __host__ key_t canonical( key_t k ) const;
    //  Whether a key is held by a leaf at `lvl_max`.
    __host__ bool fine_side( const key_t & k ) const;
private:
    ////////// Data //////////
    mesh::idx_t              n_cb;
    index3_t               n_cell_;
    int                    lvl_min_;
    int                    lvl_max_;
    std::size_t             n_leaf_;
    //  The leaves,  for the local-to-global keys.
    std::vector< mesh::region_logic_t > leaf_;
    //  The periodic axes of the tree:  a key on one of them
    //  wraps to the same node,  as on a same-level grid.
    bool                    per_[ 3 ];
    std::vector< pair_t >  iface_;
    //  The fine side's edges,  as keys:  the set that tells
    //  which of a coarse edge's two halves exist.
    std::vector< key_t >   fine_;
    ////////// Functions //////////
    __host__ static int _shift( const int & l_max,
                                const int & l );
    __host__ key_t _key( const mesh::region_logic_t & reg,
                         const entity_t & kind,
                         const mesh::idx_t & i,
                         const int & axis ) const;
    __host__ void _build_interface( );

};

}  // namespace mhd_ee::ni::edge_mg::multiblock
