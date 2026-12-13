#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../../../../../../src/mesh/tree/tree.h"

namespace mhd_ee::ni::edge_mg::multiblock
{

//  Global identity of the mesh entities of a same-level
//  block grid.  A key is a logical coordinate on the global
//  lattice of the block level -- never a block-local index,
//  a traversal order,  an id_g or a pointer -- so two
//  blocks that share an entity compute the same key for it,
//  and every rank derives the same owner from a key alone.
//
//  Conventions follow cplx_t:  an edge is identified by its
//  direction and its lower node,  a face by its normal and
//  its lower node.  Coordinates are 64 bit on the host.

using index_t = std::int64_t;
using index3_t = std::array< index_t, 3 >;

enum class entity_t : int
{
    cell = 0,
    node = 1,
    edge = 2,
    face = 3
};

//  Per axis a:  bit 2a is the lower physical face,  bit
//  2a + 1 the upper one.  A periodic face is not a
//  boundary,  and neither is a block interface.
enum boundary_flag_t : unsigned
{
    bnd_none = 0u
};

struct key_t
{
    entity_t kind;
    index3_t i;
    int      axis;  //  Edge direction or face normal;
                     //  -1 for cells and nodes

    __host__ bool operator == ( const key_t & r ) const;
    __host__ bool operator <  ( const key_t & r ) const;
};

struct owner_t
{
    mesh::region_logic_t reg;
    int                 rank;
};

//////////////////////////////////////////////////////////
//  The topology of one level of a product grid of
//  equal-shaped blocks

class global_topology_t
{
    ////////// Data //////////
    const mesh::tree_t * p_tree;
    mesh::idx_t           n_cb;
    index3_t             n_reg;
    index3_t            n_glob;
    std::size_t         n_leaf;
    int                  lvl;

    ////////// Internal interfaces //////////
    __host__ key_t _from_local
    ( const entity_t & kind,
      const mesh::region_logic_t & reg,
      const mesh::idx_t & i, const int & axis ) const;
    __host__ bool _node_like
    ( const entity_t & kind, const int & axis,
      const int & a ) const;
    __host__ index_t _upper
    ( const entity_t & kind, const int & axis,
      const int & a ) const;
    __host__ void _require_valid( const key_t & k ) const;

public:
    ////////// Construction //////////
    //  Throws unless every leaf of the tree sits at one
    //  level and the leaves tile the domain:  the same
    //  level
    //  block grid is the only supported case.
    __host__ global_topology_t
    ( const mesh::tree_t & tree,
      const mesh::idx_t & n_cell_block );

    ////////// Mesh description //////////
    __host__ int level( ) const;
    __host__ int n_dim( ) const;
    __host__ std::size_t n_blocks( ) const;
    __host__ bool periodic( const int & axis ) const;
    __host__ const mesh::idx_t & n_cell_block( ) const;
    __host__ const index3_t & n_region( ) const;
    __host__ const index3_t & n_cell( ) const;

    ////////// Local-to-global keys //////////
    //  `i` counts from the first effective cell of block
    //  `reg`;  no ghost layers.
    __host__ key_t cell
    ( const mesh::region_logic_t & reg,
      const mesh::idx_t & i ) const;
    __host__ key_t node
    ( const mesh::region_logic_t & reg,
      const mesh::idx_t & i ) const;
    __host__ key_t edge
    ( const mesh::region_logic_t & reg,
      const mesh::idx_t & i, const int & axis ) const;
    __host__ key_t face
    ( const mesh::region_logic_t & reg,
      const mesh::idx_t & i, const int & axis ) const;

    ////////// Global-key operations //////////
    //  Wraps the periodic axes,  so that the two copies of
    //  a periodic face coincide.  Idempotent.
    __host__ key_t canonical( key_t k ) const;
    __host__ bool valid( const key_t & k ) const;

    //  The one leaf block that owns the entity:  the block
    //  of its lowest incident cell,  a pure function of the
    //  canonical key.  The owner always touches the entity.
    __host__ owner_t owner( const key_t & k ) const;

    __host__ unsigned boundary( const key_t & k ) const;

    //  The global cells that contain the entity,  as
    //  canonical keys,  without duplicates.
    __host__ std::vector< key_t > incident_cells
    ( const key_t & k ) const;

    //  Number of distinct canonical keys of one kind.
    __host__ std::size_t
    count( const entity_t & kind ) const;
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
