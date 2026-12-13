#include "refine.h"
#include "../../../../../../utilities/mapping/mapping.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace mhd_ee::ni::edge_mg::multiblock
{

//  The key of a cell of a leaf at the finest lattice,  and
//  the edges of that cell: the lower node of an edge is the
//  cell's node unless the edge runs along the cell's own
//  axis,  where it starts at the cell's lower corner.

//////////////////////////////////////////////////////////
//  Construction

refine_t::refine_t
( const mesh::tree_t & tree,
  const mesh::idx_t & n_cell_block )
    : n_cb( n_cell_block ), n_cell_{ 1, 1, 1 },
      lvl_min_( -1 ), lvl_max_( -1 ), n_leaf_( 0 )
{
    per_[ 0 ] = false;
    per_[ 1 ] = false;
    per_[ 2 ] = false;
    for( const auto & p : tree )
    {
        if( p.second.mask )
            continue;
        const int l = p.first.level;
        lvl_min_ =
            lvl_min_ < 0 ? l : std::min( lvl_min_, l );
        lvl_max_ = std::max( lvl_max_, l );
        leaf_.push_back( p.first );
        ++ n_leaf_;
    }
    if( lvl_min_ < 0 )
    {
        throw std::runtime_error
            ( "edge_mg::multiblock::refine_t: the mesh tree"
              " has no leaf block" );
    }
    if( lvl_max_ - lvl_min_ > 1 )
    {
        throw std::runtime_error
            ( "edge_mg::multiblock::refine_t: the leaves "
              "span"
              " more than one refinement level" );
    }
    for( int a = 0; a < 3; ++ a )
        per_[ a ] = tree.periodic[ a ];
    //  The finest lattice:  the level-l_max index space of
    //  the tree,  times the cells of a leaf.
    for( int a = 0; a < 3; ++ a )
    {
        const index_t nr = a < tree.n_dim
                         ? index_t( tree.reg_max[ a ] )
                           << lvl_max_ : index_t( 1 );
        if( nr < 1 || n_cb[ a ] < 1 )
        {
            throw std::runtime_error
                ( "edge_mg::multiblock::refine_t: empty "
                  "block"
                  " grid axis" );
        }
        n_cell_[ a ] = nr * index_t( n_cb[ a ] );
    }
    _build_interface( );
    return;
};

int refine_t::_shift( const int & l_max, const int & l )
{
    return l_max - l;
};

key_t refine_t::_key
( const mesh::region_logic_t & reg, const entity_t & kind,
  const mesh::idx_t & i, const int & axis ) const
{
    const int s = _shift( lvl_max_, reg.level );
    key_t k;
    k.kind = kind;
    k.axis = axis;
    for( int a = 0; a < 3; ++ a )
        k.i[ a ] =
            ( index_t( reg[ a ] ) * index_t( n_cb[ a ] )
                   + index_t( i[ a ] ) ) << s;
    return k;
};

key_t refine_t::cell( const mesh::region_logic_t & reg,
                      const mesh::idx_t & i ) const
{
    return _key( reg, entity_t::cell, i, -1 );
};

key_t refine_t::edge
( const mesh::region_logic_t & reg, const mesh::idx_t & i,
  const int & axis ) const
{
    return _key( reg, entity_t::edge, i, axis );
};

key_t refine_t::canonical( key_t k ) const
{
    for( int a = 0; a < 3; ++ a )
    {
        if( ! per_[ a ] )
            continue;
        const index_t n = n_cell_[ a ];
        int dq, dr;
        utils::divmod( dq, dr, k.i[ a ], n );
        k.i[ a ] = dr < 0 ? dr + n : dr;
    }
    return k;
};

void refine_t::leaf_edges
( const mesh::region_logic_t & reg,
  std::vector< key_t > & out ) const
{
    const index_t n0 = n_cb[ 0 ] + 1;
    const index_t n1 = n_cb[ 1 ] + 1;
    const index_t n2 = n_cb[ 2 ] + 1;
    for( index_t c = 0; c < n0 * n1 * n2; ++ c )
    {
        int q0, r0, q1, r1;
        utils::divmod( q0, r0, c, n0 );
        utils::divmod( q1, r1, q0, n1 );
        const mesh::idx_t nd( r0, r1, q1 );
        for( int d = 0; d < 3; ++ d )
        {
            //  along its own axis an edge starts before
            //  the last node:  one named by that node
            //  belongs to the neighbour
            if( nd[ d ] >= index_t( n_cb[ d ] ) )
                continue;
            out.push_back
                ( _key( reg, entity_t::edge, nd, d ) );
        }
    }
    return;
};

//////////////////////////////////////////////////////////
//  The interface

void refine_t::_build_interface( )
{
    //  The fine side's edges, as a set: an edge of a coarse
    //  leaf is an interface edge when the two edges that
    //  cover it on the finest lattice are both held by a
    //  leaf at the finer level.  That check needs no
    //  neighbour bookkeeping and covers every pair of
    //  leaves
    //  the tree can express.

    for( const mesh::region_logic_t & r : leaf_ )
    {
        if( r.level != lvl_max_ )
            continue;
        //  Every edge of the leaf's cells:  a cell holds
        //  n_cb cells;  its edges are the n_cb + 1 nodes
        //  along each axis and the 12 edges per cell.  The
        //  set is filled from the nodes,  so each edge is
        //  produced once.
        const index_t n0 = n_cb[ 0 ] + 1;
        const index_t n1 = n_cb[ 1 ] + 1;
        const index_t n2 = n_cb[ 2 ] + 1;
        for( index_t c = 0; c < n0 * n1 * n2; ++ c )
        {
            int q0, r0, q1, r1;
            utils::divmod( q0, r0, c, n0 );
            utils::divmod( q1, r1, q0, n1 );
            const mesh::idx_t nd( r0, r1, q1 );
            for( int d = 0; d < 3; ++ d )
            {
                //  A leaf's edges include its +1 face's;
                //  along its own axis an
                //  edge starts before the last node ( one
                //  named by that node
                //  belongs to the neighbour ).
                if( nd[ d ] >= index_t( n_cb[ d ] ) )
                    continue;
                fine_.push_back
                    ( _key( r, entity_t::edge, nd, d ) );
            }
        }
    }
    std::sort( fine_.begin( ), fine_.end( ) );
    fine_.erase
        ( std::unique( fine_.begin( ), fine_.end( ) ),
                 fine_.end( ) );
    iface_.clear( );
    for( const mesh::region_logic_t & r : leaf_ )
    {
        if( r.level != lvl_min_ )
            continue;
        const index_t n0 = n_cb[ 0 ] + 1;
        const index_t n1 = n_cb[ 1 ] + 1;
        const index_t n2 = n_cb[ 2 ] + 1;
        for( index_t c = 0; c < n0 * n1 * n2; ++ c )
        {
            int q0, r0, q1, r1;
            utils::divmod( q0, r0, c, n0 );
            utils::divmod( q1, r1, q0, n1 );
            const mesh::idx_t nd( r0, r1, q1 );
            for( int d = 0; d < 3; ++ d )
            {
                if( nd[ d ] >= index_t( n_cb[ d ] ) )
                    continue;
                const key_t k
                    = _key( r, entity_t::edge, nd, d );
                key_t k1 = k;
                ++ k1.i[ d ];
                //  The fine side is searched with periodic
                //  axes wrapped: a
                //  coarse block on a periodic seam names
                //  its fine halves by
                //  their images inside the domain.
                if( ! fine_side( canonical( k ) )
                    || ! fine_side( canonical( k1 ) ) )
                    continue;
                pair_t p;
                p.coarse   = k;
                p.fine[ 0 ] = k;
                p.fine[ 1 ] = k1;
                iface_.push_back( p );
            }
        }
    }
    std::sort( iface_.begin( ), iface_.end( ),
               [ ] ( const pair_t & a, const pair_t & b )
               { return a.coarse < b.coarse; } );
    //  Each coarse edge once,  and every fine key at most
    //  once:  a fine edge covered by two coarse edges would
    //  be a mesh that does not refine in 2:1.
    for( std::size_t i = 1; i < iface_.size( ); ++ i )
    {
        if( iface_[ i ].coarse == iface_[ i - 1 ].coarse )
        {
            throw std::runtime_error
                ( "edge_mg::multiblock::refine_t: a coarse"
                  " edge is on the interface twice" );
        }
        if
        ( iface_[ i ].fine[ 0 ]
          == iface_[ i - 1 ].fine[ 0 ] )
        {
            throw std::runtime_error
                ( "edge_mg::multiblock::refine_t: two "
                  "coarse"
                  " edges cover one fine edge" );
        }
    }
    return;
};

bool refine_t::fine_side( const key_t & k ) const
{
    //  The set is sorted,  so this is a binary search.
    return std::binary_search( fine_.begin( ),
                               fine_.end( ), k );
};

int refine_t::lvl_min( ) const
{
    return lvl_min_;
};

int refine_t::lvl_max( ) const
{
    return lvl_max_;
};

std::size_t refine_t::n_leaf( ) const
{
    return n_leaf_;
};

const index3_t & refine_t::n_cell( ) const
{
    return n_cell_;
};

const std::vector< refine_t::pair_t > &
refine_t::interface_edges( ) const
{
    return iface_;
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
