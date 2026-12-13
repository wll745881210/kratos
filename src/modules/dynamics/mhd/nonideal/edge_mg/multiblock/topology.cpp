#include "topology.h"
#include "../../../../../../utilities/mapping/mapping.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>

namespace mhd_ee::ni::edge_mg::multiblock
{

//////////////////////////////////////////////////////////
//  key_t

bool key_t::operator == ( const key_t & r ) const
{
    return kind == r.kind && axis == r.axis && i == r.i;
};

bool key_t::operator < ( const key_t & r ) const
{
    if( kind != r.kind )
        return kind < r.kind;
    if( axis != r.axis )
        return axis < r.axis;
    return i < r.i;
};

//////////////////////////////////////////////////////////
//  Construction

global_topology_t::global_topology_t
( const mesh::tree_t & tree,
  const mesh::idx_t & n_cell_block )
    : p_tree( & tree ), n_cb( n_cell_block ),
      n_reg{ 1, 1, 1 }, n_glob{ 1, 1, 1 },
      n_leaf( 0 ), lvl( -1 )
{
    //  Masked nodes are refined away;  the effective ones
    //  are the leaves,  and they must all sit at one level.
    for( const auto & p : tree )
    {
        if( p.second.mask )
            continue;
        if( lvl < 0 )
            lvl = p.first.level;
        else if( p.first.level != lvl )
        {
            throw std::runtime_error
                ( "edge_mg::multiblock: the leaf blocks are"
                  " not at one level;  a same-level block"
                  " grid is required" );
        }
        ++ n_leaf;
    }
    if( lvl < 0 )
    {
        throw std::runtime_error
            ( "edge_mg::multiblock: the mesh tree has no"
              " leaf block" );
    }
    //  A level-l block grid has reg_max << l blocks per
    //  axis;  every one of them must be a leaf.
    std::size_t n_prod( 1 );
    for( int a = 0; a < 3; ++ a )
    {
        index_t nr( 1 );
        if( a < tree.n_dim )
        {
            nr = index_t( tree.reg_max[ a ] ) << lvl;
            if( nr < 1 || n_cb[ a ] < 1 )
            {
                throw std::runtime_error
                    ( "edge_mg::multiblock: empty block"
                      " grid axis" );
            }
        }
        n_reg[ a ]  = nr;
        n_glob[ a ] = nr * index_t( n_cb[ a ] );
        n_prod     *= std::size_t( nr );
    }
    if( n_prod != n_leaf )
    {
        throw std::runtime_error
            ( "edge_mg::multiblock: the leaf blocks do not"
              " tile the domain" );
    }
    return;
};

//////////////////////////////////////////////////////////
//  Mesh description

int global_topology_t::level( ) const
{
    return lvl;
};

int global_topology_t::n_dim( ) const
{
    return p_tree->n_dim;
};

std::size_t global_topology_t::n_blocks( ) const
{
    return n_leaf;
};

bool global_topology_t::periodic( const int & axis ) const
{
    return p_tree->periodic[ axis ];
};

const mesh::idx_t &
global_topology_t::n_cell_block( ) const
{
    return n_cb;
};

const index3_t & global_topology_t::n_region( ) const
{
    return n_reg;
};

const index3_t & global_topology_t::n_cell( ) const
{
    return n_glob;
};

//////////////////////////////////////////////////////////
//  Local-to-global keys

key_t global_topology_t::_from_local
( const entity_t & kind, const mesh::region_logic_t & reg,
  const mesh::idx_t & i, const int & axis ) const
{
    key_t k;
    k.kind = kind;
    k.axis = axis;
    for( int a = 0; a < 3; ++ a )
    {
        const index_t r = a < n_dim( )
                       ? index_t( reg[ a ] ) : 0;
        k.i[ a ] = r * index_t( n_cb[ a ] )
                 + index_t( i[ a ] );
    }
    return k;
};

key_t global_topology_t::cell
( const mesh::region_logic_t & reg,
  const mesh::idx_t & i ) const
{
    return _from_local( entity_t::cell, reg, i, -1 );
};

key_t global_topology_t::node
( const mesh::region_logic_t & reg,
  const mesh::idx_t & i ) const
{
    return _from_local( entity_t::node, reg, i, -1 );
};

key_t global_topology_t::edge
( const mesh::region_logic_t & reg, const mesh::idx_t & i,
  const int & axis ) const
{
    return _from_local( entity_t::edge, reg, i, axis );
};

key_t global_topology_t::face
( const mesh::region_logic_t & reg, const mesh::idx_t & i,
  const int & axis ) const
{
    return _from_local( entity_t::face, reg, i, axis );
};

//////////////////////////////////////////////////////////
//  Global-key operations

//  An entity spans the cells i - 1 and i along an axis
//  when it lies on the nodes there;  otherwise it lies in
//  cell i.
bool global_topology_t::_node_like
( const entity_t & kind, const int & axis,
  const int & a ) const
{
    bool res( false );
    switch( kind )
    {
    case entity_t::node:
        res = true;
        break;
    case entity_t::edge:
        res = ( a != axis );
        break;
    case entity_t::face:
        res = ( a == axis );
        break;
    default:
        break;
    }
    return res;
};

//  The inclusive upper bound of the entity on axis a.
index_t global_topology_t::_upper
( const entity_t & kind, const int & axis,
  const int & a ) const
{
    const int off = _node_like( kind, axis, a ) ? 0 : 1;
    return n_glob[ a ] - off;
};

key_t global_topology_t::canonical( key_t k ) const
{
    for( int a = 0; a < 3; ++ a )
    {
        if( ! periodic( a ) )
            continue;
        //  Both ranges have the period of the axis:  the
        //  node N of a periodic axis IS the node 0.
        const index_t n = n_glob[ a ];
        int dq, dr;
        utils::divmod( dq, dr, k.i[ a ], n );
        k.i[ a ] = dr < 0 ? dr + n : dr;
    }
    return k;
};

bool global_topology_t::valid( const key_t & k ) const
{
    bool res( true );
    switch( k.kind )
    {
    case entity_t::cell:
    case entity_t::node:
        res = ( k.axis == -1 );
        break;
    case entity_t::edge:
    case entity_t::face:
        res = ( k.axis >= 0 && k.axis < 3 );
        break;
    default:
        return false;
    }
    for( int a = 0; res && a < 3; ++ a )
    {
        const index_t up = _upper( k.kind, k.axis, a );
        const bool in = k.i[ a ] >= 0 && k.i[ a ] <= up;
        res = in;
    }
    return res;
};

void
global_topology_t::_require_valid( const key_t & k ) const
{
    if( ! valid( k ) )
    {
        throw std::out_of_range
            ( "edge_mg::multiblock: a key lies outside the"
              " global mesh" );
    }
    return;
};

owner_t global_topology_t::owner( const key_t & k0 ) const
{
    const key_t k = canonical( k0 );
    _require_valid( k );
    mesh::region_logic_t reg;
    reg.level = lvl;
    for( int a = 0; a < 3; ++ a )
    {
        index_t v( k.i[ a ] );
        if( _node_like( k.kind, k.axis, a ) )
            v = std::min( v, n_glob[ a ] - 1 );
        reg[ a ] = int( v / index_t( n_cb[ a ] ) );
    }
    if( ! p_tree->contains( reg )
        || p_tree->at( reg ).mask )
    {
        throw std::logic_error
            ( "edge_mg::multiblock: the owner of a key is"
              " not a leaf block" );
    }
    return owner_t{ reg, p_tree->at( reg ).rank };
};

unsigned
global_topology_t::boundary( const key_t & k0 ) const
{
    const key_t k = canonical( k0 );
    _require_valid( k );
    unsigned res( bnd_none );
    //  An entity lies ON a face of the domain only where
    //  it sits on the nodes:  inside a cell it runs
    //  parallel to the face,  however thin that cell is.
    for( int a = 0; a < 3; ++ a )
    {
        const bool on_nodes
            = _node_like( k.kind, k.axis, a );
        if( periodic( a ) || ! on_nodes )
            continue;
        if( k.i[ a ] == 0 )
            res |= 1u << ( 2 * a );
        if( k.i[ a ] == _upper( k.kind, k.axis, a ) )
            res |= 1u << ( 2 * a + 1 );
    }
    return res;
};

std::vector< key_t > global_topology_t::incident_cells
( const key_t & k0 ) const
{
    const key_t k = canonical( k0 );
    _require_valid( k );
    std::vector< index3_t > cands( 1 );
    for( int a = 0; a < 3; ++ a )
    {
        std::vector< index_t > opts;
        const index_t i( k.i[ a ] );
        const index_t n( n_glob[ a ] );
        const bool on_nodes
            = _node_like( k.kind, k.axis, a );
        if( on_nodes && periodic( a ) )
        {
            int dq, dr;
            utils::divmod( dq, dr, i + n - 1, n );
            opts = { dr, i };
        }
        else if( on_nodes )
        {
            if( i > 0 )
                opts.push_back( i - 1 );
            if( i < n )
                opts.push_back( i );
        }
        else
        {
            opts = { i };
        }
        std::vector< index3_t > next;
        for( const auto & c : cands )
            for( const auto & o : opts )
            {
                index3_t cc( c );
                cc[ a ] = o;
                next.push_back( cc );
            }
        cands.swap( next );
    }
    std::vector< key_t > res;
    std::set< key_t > seen;
    for( const auto & c : cands )
    {
        key_t kk{ entity_t::cell, c, -1 };
        kk = canonical( kk );
        if( seen.insert( kk ).second )
            res.push_back( kk );
    }
    return res;
};

std::size_t
global_topology_t::count( const entity_t & kind ) const
{
    const bool directed
        = kind == entity_t::edge || kind == entity_t::face;
    const int n_ax = directed ? 3 : 1;
    std::size_t total( 0 );
    for( int ax = 0; ax < n_ax; ++ ax )
    {
        const int axis( directed ? ax : -1 );
        std::size_t p( 1 );
        for( int a = 0; a < 3; ++ a )
        {
            std::size_t w{ std::size_t( n_glob[ a ] ) };
            const bool counted
                = _node_like( kind, axis, a )
                    && ! periodic( a );
            if( counted )
                ++ w;
            p *= w;
        }
        total += p;
    }
    return total;
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
