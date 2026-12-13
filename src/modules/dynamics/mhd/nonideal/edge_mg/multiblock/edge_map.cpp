#include "edge_map.h"

#include <stdexcept>
#include <string>

namespace mhd_ee::ni::edge_mg::multiblock
{

////////////////////////////////////////////////////////////
//  Construction and filling

edge_map_t::edge_map_t( )
    : state( ), lkey( ), lw( ), wt( ),
      blocks( ), key_v( ), key_all_v( ), closed( false )
{
    closed = false;
    return;
};

void edge_map_t::add_block_keys
( const std::vector< key_t > & key,
  const std::vector< int > & drop )
{
    if( closed )
    {
        throw std::logic_error
            ( "edge_mg::multiblock::edge_map_t: a"
              " block came after close( )" );
    }
    if( drop.size( ) != key.size( ) )
    {
        throw std::invalid_argument
            ( "edge_mg::multiblock::edge_map_t: the"
              " drop mask does not match the keys" );
    }
    lkey.emplace_back( key );
    lw.emplace_back( key.size( ), float_t( 1. ) );
    for( std::size_t e = 0; e < key.size( ); ++ e )
    {
        const int mine = drop[ e ] != 0 ? -1 : 1;
        const auto res = state.emplace( key[ e ], mine );
        if( ! res.second && res.first->second != mine )
        {
            throw std::logic_error
                ( "edge_mg::multiblock::edge_map_t: two"
                  " blocks disagree about one edge" );
        }
    }
    return;
};

bool edge_map_t::find_copy
( const std::size_t & b, const key_t & k, int & e ) const
{
    if( b >= lkey.size( ) )
        return false;
    for( std::size_t i = 0; i < lkey[ b ].size( ); ++ i )
        if( lkey[ b ][ i ] == k )
        {
            e = int( i );
            return true;
        }
    return false;
};

void edge_map_t::_put
( const std::size_t & b, const int & e, const float_t & w )
{
    const auto k = std::make_pair( b, e );
    const auto res = wt.emplace( k, w );
    if( ! res.second && res.first->second != w )
    {
        throw std::logic_error
            ( "edge_mg::multiblock::edge_map_t: a copy"
              " of two interfaces with two weights" );
    }
    return;
};

void edge_map_t::add_half
( const std::size_t & b, const int & e )
{
    if( closed )
    {
        throw std::logic_error
            ( "edge_mg::multiblock::edge_map_t: an"
              " interface came after close( )" );
    }
    _put( b, e, float_t( 0.5 ) );
    return;
};

void edge_map_t::add_interface
( const key_t & coarse, const key_t & half1,
  const std::size_t & b_c, const int & e_c,
  const std::size_t & b_f0, const int & e_f0,
  const std::size_t & b_f1, const int & e_f1 )
{
    if( closed )
    {
        throw std::logic_error
            ( "edge_mg::multiblock::edge_map_t: an"
              " interface came after close( )" );
    }
    //  the second half is a key of its own ( the first one
    //  coincides with the coarse edge ):  it names the
    //  coarse degree of freedom through the alias
    if( ! ( half1 == coarse ) )
    {
        const auto res = alias.emplace( half1, coarse );
        if
        ( ! res.second
          && ! ( res.first->second == coarse ) )
        {
            throw std::logic_error
                ( "edge_mg::multiblock::edge_map_t: a fine"
                  " half of two coarse edges" );
        }
    }
    _put( b_c,  e_c,  float_t( 1. ) );
    _put( b_f0, e_f0, float_t( 0.5 ) );
    _put( b_f1, e_f1, float_t( 0.5 ) );
    return;
};

void edge_map_t::add_block
( const global_topology_t & g, const cplx_t & c,
  const mesh::region_logic_t & reg,
  const std::vector< int > & drop )
{
    std::vector< key_t > key( std::size_t( c.n_edge ) );
    for( int e = 0; e < c.n_edge; ++ e )
    {
        int   a( 0 );
        mesh::idx_t nd( 0 );
        c.edge_key( e, a, nd );
        key[ std::size_t( e ) ] = g.canonical
            ( g.edge( reg, nd, a ) );
    }
    return add_block_keys( key, drop );
};

void edge_map_t::close( )
{
    if( closed )
    {
        return;
    }
    if( lkey.empty( ) )
    {
        throw std::runtime_error
            ( "edge_mg::multiblock::edge_map_t:"
              " no block came" );
    }
    //  the degrees of freedom in the order of their keys,
    //  then every edge in that order.  A fine half's key is
    //  aliased to the key of its coarse edge,  so the group
    //  carries one degree of freedom.
    key_v.clear( );
    key_all_v.clear( );
    std::map< key_t, int > number;
    std::map< key_t, int > number_all;
    for( const auto & p : state )
    {
        number_all.emplace( p.first,
                            int( number_all.size( ) ) );
        key_all_v.push_back( p.first );
    }
    const auto rep_of = [ & ]( const key_t & k )
    {
        const auto it = alias.find( k );
        return it == alias.end( ) ? k : it->second;
    };
    for( const auto & p : state )
    {
        if( p.second <= 0 )
            continue;
        const key_t rep = rep_of( p.first );
        //  a fine half is numbered through its coarse edge,
        //  which must be a degree of freedom of its own
        const int g = int( number.size( ) );
        if( number.emplace( rep, g ).second )
            key_v.push_back( rep );
    }
    std::size_t n_alias_lost = 0;
    for( const auto & p : alias )
        n_alias_lost += number.find( p.first )
            == number.end( )
                     && state.find( p.first )
                         == state.end( )
                      ? 1 : 0;
    if( n_alias_lost > 0 )
    {
        throw std::logic_error
            ( "edge_mg::multiblock::edge_map_t: a fine half"
              " names no edge of the map" );
    }
    blocks.assign( lkey.size( ), block_t( ) );
    for( std::size_t b = 0; b < lkey.size( ); ++ b )
    {
        const std::size_t n = lkey[ b ].size( );
        blocks[ b ].gid.assign( n, -1 );
        blocks[ b ].gid_all.assign( n, -1 );
        blocks[ b ].gid_grp.assign( n, -1 );
        blocks[ b ].w.assign( n, float_t( 1. ) );
        for( std::size_t e = 0; e < n; ++ e )
        {
            const key_t rk = rep_of( lkey[ b ][ e ] );
            const auto it = number.find( rk );
            if( it != number.end( ) )
                blocks[ b ].gid[ e ] = it->second;
            blocks[ b ].gid_all[ e ]
                = number_all.at( lkey[ b ][ e ] );
            blocks[ b ].gid_grp[ e ] = number_all.at( rk );
            const auto w = wt.find
                ( std::make_pair( b, int( e ) ) );
            if( w != wt.end( ) )
                blocks[ b ].w[ e ] = w->second;
        }
    }
    //  every declared interface copy must have landed on
    //  one
    //  degree of freedom with its group
    for( const auto & p : wt )
    {
        const std::size_t b = p.first.first;
        const int         e = p.first.second;
        if( b >= blocks.size( )
            || e < 0
        || std::size_t( e ) >= blocks[ b ].gid.size( ) )
        {
            throw std::logic_error
                ( "edge_mg::multiblock::edge_map_t: an"
                  " interface copy names no edge" );
        }
        if( blocks[ b ].gid[ std::size_t( e ) ] < 0 )
        {
            throw std::logic_error
                ( "edge_mg::multiblock::edge_map_t: an"
                  " interface copy is not a degree of"
                  " freedom" );
        }
    }
    closed = true;
    return;
};

////////////////////////////////////////////////////////////
//  Queries

std::size_t edge_map_t::n_dof( ) const
{
    return key_v.size( );
};

std::size_t edge_map_t::n_all( ) const
{
    return state.size( );
};

std::size_t edge_map_t::n_dropped( ) const
{
    std::size_t n( 0 );
    for( const auto & p : state )
        n += p.second < 0 ? 1 : 0;
    return n;
};

std::size_t edge_map_t::n_block( ) const
{
    return blocks.size( );
};

const edge_map_t::block_t &
edge_map_t::block( const std::size_t & b ) const
{
    return blocks.at( b );
};

const std::vector< key_t > & edge_map_t::keys( ) const
{
    return key_v;
};

std::vector< key_t >
edge_map_t::copies( const key_t & k ) const
{
    std::vector< key_t > out;
    out.push_back( k );
    return out;
};

float_t edge_map_t::weight
( const std::size_t & b, const int & e ) const
{
    if( b >= blocks.size( )
        || e < 0 || std::size_t( e )
            >= blocks[ b ].w.size( ) )
        throw std::out_of_range
            ( "edge_mg::multiblock::edge_map_t: no such"
              " copy" );
    return blocks[ b ].w[ std::size_t( e ) ];
};

const std::vector< key_t > & edge_map_t::keys_all( )
    const
{
    return key_all_v;
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
