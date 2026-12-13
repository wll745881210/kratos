#include "rank_plan.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "../kernels/ni_mg_kernels.h"

namespace mhd_ee::ni::edge_mg::multiblock
{

static_assert(
    std::is_same< float_t, type::float_t >::value,
    "float_t is the real type of the solver" );

//  A list of keys goes over the ranks as it is in memory.
static_assert( std::is_trivially_copyable< key_t >::value,
               "key_t travels by memcpy" );

namespace
{

//////////////////////////////////////////////////////////
//  The entries of a list,  to and from a message.

//  out[ j ] = v[ pos[ j ] ]
struct pick_at_t
{
    const int *            p_pos;
    const float_t *            p_v;
    float_t *                p_out;

    __device__ void apply( const int & j ) const
    {
        p_out[ j ] = p_v[ p_pos[ j ] ];
        return;
    };

    __host__ std::tuple< dim3, dim3, int >
    resource( const int & n_th_lim, const int & n ) const
    {
        const int m = n > 0 ? n : 1;
        const int t = std::min( n_th_lim, m );
        return std::make_tuple( dim3( ( m + t - 1 ) / t ),
                                dim3( t ), 0 );
    };
};

//  v[ pos[ j ] ] = in[ j ]
struct place_at_t
{
    const int *            p_pos;
    const float_t *             p_in;
    float_t *                    p_v;

    __device__ void apply( const int & j ) const
    {
        p_v[ p_pos[ j ] ] = p_in[ j ];
        return;
    };
};

//  v[ pos[ j ] ] += in[ j ]
struct add_at_t
{
    const int *            p_pos;
    const float_t *             p_in;
    float_t *                    p_v;

    __device__ void apply( const int & j ) const
    {
        p_v[ p_pos[ j ] ] += p_in[ j ];
        return;
    };
};

}                               // anonymous namespace

//////////////////////////////////////////////////////////
//  Construction and the spaces

constexpr int rank_plan_t::space_dof;
constexpr int rank_plan_t::space_all;
int rank_plan_t::n_plan = 0;

__host__ int rank_plan_t::_tag_base( )
{
    const int base = 0x3F000000
        | ( ( n_plan & 0xFFFF ) << 4 );
    ++ n_plan;
    return base;
};

rank_plan_t::rank_plan_t
( comm::base_t & com, const global_topology_t & topo )
    : p_com( & com ), p_topo( & topo ),
      my_rank( com.rank( ) ),
      n_rank( com.n_rank( ) ),
      tag_base( _tag_base( ) ), sp( n_space )
{
    p_dev     = nullptr;
    n_shared_ = 0;
    return;
};

void rank_plan_t::add_space
( const int & space, const std::vector< key_t > & key )
{
    if( space < 0 || space >= n_space )
    {
        throw std::invalid_argument
            ( "edge_mg::multiblock::rank_plan_t: no such"
              " space" );
    }
    space_t & s = sp[ std::size_t( space ) ];
    if( ! s.keys.empty( ) )
    {
        throw std::logic_error
            ( "edge_mg::multiblock::rank_plan_t: a space"
              " came twice" );
    }
    s.keys = key;
    const int n = int( key.size( ) );
    s.loc.assign( std::size_t( n ), -1 );
    s.owner.assign( std::size_t( n ), -1 );
    s.by_key.clear( );
    //  The owner of every entry;  this rank's own ones
    //  are counted.
    int n_own = 0;
    for( int g = 0; g < n; ++ g )
    {
        const int q = p_topo->owner( key[ std::size_t( g )
                                         ] ).rank;
        if( q != my_rank )
            s.owner[ std::size_t( g ) ] = q;
        else
            ++ n_own;
        s.by_key.emplace( key[ std::size_t( g ) ], g );
    }
    s.n_own = n_own;
    //  The place of every entry:  the owned ones first.
    int i_own = 0;
    int i_halo = n_own;
    for( int g = 0; g < n; ++ g )
    {
        int & l = s.loc[ std::size_t( g ) ];
        l = s.owner[ std::size_t( g ) ] < 0 ? i_own ++
                                           : i_halo ++;
    }
    return;
};

//////////////////////////////////////////////////////////
//  The lists

rank_plan_t::~rank_plan_t( )
{
    if( p_dev == nullptr )
        return;
    for( space_t & s : sp )
        for( partner_t & p : s.pt )
            for( list_t * l : { & p.theirs, & p.mine } )
            {
                if( l->p_pos != nullptr )
                    p_dev->free_device( l->p_pos );
                if( l->p_buf != nullptr )
                    p_dev->free_device( l->p_buf );
                l->p_pos = nullptr;
                l->p_buf = nullptr;
            }
    return;
};

void rank_plan_t::close( )
{
    n_shared_ = 0;
    //  Per rank:  the entries it owns and this rank
    //  holds,  by their keys;  and how many of each
    //  space the two sides share.
    std::vector< std::vector< key_t > > send[ n_space ];
    std::vector< std::vector< key_t > > recv[ n_space ];
    std::vector< int
        > n_to( std::size_t( n_rank ) * n_space,
                             0 );
    std::vector< int > n_from( std::size_t( n_rank )
                               * n_space, 0 );
    for( int a = 0; a < n_space; ++ a )
    {
        space_t & s = sp[ std::size_t( a ) ];
        s.pt.assign( std::size_t( n_rank ), partner_t( ) );
        send[ a ].assign( std::size_t( n_rank ),
                          std::vector< key_t >( ) );
        recv[ a ].assign( std::size_t( n_rank ),
                          std::vector< key_t >( ) );
        std::map< int, std::vector< std::pair< key_t,
                                               int > > >
            by_owner;
        for( int g = 0; g < int( s.keys.size( ) ); ++ g )
        {
            const int q = s.owner[ std::size_t( g ) ];
            if( q >= 0 )
                by_owner[ q ].emplace_back
                    ( s.keys[ std::size_t( g ) ], g );
        }
        //  The shared entries of two ranks are in the
        //  order of their keys on both:  a message lists
        //  the same entry at the same place on both
        //  sides.
        for( auto & [ q, list ] : by_owner )
        {
            std::sort( list.begin( ), list.end( ),
                [ ] ( const std::pair< key_t, int > & l,
                      const std::pair< key_t, int > & r )
                { return l.first < r.first; } );
            partner_t & p = s.pt[ std::size_t( q ) ];
            for( const auto & [ k, g ] : list )
            {
            send[ a ][ std::size_t( q ) ].push_back( k );
                p.theirs.pos.push_back
                    ( s.loc[ std::size_t( g ) ] );
            }
            n_to[ std::size_t( q ) * n_space
                  + std::size_t( a ) ]
                = int( list.size( ) );
        }
    }
    if( n_rank <= 1 )
        return;
    //  The counts,  then the keys.
    for( int q = 0; q < n_rank; ++ q )
    {
        if( q == my_rank )
            continue;
        p_com->irecv_h
            ( & n_from[ std::size_t( q ) * n_space ],
              n_space * sizeof( int ), q, tag_base );
        p_com->isend_h
            ( & n_to[ std::size_t( q ) * n_space ],
              n_space * sizeof( int ), q, tag_base );
    }
    p_com->wait_all_h( );
    for( int q = 0; q < n_rank; ++ q )
    {
        if( q == my_rank )
            continue;
        for( int a = 0; a < n_space; ++ a )
        {
            const int nf = n_from[ std::size_t( q )
                * n_space + std::size_t( a ) ];
            const int nt = n_to[ std::size_t( q )
                * n_space + std::size_t( a ) ];
            if( nf > 0 )
            {
                recv[ a ][ std::size_t( q ) ].resize(
                    std::size_t( nf ) );
                p_com->irecv_h
                ( recv[ a ][ std::size_t( q ) ].data( ),
                      std::size_t( nf ) * sizeof( key_t ),
                          q,
                      tag_base + 1 + a );
            }
            if( nt > 0 )
                p_com->isend_h
                ( send[ a ][ std::size_t( q ) ].data( ),
                      std::size_t( nt ) * sizeof( key_t ),
                          q,
                      tag_base + 1 + a );
        }
    }
    p_com->wait_all_h( );
    //  What the other ranks hold of this rank's entries.
    for( int q = 0; q < n_rank; ++ q )
    {
        if( q == my_rank )
            continue;
        for( int a = 0; a < n_space; ++ a )
        {
            space_t & s = sp[ std::size_t( a ) ];
            partner_t & p = s.pt[ std::size_t( q ) ];
            for( const key_t & k :
                      recv[ a ][ std::size_t( q ) ] )
            {
                const auto it = s.by_key.find( k );
                if( it == s.by_key.end( ) )
                {
                    //  The other rank keeps an edge every
                    //  block here drops,  or it holds one
                    //  this rank does not know.
                    throw std::logic_error
                    ( "edge_mg::multiblock::rank_plan_t:"
                          " two ranks disagree about one"
                          " edge,  or the blocks of a rank"
                          " do not tile the mesh with"
                          " theirs" );
                }
                if
            ( s.owner[ std::size_t( it->second ) ] >= 0 )
                {
                    throw std::logic_error
                    ( "edge_mg::multiblock::rank_plan_t:"
                          " the owner of an edge is not"
                          " unique" );
                }
                p.mine.pos.push_back
                    ( s.loc[ std::size_t( it->second ) ] );
                ++ n_shared_;
            }
        }
    }
    return;
};

//////////////////////////////////////////////////////////
//  Queries

int rank_plan_t::n_own( const int & space ) const
{
    return sp.at( std::size_t( space ) ).n_own;
};

int rank_plan_t::n_all( const int & space ) const
{
    return
        int( sp.at( std::size_t( space ) ).keys.size( ) );
};

int rank_plan_t::loc
( const int & space, const int & g ) const
{
    return sp.at( std::size_t( space ) ).loc.at(
        std::size_t( g ) );
};

int rank_plan_t::owner
( const int & space, const int & g ) const
{
    return sp.at( std::size_t( space ) ).owner.at(
        std::size_t( g ) );
};

std::size_t rank_plan_t::n_shared( ) const
{
    return n_shared_;
};

//////////////////////////////////////////////////////////
//  The exchanges

void rank_plan_t::update
( device::base_t & dev, float_t * p_v,
  const int & space ) const
{
    _exchange( dev, p_v, space, false );
    return;
};

void rank_plan_t::add
( device::base_t & dev, float_t * p_v,
  const int & space ) const
{
    _exchange( dev, p_v, space, true );
    return;
};

void rank_plan_t::_exchange
( device::base_t & dev, float_t * p_v, const int & space,
  const bool & is_add ) const
{
    p_dev = &dev;
    const space_t & s = sp.at( std::size_t( space ) );
    const int tag = tag_base + 4 + 2 * space
                  + ( is_add ? 1 : 0 );
    //  The receives are posted before the first send,  so
    //  no rank waits for a message another rank sends
    //  only after its own wait.
    for( int q = 0; q < n_rank; ++ q )
    {
        if( q == my_rank )
            continue;
        const partner_t & p = s.pt[ std::size_t( q ) ];
        //  this rank receives into the list it owns in
        //  an add,  and into the other one in an update
        const list_t & li = is_add ? p.mine : p.theirs;
        const list_t & se = is_add ? p.theirs : p.mine;
        const int n_i = int( li.pos.size( ) );
        const int n_s = int( se.pos.size( ) );
        if( n_i > 0 )
        {
            if( li.p_pos == nullptr )
            {
                li.p_buf = dev.malloc< float_t >( n_i,
                                                  false );
                li.p_pos = dev.malloc< int >( n_i, false );
                dev.cp( li.p_pos, li.pos.data( ),
                        li.pos.size( ) );
            }
            p_com->irecv_d( li.p_buf,
                            sizeof( float_t )
                            * std::size_t( n_i ),
                            q, tag, comm::strm );
        }
        if( n_s > 0 )
        {
            if( se.p_pos == nullptr )
            {
                se.p_buf = dev.malloc< float_t >( n_s,
                                                  false );
                se.p_pos = dev.malloc< int >( n_s, false );
                dev.cp( se.p_pos, se.pos.data( ),
                        se.pos.size( ) );
            }
            pick_at_t op;
            op.p_pos = se.p_pos;
            op.p_v   = p_v;
            op.p_out = se.p_buf;
            const auto [ n_bl, n_th, s_sh ]
                = op.resource( n_th_lim, n_s );
            dev.launch( real_k< pick_at_t >, n_bl, n_th,
                        s_sh, nullptr, op, n_s );
            p_com->isend_d( se.p_buf,
                            sizeof( float_t )
                            * std::size_t( n_s ),
                            q, tag, comm::strm );
        }
    }
    p_com->wait_all_d( );
    //  the entries that came
    for( int q = 0; q < n_rank; ++ q )
    {
        if( q == my_rank )
            continue;
        const partner_t & p = s.pt[ std::size_t( q ) ];
        const list_t & li = is_add ? p.mine : p.theirs;
        const int n_i = int( li.pos.size( ) );
        if( n_i <= 0 )
            continue;
        const int t = std::min( n_th_lim, n_i );
        const dim3 n_bl( ( n_i + t - 1 ) / t );
        const dim3 n_th( t );
        if( is_add )
        {
            add_at_t op;
            op.p_pos = li.p_pos;
            op.p_in  = li.p_buf;
            op.p_v   = p_v;
            dev.launch( real_k< add_at_t >, n_bl, n_th,
                        0, nullptr, op, n_i );
        }
        else
        {
            place_at_t op;
            op.p_pos = li.p_pos;
            op.p_in  = li.p_buf;
            op.p_v   = p_v;
            dev.launch( real_k< place_at_t >, n_bl, n_th,
                        0, nullptr, op, n_i );
        }
    }
    return;
};

//////////////////////////////////////////////////////////
//  The reductions

void rank_plan_t::sum
( device::base_t & dev, float_t * p_s ) const
{
    if( n_rank <= 1 )
        return;
    //  One scalar each way:  the reduction of the owned
    //  entries,  then the sum over the ranks.
    float_t h;
    dev.cp( h, * p_s );
    p_com->reduce_all( h, comm::sum );
    dev.cp( * p_s, h );
    return;
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
