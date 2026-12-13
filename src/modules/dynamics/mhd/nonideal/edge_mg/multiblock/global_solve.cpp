#include "global_solve.h"

#include <algorithm>
#include <stdexcept>

#include "../edge_mg_dev_vec.h"
#include "../kernels/ni_mg_kernels.h"

namespace mhd_ee::ni::edge_mg::multiblock
{

namespace
{

////////////////////////////////////////////////////////////
//  The two directions of P.

//  x_b[ off + i ] = x[ cid[ i ] ]
struct gather_t
{
    const float_t *       p_x;
    const int *         p_cid;
    //  The weight of every copy:  1 on a same-level share,
    //  1/2 on a fine half of a 2:1 interface.  Null means
    //  all ones.
    const float_t *       p_w;
    float_t *           p_xb;
    int                   off;

    __device__ void apply( const int & i ) const
    {
        const float_t x = p_x[ p_cid[ i ] ];
        p_xb[ off + i ] = p_w == nullptr ? x : p_w[ i ] * x;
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

//  y[ g ] = sum over the copies ( b,  c ) of g of
//  src[ b ][ c ],
//  in the order the copies were stored.
struct sum_copies_t
{
    const int *            p_cp_ptr;
    const int *            p_cp_b;
    const int *            p_cp_c;
    //  The weight of every copy,  in the same order as the
    //  copy lists;  null means all ones.  The residual of a
    //  copy takes the same weight as its value, so P^T is
    //  P.
    const float_t *        p_cp_w;
    const float_t * const * p_src;
    float_t *                 p_y;

    __device__ void apply( const int & g ) const
    {
        float_t s( 0. );
        for( int k = p_cp_ptr[ g ]; k < p_cp_ptr[ g + 1 ];
             ++ k )
        {
            const float_t v
                = p_src[ p_cp_b[ k ] ][ p_cp_c[ k ] ];
            s += p_cp_w == nullptr ? v : p_cp_w[ k ] * v;
        }
        p_y[ g ] = s;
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

//  x_b[ off + gid[ i ] ] = e[ i ]:  a block's edge array
//  by the places of its edges among all the global
//  edges.  The vector is zeroed by the caller.
struct edge_pack_t
{
    const int *              p_gid;
    const float_t *              p_e;
    //  the factor of every local edge;  null means all ones
    const float_t *             p_s;
    float_t *                    p_x;
    int                          off;

    __device__ void apply( const int & i ) const
    {
        const int k = p_gid[ i ];
        if( k >= 0 )
        {
            p_x[ off + k ] = p_e[ i ]
                * ( p_s == nullptr
                        ? float_t( 1. ) : p_s[ i ] );
        }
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

//  out[ j ] = src[ idx[ j ] ]
struct pick_t
{
    const int *           p_idx;
    const float_t *           p_src;
    float_t *                 p_out;

    __device__ void apply( const int & j ) const
    {
        p_out[ j ] = p_src[ p_idx[ j ] ];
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

//  y = x / d,  and zero where d is zero
struct real_divz_t
{
    const float_t *       p_x;
    const float_t *       p_d;
    float_t *             p_y;

    __device__ void apply( const int & i ) const
    {
        const float_t d = p_d[ i ];
        p_y[ i ] = d > float_t( 0. ) ? p_x[ i ] / d
                                      : float_t( 0. );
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

//  The scalars of one PCG iteration ( the ops of the
//  matrix-free PCG,  edge_mg_mf.cpp ).
using mhd_ee::ni::edge_mg::cg_alpha_t;
using mhd_ee::ni::edge_mg::cg_b2s_t;
using mhd_ee::ni::edge_mg::cg_beta_t;
using mhd_ee::ni::edge_mg::cg_res_t;

}                               // anonymous namespace

//////////////////////////////////////////////////////////
//  Life cycle

global_solve_t::global_solve_t( )
{
    p_dev = nullptr;
    ready = false;
    n_dof_ = 0;
    n_cyc_[ 0 ] = 0;
    n_cyc_[ 1 ] = 0;
    pl = nullptr;
    cg[ 0 ] = nullptr;
    cg[ 1 ] = nullptr;
    fs[ 0 ] = nullptr;
    fs[ 1 ] = nullptr;
    n_red_ = 0;
    n_all = 0;
    dt = 0.;
    p_cp_ptr = nullptr;
    p_cp_b = nullptr;
    p_cp_c = nullptr;
    p_cp_w = nullptr;
    p_src = nullptr;
    p_xb = nullptr;
    p_yb = nullptr;
    p_zb = nullptr;
    p_x = nullptr;
    p_xe = nullptr;
    p_b = nullptr;
    p_r = nullptr;
    p_p = nullptr;
    p_ap = nullptr;
    p_z = nullptr;
    p_part = nullptr;
    n_eg = 0;
    p_ce_ptr = nullptr;
    p_ce_b = nullptr;
    p_ce_c = nullptr;
    p_ce_w = nullptr;
    p_em_xb = nullptr;
    p_em_yb = nullptr;
    p_em_zb = nullptr;
    p_em_acc = nullptr;
    p_em_n = nullptr;
    p_em_mean = nullptr;
    p_pick_i = nullptr;
    p_pick_a = nullptr;
    p_pick_b = nullptr;
    n_pick_cap = 0;
    p_sc_all = nullptr;
    for( int i = 0; i < 8; ++ i )
        p_sc[ i ] = nullptr;
    return;
};

global_solve_t::~global_solve_t( )
{
    if( ready && p_dev != nullptr )
        free( );
    return;
};

void global_solve_t::set_coarse( coarse_grid_t * cg_,
                                 coarse_grid_t * cg_m1,
                                 face_sync_t * fs_,
                                 face_sync_t * fs_m1 )
{
    cg[ 0 ] = cg_;
    cg[ 1 ] = cg_m1;
    fs[ 0 ] = fs_;
    fs[ 1 ] = fs_m1;
    return;
};

void global_solve_t::free( )
{
    cg[ 0 ] = nullptr;
    cg[ 1 ] = nullptr;
    fs[ 0 ] = nullptr;
    fs[ 1 ] = nullptr;
    if( ! ready )
        return;
    if( p_sc_all != nullptr )
        p_dev->free_device( p_sc_all );
    p_sc_all = nullptr;
    for( int i = 0; i < 8; ++ i )
        p_sc[ i ] = nullptr;
    for( int * p : p_cid )
        if( p != nullptr )
            p_dev->free_device( p );
    p_cid.clear( );
    for( int * p : p_gida )
        if( p != nullptr )
            p_dev->free_device( p );
    p_gida.clear( );
    for( int * p : p_gidg )
        if( p != nullptr )
            p_dev->free_device( p );
    p_gidg.clear( );
    for( float_t * p : p_em_s )
        if( p != nullptr )
            p_dev->free_device( p );
    p_em_s.clear( );
    for( void * p : { static_cast< void * >( p_cp_w ),
                      static_cast< void * >( p_ce_w ),
                      static_cast< void * >( p_cp_ptr ),
                      static_cast< void * >( p_cp_b ),
                      static_cast< void * >( p_cp_c ),
                      static_cast< void * >( p_ce_ptr ),
                      static_cast< void * >( p_ce_b ),
                      static_cast< void * >( p_ce_c ),
                      static_cast< void * >( p_src ),
                      static_cast< void * >( p_xb ),
                      static_cast< void * >( p_yb ),
                      static_cast< void * >( p_zb ),
                      static_cast< void * >( p_x ),
                      static_cast< void * >( p_xe ),
                      static_cast< void * >( p_b ),
                      static_cast< void * >( p_r ),
                      static_cast< void * >( p_p ),
                      static_cast< void * >( p_ap ),
                      static_cast< void * >( p_z ),
                      static_cast< void * >( p_part ),
                      static_cast< void * >( p_em_xb ),
                      static_cast< void * >( p_em_yb ),
                      static_cast< void * >( p_em_zb ),
                      static_cast< void * >( p_em_acc ),
                      static_cast< void * >( p_em_n ),
                      static_cast< void * >( p_em_mean ),
                      static_cast< void * >( p_pick_i ),
                      static_cast< void * >( p_pick_a ),
                      static_cast< void * >( p_pick_b ) } )
        if( p != nullptr )
            p_dev->free_device( p );
    p_cp_ptr  = nullptr;
    p_cp_b    = nullptr;
    p_cp_c    = nullptr;
    p_cp_w    = nullptr;
    p_ce_w    = nullptr;
    for( float_t * p : p_cw )
        if( p != nullptr )
            p_dev->free_device( p );
    p_cw.clear( );
    for( float_t * p : p_wall )
        if( p != nullptr )
            p_dev->free_device( p );
    p_wall.clear( );
    p_ce_ptr  = nullptr;
    p_ce_b    = nullptr;
    p_ce_c    = nullptr;
    p_src     = nullptr;
    p_xb      = nullptr;
    p_yb      = nullptr;
    p_zb      = nullptr;
    p_x       = nullptr;
    p_xe      = nullptr;
    p_b       = nullptr;
    p_r       = nullptr;
    p_p       = nullptr;
    p_ap      = nullptr;
    p_z       = nullptr;
    p_part    = nullptr;
    p_em_xb   = nullptr;
    p_em_yb   = nullptr;
    p_em_zb   = nullptr;
    p_em_acc  = nullptr;
    p_em_n    = nullptr;
    p_em_mean = nullptr;
    n_eg      = 0;
    off_e.clear( );
    h_gida.clear( );
    h_gidg.clear( );
    p_pick_i = nullptr;
    p_pick_a = nullptr;
    p_pick_b = nullptr;
    n_pick_cap = 0;
    h_cid.clear( );
    pl        = nullptr;
    n_red_    = 0;
    ready    = false;
    return;
};

void global_solve_t::build
( device::base_t & dev, const edge_map_t & map,
  const std::vector< block_t > & blk_, rank_plan_t * plan )
{
    if( ready )
        free( );
    p_dev = & dev;
    if( blk_.size( ) != map.n_block( ) )
    {
        throw std::invalid_argument
            ( "edge_mg::multiblock::global_solve_t: one"
              " block per block of the edge map" );
    }
    n_dof_ = int( map.n_dof( ) );
    blk    = blk_;
    //  The place of an entry of a space in the vectors:
    //  the one the edge map gives it,  or the one of this
    //  rank  ( its own entries first ).
    pl = plan;
    if( pl != nullptr )
    {
        pl->add_space( rank_plan_t::space_dof,
                       map.keys( ) );
        pl->add_space( rank_plan_t::space_all,
                       map.keys_all( ) );
    }
    n_red_ = pl != nullptr
        ? pl->n_own( rank_plan_t::space_dof )
                           : n_dof_;
    const auto L = [ this ]
        ( const int & space, const int & g )
    {
        return pl != nullptr ? pl->loc( space, g ) : g;
    };
    for( const block_t & b : blk )
        if( b.mf_m1 != nullptr
            && ( b.mf_m1->lv[ 0 ].n_compact
                 != b.mf->lv[ 0 ].n_compact ) )
            throw std::invalid_argument
                ( "edge_mg::multiblock::global_solve_t:"
                  " the M1 hierarchy of a block does not"
                  " number the edges like the hierarchy of"
                  " its step" );
    off.assign( blk.size( ) + 1, 0 );
    n_all = 0;
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        off[ b ] = n_all;
        n_all += blk[ b ].mf->lv[ 0 ].n_compact;
    }
    off.back( ) = n_all;
    //  The copies,  a CSR over the global edges:  within
    //  an edge,  the order of the blocks and of their
    //  compact unknowns.
    std::vector< int > cp_b, cp_c;
    std::vector< float_t > cp_w;
    std::vector< int > cnt( std::size_t( n_dof_ ) + 1, 0 );
    auto visit = [ & ] ( auto && f )
    {
        for( std::size_t b = 0; b < blk.size( ); ++ b )
        {
            const std::vector< int > & comp
                = * blk[ b ].comp;
            for( std::size_t e = 0; e < comp.size( );
                 ++ e )
            {
                if( comp[ e ] < 0 )
                    continue;
                const int g
                    = map.block( b ).gid[ e ];
                if( g < 0 )
                    continue;
                f( int( b ), comp[ e ], L( 0, g ),
                   map.block( b ).w[ e ] );
            }
        }
        return;
    };
    visit( [ & ]( const int &, const int &, const int & g,
                   const float_t & )
           { ++ cnt[ std::size_t( g ) + 1 ]; return; } );
    for( int g = 0; g < n_dof_; ++ g )
        cnt[ std::size_t( g ) + 1 ]
            += cnt[ std::size_t( g ) ];
    cp_b.resize( cnt.back( ) );
    cp_c.resize( cnt.back( ) );
    cp_w.resize( cnt.back( ) );
    {
        //  the cursor of each edge over its slots
        std::vector< int > fill( cnt.begin( ),
                                 cnt.end( ) - 1 );
        visit( [ & ]( const int & b, const int & c,
                      const int & g, const float_t & w )
               {
                   int & f = fill[ std::size_t( g ) ];
                   const std::size_t q = std::size_t( f );
                   ++ f;
                   cp_b[ q ] = b;
                   cp_c[ q ] = c;
                   cp_w[ q ] = w;
                   return;
               } );
    }
    //  the compact table of each block
    p_cid.assign( blk.size( ), nullptr );
    //  a rebuild after a free starts the weight tables
    //  over:
    //  the old pointers are gone
    p_cw.clear( );
    h_cid.clear( );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        const int n = blk[ b ].mf->lv[ 0 ].n_compact;
        std::vector< int > cid( std::size_t( n ), -1 );
        const std::vector< int > & comp = * blk[ b ].comp;
        for( std::size_t e = 0; e < comp.size( ); ++ e )
        {
            if( comp[ e ] < 0 )
                continue;
            const int g = map.block( b ).gid[ e ];
            if( g < 0 )
                continue;
            cid[ std::size_t( comp[ e ] ) ]
                = L( 0, g );
        }
        for( int c = 0; c < n; ++ c )
            if( cid[ std::size_t( c ) ] < 0 )
                throw std::logic_error
                    ( "edge_mg::multiblock::global_solve_t:"
                      " a compact unknown of a block is no"
                      " edge of the map" );
        p_cid[ b ] = dev.malloc< int >( n, false );
        dev.cp( p_cid[ b ], cid.data( ), cid.size( ) );
        h_cid.push_back( cid );
        std::vector< float_t > cw( std::size_t( n ),
                                   float_t( 1. ) );
        for( std::size_t e = 0; e < comp.size( ); ++ e )
            if( comp[ e ] >= 0 )
                cw[ std::size_t( comp[ e ] ) ]
                    = map.block( b ).w[ e ];
        float_t * p = dev.malloc< float_t >( n, false );
        dev.cp( p, cw.data( ), cw.size( ) );
        p_cw.push_back( p );
    }
    p_cp_ptr = dev.malloc< int >( n_dof_ + 1, false );
    p_cp_b   = dev.malloc< int >( int( cp_b.size( ) ),
                                  false );
    p_cp_c   = dev.malloc< int >( int( cp_c.size( ) ),
                                  false );
    dev.cp( p_cp_ptr, cnt.data( ), cnt.size( ) );
    dev.cp( p_cp_b, cp_b.data( ), cp_b.size( ) );
    dev.cp( p_cp_c, cp_c.data( ), cp_c.size( ) );
    p_cp_w = dev.malloc< float_t >( int( cp_w.size( ) ),
                                    false );
    dev.cp( p_cp_w, cp_w.data( ), cp_w.size( ) );
    p_src = dev.malloc< const float_t * >(
        int( blk.size( ) ), false );
    p_xb  = dev.malloc< float_t >( n_all, false );
    p_yb  = dev.malloc< float_t >( n_all, false );
    p_zb  = dev.malloc< float_t >( n_all, false );
    p_part = dev.malloc< float_t >( vec.n_blk, false );
    _alloc( n_dof_ );
    //  The places among all the global edges:  the table
    //  of each block,  and the copies as a CSR over them
    //  that names a copy by its block and the edge's
    //  place in the block's buffer.
    n_eg = int( map.n_all( ) );
    off_e.assign( blk.size( ) + 1, 0 );
    std::vector< int > ce_b, ce_c;
    std::vector< float_t > ce_w;
    std::vector< int > cnt_e( std::size_t( n_eg ) + 1, 0 );
    h_gida.clear( );
    h_gidg.clear( );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        off_e[ b ] = int( b ) * n_eg;
        h_gida.push_back( map.block( b ).gid_all );
        h_gidg.push_back( map.block( b ).gid_grp );
        for( const int & g : h_gidg.back( ) )
            if( g >= 0 )
                ++ cnt_e[ std::size_t( L( 1, g ) ) + 1 ];
    }
    off_e.back( ) = int( blk.size( ) ) * n_eg;
    for( int g = 0; g < n_eg; ++ g )
        cnt_e[ std::size_t( g ) + 1 ]
            += cnt_e[ std::size_t( g ) ];
    ce_b.resize( cnt_e.back( ) );
    ce_c.resize( cnt_e.back( ) );
    ce_w.resize( cnt_e.back( ) );
    {
        std::vector< int > fill( cnt_e.begin( ),
                                 cnt_e.end( ) - 1 );
        for( std::size_t b = 0; b < blk.size( ); ++ b )
            for( std::size_t e = 0;
                 e < h_gida[ b ].size( ); ++ e )
            {
                const int g = h_gida[ b ][ e ];
                const int t = h_gidg[ b ][ e ];
                if( g < 0 || t < 0 )
                    continue;
                const int l = L( 1, t );
                int & f = fill[ std::size_t( l ) ];
                const std::size_t q = std::size_t( f );
                ++ f;
                ce_b[ q ] = int( b );
                //  the edge's place in the block's buffer
                ce_c[ q ] = L( 1, g );
                //  every copy of the group weighs the same:
                //  a fine half brings a sum over the coarse
                //  length  ( p_em_s ),  and its cells count
                //  like the coarse ones
                ce_w[ q ] = float_t( 1. );
            }
    }
    p_gida.assign( blk.size( ), nullptr );
    p_gidg.assign( blk.size( ), nullptr );
    p_wall.assign( blk.size( ), nullptr );
    p_em_s.assign( blk.size( ), nullptr );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        const int n = int( h_gida[ b ].size( ) );
        if( n <= 0 )
            continue;
        std::vector< int > l, t;
        l.resize( std::size_t( n ) );
        t.resize( std::size_t( n ) );
        std::vector< float_t > w( std::size_t( n ),
                                  float_t( 1. ) );
        std::vector< float_t > s( std::size_t( n ),
                                  float_t( 1. ) );
        for( int e = 0; e < n; ++ e )
        {
            const int g = h_gida[ b ][ std::size_t( e ) ];
            const int u = h_gidg[ b ][ std::size_t( e ) ];
            l[ std::size_t( e ) ] = g >= 0 ? L( 1, g ) : g;
            t[ std::size_t( e ) ] = u >= 0 ? L( 1, u ) : u;
            const float_t wb = map.block( b ).w[ e ];
            w[ std::size_t( e ) ] = wb;
            //  a fine half sums over twice its length
            s[ std::size_t( e ) ]
                = wb > float_t( 0. ) && wb < float_t( 1. )
                      ? float_t( 1. ) / wb
                      : float_t( 1. );
        }
        p_gida[ b ] = dev.malloc< int >( n, false );
        dev.cp( p_gida[ b ], l.data( ), l.size( ) );
        p_gidg[ b ] = dev.malloc< int >( n, false );
        dev.cp( p_gidg[ b ], t.data( ), t.size( ) );
        p_wall[ b ] = dev.malloc< float_t >( n, false );
        dev.cp( p_wall[ b ], w.data( ), w.size( ) );
        p_em_s[ b ] = dev.malloc< float_t >( n, false );
        dev.cp( p_em_s[ b ], s.data( ), s.size( ) );
    }
    p_ce_ptr = dev.malloc< int >( n_eg + 1, false );
    p_ce_b   = dev.malloc< int >( int( ce_b.size( ) ),
                                  false );
    p_ce_c   = dev.malloc< int >( int( ce_c.size( ) ),
                                  false );
    dev.cp( p_ce_ptr, cnt_e.data( ), cnt_e.size( ) );
    dev.cp( p_ce_b, ce_b.data( ), ce_b.size( ) );
    dev.cp( p_ce_c, ce_c.data( ), ce_c.size( ) );
    p_ce_w = dev.malloc< float_t >( int( ce_w.size( ) ),
                                    false );
    dev.cp( p_ce_w, ce_w.data( ), ce_w.size( ) );
    p_em_xb = dev.malloc< float_t >( off_e.back( ),
                                     false );
    p_em_yb = dev.malloc< float_t >( off_e.back( ),
                                     false );
    p_em_zb = dev.malloc< float_t >( off_e.back( ),
                                     false );
    p_em_acc  = dev.malloc< float_t >( n_eg, false );
    p_em_n    = dev.malloc< float_t >( n_eg, false );
    p_em_mean = dev.malloc< float_t >( n_eg, false );
    //  the lists of the shared entries,  with the ranks
    //  that own them or hold them
    if( pl != nullptr )
        pl->close( );
    ready = true;
    return;
};

void global_solve_t::_alloc( const int & n )
{
    p_x  = p_dev->malloc< float_t >( n, false );
    p_xe = p_dev->malloc< float_t >( n, false );
    p_b  = p_dev->malloc< float_t >( n, false );
    p_r  = p_dev->malloc< float_t >( n, false );
    p_p  = p_dev->malloc< float_t >( n, false );
    p_ap = p_dev->malloc< float_t >( n, false );
    p_z  = p_dev->malloc< float_t >( n, false );
    //  one allocation:  the iteration reads all eight at
    //  once
    p_sc_all = p_dev->malloc< float_t >( 8, false );
    for( int i = 0; i < 8; ++ i )
        p_sc[ i ] = p_sc_all + i;
    return;
};

//////////////////////////////////////////////////////////
//  The two directions of P

mf_t & global_solve_t::_mf
( const std::size_t & b, const int & k ) const
{
    if( k == 1 && blk[ b ].mf_m1 == nullptr )
        throw std::logic_error
            ( "edge_mg::multiblock::global_solve_t: a"
              " block has no hierarchy for the constitutive"
              " EMF" );
    return k == 1 ? * blk[ b ].mf_m1 : * blk[ b ].mf;
};

void global_solve_t::_gather
( const float_t * p_x_, float_t * p_xb_,
  const int & k ) const
{
    //  The entries another rank owns hold what the blocks
    //  here summed last;  the blocks read the owner's.
    if( pl != nullptr )
        pl->update
            ( * p_dev, const_cast< float_t * >( p_x_ ),
                    rank_plan_t::space_dof );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        const int n = _mf( b, k ).lv[ 0 ].n_compact;
        if( n <= 0 )
            continue;
        gather_t op;
        op.p_x   = p_x_;
        op.p_cid = p_cid[ b ];
        op.p_w   = p_cw[ b ];
        op.p_xb  = p_xb_;
        op.off   = off[ b ];
        const auto [ n_bl, n_th, s_sh ]
            = op.resource( vec.n_th_lim, n );
        p_dev->launch( real_k< gather_t >, n_bl, n_th, s_sh,
                       nullptr, op, n );
    }
    return;
};

//  The same two over every edge.  A block's packed buffer
//  is indexed by the places of its edges,  its gathered
//  one by its local edges.
void global_solve_t::_gather_e
( const float_t * p_x_, float_t * p_xb_ ) const
{
    if( pl != nullptr )
        pl->update
            ( * p_dev, const_cast< float_t * >( p_x_ ),
                    rank_plan_t::space_all );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        const int n = int( h_gidg[ b ].size( ) );
        if( n <= 0 || p_gidg[ b ] == nullptr )
            continue;
        gather_t op;
        op.p_x   = p_x_;
        op.p_cid = p_gidg[ b ];
        op.p_w   = p_wall[ b ];
        op.p_xb  = p_xb_;
        op.off   = off_e[ b ];
        const auto [ n_bl, n_th, s_sh ]
            = op.resource( vec.n_th_lim, n );
        p_dev->launch( real_k< gather_t >, n_bl, n_th,
                       s_sh, nullptr, op, n );
    }
    return;
};

void global_solve_t::_sum_e
( const float_t * const * p_src_, float_t * p_y ) const
{
    if( n_eg <= 0 )
        return;
    sum_copies_t op;
    op.p_cp_ptr = p_ce_ptr;
    op.p_cp_b   = p_ce_b;
    op.p_cp_c   = p_ce_c;
    op.p_cp_w   = p_ce_w;
    op.p_src    = p_src_;
    op.p_y      = p_y;
    const auto [ n_bl, n_th, s_sh ]
        = op.resource( vec.n_th_lim, n_eg );
    p_dev->launch( real_k< sum_copies_t >, n_bl, n_th,
                   s_sh, nullptr, op, n_eg );
    //  the partial sums of the ranks that hold the entry
    if( pl != nullptr )
        pl->add( * p_dev, p_y, rank_plan_t::space_all );
    return;
};

void global_solve_t::_sum
( const float_t * const * p_src_, float_t * p_y ) const
{
    if( n_dof_ <= 0 )
        return;
    sum_copies_t op;
    op.p_cp_ptr = p_cp_ptr;
    op.p_cp_b   = p_cp_b;
    op.p_cp_c   = p_cp_c;
    op.p_cp_w   = p_cp_w;
    op.p_src    = p_src_;
    op.p_y      = p_y;
    const auto [ n_bl, n_th, s_sh ]
        = op.resource( vec.n_th_lim, n_dof_ );
    p_dev->launch( real_k< sum_copies_t >, n_bl, n_th, s_sh,
                   nullptr, op, n_dof_ );
    if( pl != nullptr )
        pl->add( * p_dev, p_y, rank_plan_t::space_dof );
    return;
};

//////////////////////////////////////////////////////////
//  Write-back mode 0:  the strong EMF over the blocks.
//  It is averaged over every edge of the grid,  those no
//  block keeps as an unknown included:  a wall-tangent
//  edge under an edge boundary condition lies on block
//  faces as well,  and the cells around it are in two
//  blocks.

void global_solve_t::emf0_average
( device::base_t & dev,
  const std::vector< float_t * > & p_acc_b,
  const std::vector< float_t * > & p_n_b )
{
    if( ! ready || p_dev != & dev )
    {
        throw std::logic_error
            ( "edge_mg::multiblock::global_solve_t:"
              " emf0_average before build,  or on another"
              " device" );
    }
    if( p_acc_b.size( ) != blk.size( )
     || p_n_b.size( ) != blk.size( ) )
    {
        throw std::invalid_argument
            ( "edge_mg::multiblock::global_solve_t: one"
              " partial sum and one cell count per block" );
    }
    p_dev->f_mset( p_em_xb, 0,
                   sizeof( float_t )
                   * std::size_t( off_e.back( ) ),
                   nullptr );
    p_dev->f_mset( p_em_yb, 0,
                   sizeof( float_t )
                   * std::size_t( off_e.back( ) ),
                   nullptr );
    std::vector< const float_t * > a( blk.size( ) );
    std::vector< const float_t * > n( blk.size( ) );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        const int ne = int( h_gida[ b ].size( ) );
        if( ne > 0 )
        {
            edge_pack_t op;
            op.p_gid = p_gida[ b ];
            op.p_e   = p_acc_b[ b ];
            op.p_x   = p_em_xb;
            op.p_s   = p_em_s[ b ];
            op.off   = off_e[ b ];
            const auto [ n_bl, n_th, s_sh ]
                = op.resource( vec.n_th_lim, ne );
            p_dev->launch( real_k< edge_pack_t >,
                           n_bl, n_th, s_sh, nullptr, op,
                           ne );
            op.p_e = p_n_b[ b ];
            op.p_x = p_em_yb;
            op.p_s = nullptr;
            p_dev->launch( real_k< edge_pack_t >,
                           n_bl, n_th, s_sh, nullptr, op,
                           ne );
        }
        a[ b ] = p_em_xb + off_e[ b ];
        n[ b ] = p_em_yb + off_e[ b ];
    }
    //  the copies of an edge:  their sums,  their number
    p_dev->cp( p_src, a.data( ), blk.size( ) );
    _sum_e( p_src, p_em_acc );
    p_dev->cp( p_src, n.data( ), blk.size( ) );
    _sum_e( p_src, p_em_n );
    {
        real_divz_t op;
        op.p_x = p_em_acc;
        op.p_d = p_em_n;
        op.p_y = p_em_mean;
        const auto [ n_bl, n_th, s_sh ]
            = op.resource( vec.n_th_lim, n_eg );
        p_dev->launch( real_k< real_divz_t >, n_bl, n_th,
                       s_sh, nullptr, op, n_eg );
    }
    //  the mean into the blocks' edge buffers
    _gather_e( p_em_mean, p_em_zb );
    return;
};

//  The mean of block b's local edge e is emf0( b )[ e ]:
//  the buffers are indexed by the local edge.
const float_t * global_solve_t::emf0
( const std::size_t & b ) const
{
    return p_em_zb + off_e.at( b );
};

int global_solve_t::cid
( const std::size_t & b, const int & c ) const
{
    return h_cid.at( b ).at( std::size_t( c ) );
};

int global_solve_t::cid_all
( const std::size_t & b, const int & e ) const
{
    return h_gidg.at( b ).at( std::size_t( e ) );
};

//  The entries `g` of a device vector to the host, through
//  a
//  device buffer that grows with the request.
void global_solve_t::_pick
( device::base_t & dev, const float_t * p_src,
  const int & space, const std::vector< int > & g,
  float_t * p_out, int & cap, float_t * & p_buf )
{
    const int n = int( g.size( ) );
    if( n <= 0 )
    {
        return;
    }
    //  the places of the entries in the vector
    std::vector< int > l( g.size( ) );
    for( std::size_t i = 0; i < g.size( ); ++ i )
        l[ i ] = pl != nullptr
                     ? pl->loc( space, g[ i ] ) : g[ i ];
    if( cap < n )
    {
        if( p_pick_i != nullptr )
            dev.free_device( p_pick_i );
        if( p_pick_a != nullptr )
            dev.free_device( p_pick_a );
        if( p_pick_b != nullptr )
            dev.free_device( p_pick_b );
        p_pick_i = dev.malloc< int >( n, false );
        cap      = n;
    }
    //  the two output buffers grow together,  and are
    //  allocated on their first use
    if( p_buf == nullptr )
        p_buf = dev.malloc< float_t >( cap, false );
    dev.cp( p_pick_i, l.data( ), l.size( ) );
    pick_t op;
    op.p_idx  = p_pick_i;
    op.p_src  = p_src;
    op.p_out  = p_buf;
    const auto [ n_bl, n_th, s_sh ]
        = op.resource( vec.n_th_lim, n );
    dev.launch( real_k< pick_t >, n_bl, n_th, s_sh, nullptr,
                op, n );
    dev.cp( p_out, p_buf, g.size( ) );
    return;
};

void global_solve_t::emf0_pick
( device::base_t & dev, const std::vector< int > & g,
  std::vector< float_t > & acc, std::vector< float_t > & n )
{
    acc.resize( g.size( ) );
    n.resize( g.size( ) );
    _pick( dev, p_em_acc, rank_plan_t::space_all, g,
           acc.data( ), n_pick_cap, p_pick_a );
    _pick( dev, p_em_n, rank_plan_t::space_all, g,
           n.data( ), n_pick_cap, p_pick_b );
    return;
};

void global_solve_t::emf1_pick
( device::base_t & dev, const std::vector< int > & g,
  std::vector< float_t > & e )
{
    e.assign( g.size( ), float_t( 0. ) );
    _pick( dev, p_xe, rank_plan_t::space_dof, g,
           e.data( ), n_pick_cap, p_pick_a );
    return;
};

//////////////////////////////////////////////////////////
//  The operator and the preconditioner

void global_solve_t::apply
( const float_t * p_x_, float_t * p_y_ ) const
{
    if( ! ready )
        throw std::logic_error
            ( "edge_mg::multiblock::global_solve_t: apply"
              " before build" );
    _apply( p_x_, p_y_, 0 );
    return;
};

void global_solve_t::_apply
( const float_t * p_x_, float_t * p_y_,
  const int & k ) const
{
    _gather( p_x_, p_xb, k );
    //  the blocks' applies accumulate into their buffers;
    //  the constitutive EMF is the mass matrix alone
    const float_t dt_k = k == 0 ? dt : float_t( 0. );
    p_dev->f_mset( p_yb, 0,
                   sizeof( float_t ) * size_t( n_all ),
                   nullptr );
    std::vector< const float_t * > h( blk.size( ),
                                        nullptr );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        mf_t & m = _mf( b, k );
        const int n = m.lv[ 0 ].n_compact;
        if( n <= 0 )
            continue;
        m.apply_dt( 0, p_xb + off[ b ], p_yb + off[ b ],
                    dt_k );
        h[ b ] = p_yb + off[ b ];
    }
    p_dev->cp( p_src, h.data( ), h.size( ) );
    _sum( p_src, p_y_ );
    return;
};

const float_t * global_solve_t::_pre
( const float_t * p_r_, const int & k )
{
    _gather( p_r_, p_yb, k );
    std::vector< const float_t * > h( blk.size( ),
                                        nullptr );
    if( cg[ size_t( k ) ] == nullptr )
    {
        for( std::size_t b = 0; b < blk.size( ); ++ b )
        {
            mf_t & m = _mf( b, k );
            const int n = m.lv[ 0 ].n_compact;
            h[ b ] = p_zb + off[ b ];
            if( n <= 0 )
                continue;
            const float_t * w = m.cycle_apply
                ( 0, p_yb + off[ b ] );
            vec.copy( * p_dev, w, p_zb + off[ b ], n );
        }
    }
    else
    {
        //  One V-cycle over the mesh.  Its coarsest solve
        //  is the grid's;  below it every sweep runs over
        //  every block before any block moves on,  so the
        //  residual a sweep smooths with is the mesh's
        //  ( face_sync_t ).
        const std::size_t s = size_t( k );
        int ns = 0, top = 0;
        ++ n_cyc_[ s ];
        for( std::size_t b = 0; b < blk.size( ); ++ b )
        {
            mf_t & m = _mf( b, k );
            h[ b ] = p_zb + off[ b ];
            if( m.lv[ 0 ].n_compact <= 0 )
                continue;
            //  as many sweeps on a side of a level as the
            //  V-cycle of a block alone has
            ns = std::max( ns, m.n_smooth );
            top = m.n_lvl - 1;
            m.cycle_start( 0, p_yb + off[ b ] );
        }
        auto live = [ & ] ( const std::size_t & b )
        { return _mf( b, k ).lv[ 0 ].n_compact > 0; };
        //  down:  the sweeps of a level,  its residual,
        //  and the hand-over to the level below
        for( int l = 0; l <= top; ++ l )
        {
            for( int w = 0; w < ns; ++ w )
            {
                for( std::size_t b = 0;
                    b < blk.size( ); ++ b)
                    if( live( b ) )
                        _mf( b, k ).cycle_resid( l );
                fs[ s ]->sum_residuals( l );
                for( std::size_t b = 0;
                    b < blk.size( ); ++ b)
                    if( live( b ) )
                        _mf( b, k ).cycle_update( l );
            }
            for( std::size_t b = 0; b < blk.size( ); ++ b )
                if( live( b ) )
                    _mf( b, k ).cycle_resid( l );
            if( l < top )
                for( std::size_t b = 0;
                    b < blk.size( ); ++ b)
                    if( live( b ) )
                        _mf( b, k ).cycle_restrict( l );
        }
        cg[ s ]->solve( );
        //  up:  the sweeps of a level,  then the correction
        //  of the level above
        for( int l = top; l >= 0; -- l )
        {
            for( int w = 0; w < ns; ++ w )
            {
                for( std::size_t b = 0;
                    b < blk.size( ); ++ b)
                    if( live( b ) )
                        _mf( b, k ).cycle_resid( l );
                fs[ s ]->sum_residuals( l );
                for( std::size_t b = 0;
                    b < blk.size( ); ++ b)
                    if( live( b ) )
                        _mf( b, k ).cycle_update( l );
            }
            if( l > 0 )
                for( std::size_t b = 0;
                    b < blk.size( ); ++ b)
                    if( live( b ) )
                        _mf( b, k ).cycle_prolong( l - 1 );
        }
        for( std::size_t b = 0; b < blk.size( ); ++ b )
        {
            mf_t & m = _mf( b, k );
            if( ! live( b ) )
                continue;
            const float_t * w = m.cycle_end( 0 );
            vec.copy( * p_dev, w, p_zb + off[ b ],
                       m.lv[ 0 ].n_compact );
        }
    }
    p_dev->cp( p_src, h.data( ), h.size( ) );
    _sum( p_src, p_z );
    return p_z;
};

//////////////////////////////////////////////////////////
//  The step

void global_solve_t::_rhs( const int & k )
{
    std::vector< const float_t * > h( blk.size( ),
                                        nullptr );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
        h[ b ] = _mf( b, k ).lv[ 0 ].p_b;
    p_dev->cp( p_src, h.data( ), h.size( ) );
    _sum( p_src, p_b );
    return;
};

int global_solve_t::n_cyc( const int & k ) const
{
    return n_cyc_[ std::size_t( k ) ];
};

int global_solve_t::n_sum( const int & k ) const
{
    const std::size_t s = size_t( k );
    return fs[ s ] == nullptr ? 0 : fs[ s ]->n_sum;
};

int global_solve_t::n_red( const int & k ) const
{
    const std::size_t s = size_t( k );
    return fs[ s ] == nullptr ? 0 : fs[ s ]->n_red;
};

int global_solve_t::n_solve( const int & k ) const
{
    const std::size_t s = size_t( k );
    return cg[ s ] == nullptr ? 0 : cg[ s ]->n_solve;
};

void global_solve_t::rhs( const float_t & dt_ )
{
    dt = dt_;
    _rhs( 0 );
    return;
};

void global_solve_t::rhs_emf( )
{
    _rhs( 1 );
    return;
};

pcg_stat_t global_solve_t::solve
( const float_t & tol, const int & it_max,
  const bool & warm )
{
    //  the grid over the blocks,  from the operators of
    //  this solve
    if( cg[ 0 ] != nullptr )
        cg[ 0 ]->refill( );
    return _pcg( tol, it_max, warm, 0 );
};

pcg_stat_t global_solve_t::solve_emf
( const float_t & tol, const int & it_max,
  const bool & warm )
{
    return _pcg( tol, it_max, warm, 1 );
};

pcg_stat_t global_solve_t::_pcg
( const float_t & tol, const int & it_max,
  const bool & warm, const int & k )
{
    //  The iteration of the matrix-free PCG ( mf_t::pcg ),
    //  with the global operator and the global dots.  Each
    //  system continues from its own solution.
    pcg_stat_t st;
    const int n = n_dof_;
    float_t * const p_x_ = k == 0 ? p_x : p_xe;
    float_t * p_rz  = p_sc[ 0 ];
    float_t * p_rn  = p_sc[ 1 ];
    float_t * p_al  = p_sc[ 2 ];
    float_t * p_be  = p_sc[ 3 ];
    float_t * p_rr  = p_sc[ 4 ];
    float_t * p_b2s = p_sc[ 5 ];
    float_t * p_ok  = p_sc[ 6 ];
    float_t * p_res = p_sc[ 7 ];
    if( ! warm )
    {
        p_dev->f_mset( p_x_, 0, sizeof( float_t )
                       * size_t( n ), nullptr );
    }
    //  A dot runs over the owned entries,  then over the
    //  ranks.
    const auto dot =
        [ this ]( const float_t * p_a, const float_t * p_b_,
                  float_t * p_s )
    {
        vec.dot_dev
            ( * p_dev, p_a, p_b_, p_part, n_red_, p_s );
        if( pl != nullptr )
            pl->sum( * p_dev, p_s );
    };
    //  r = b - S x
    _apply( p_x_, p_ap, k );
    vec.copy( * p_dev, p_b, p_r, n );
    vec.axpy( * p_dev, p_ap, p_r, float_t( -1. ), n );
    dot( p_b, p_b, p_b2s );
    {
        cg_b2s_t op;
        op.p_b2  = p_b2s;
        op.p_b2s = p_b2s;
        p_dev->launch( real_one_k< cg_b2s_t >, dim3( 1 ),
                       dim3( 1 ), 0, nullptr, op );
    }
    const float_t * z = _pre( p_r, k );
    dot( p_r, z, p_rz );
    vec.copy( * p_dev, z, p_p, n );
    dot( p_r, p_r, p_rr );
    {
        cg_res_t op;
        op.p_rr  = p_rr;
        op.p_b2s = p_b2s;
        op.p_res = p_res;
        p_dev->launch( real_one_k< cg_res_t >, dim3( 1 ),
                       dim3( 1 ), 0, nullptr, op );
    }
    st.n_red = 2;
    {
        float_t h[ 8 ];
        p_dev->cp( h, p_sc[ 0 ], 8 );
        st.res = h[ 7 ];
    }
    while( st.res > tol && st.it < it_max )
    {
        p_dev->f_mset( p_ap, 0, sizeof( float_t )
                       * size_t( n ), nullptr );
        _apply( p_p, p_ap, k );
        dot( p_p, p_ap, p_rr );
        {
            cg_alpha_t op;
            op.p_rz  = p_rz;
            op.p_pap = p_rr;
            op.p_al  = p_al;
            op.p_ok  = p_ok;
            p_dev->launch( real_one_k< cg_alpha_t >,
                           dim3( 1 ), dim3( 1 ), 0, nullptr,
                           op );
        }
        vec.axpy_dev( * p_dev, p_p, p_x_, p_al,
                       float_t( 1. ), n, p_ok );
        vec.axpy_dev( * p_dev, p_ap, p_r, p_al,
                       float_t( -1. ), n, p_ok );
        z = _pre( p_r, k );
        dot( p_r, z, p_rn );
        {
            cg_beta_t op;
            op.p_rn = p_rn;
            op.p_rz = p_rz;
            op.p_be = p_be;
            p_dev->launch( real_one_k< cg_beta_t >,
                           dim3( 1 ), dim3( 1 ), 0, nullptr,
                           op );
        }
        vec.xpay_dev( * p_dev, z, p_p, p_be, n,
                       p_ok );
        dot( p_r, p_r, p_rr );
        {
            cg_res_t op;
            op.p_rr  = p_rr;
            op.p_b2s = p_b2s;
            op.p_res = p_res;
            p_dev->launch( real_one_k< cg_res_t >,
                           dim3( 1 ), dim3( 1 ), 0, nullptr,
                           op );
        }
        ++ st.it;
        st.n_red += 2;
        //  THE host read of the iteration.
        float_t h[ 8 ];
        p_dev->cp( h, p_sc[ 0 ], 8 );
        st.res = h[ 7 ];
    }
    return st;
};

void global_solve_t::scatter( )
{
    _scatter( 0 );
    return;
};

void global_solve_t::scatter_emf( )
{
    _scatter( 1 );
    return;
};

void global_solve_t::_scatter( const int & k )
{
    float_t * const p_x_ = k == 0 ? p_x : p_xe;
    //  the entries another rank owns,  for the blocks
    //  that hold them
    if( pl != nullptr )
        pl->update( * p_dev, p_x_, rank_plan_t::space_dof );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        mf_t & m = _mf( b, k );
        const int n = m.lv[ 0 ].n_compact;
        if( n <= 0 )
            continue;
        gather_t op;
        op.p_x   = p_x_;
        op.p_cid = p_cid[ b ];
        op.p_w   = p_cw[ b ];
        op.p_xb  = m.lv[ 0 ].p_x;
        op.off   = 0;
        const auto [ n_bl, n_th, s_sh ]
            = op.resource( vec.n_th_lim, n );
        p_dev->launch( real_k< gather_t >, n_bl, n_th, s_sh,
                       nullptr, op, n );
    }
    return;
};

////////////////////////////////////////////////////////////
//  Queries

int global_solve_t::n_dof( ) const
{
    return n_dof_;
};

const float_t * global_solve_t::rhs( ) const
{
    return p_b;
};

const float_t * global_solve_t::solution( ) const
{
    return p_x;
};

const float_t * global_solve_t::rhs_emf( ) const
{
    return p_b;
};

const float_t * global_solve_t::solution_emf( ) const
{
    return p_xe;
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
