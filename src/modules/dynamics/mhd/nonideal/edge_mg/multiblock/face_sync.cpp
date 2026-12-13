#include "face_sync.h"
#include "../../../../../../utilities/mapping/mapping.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

#include "../../../../../../../src/comm/comm.h"

namespace mhd_ee::ni::edge_mg::multiblock
{

namespace
{

////////////////////////////////////////////////////////
//  The two passes of a sum over the holders.  Plain
//  loops:  a shared edge is one unknown of a block,  so
//  the pass of a block needs no atomic.
//
//  `fs_put_t`:  the values of a block into the sum.
//  `fs_get_t`:  the sum back into the block.

struct fs_put_t
{
    const float_t * p_v { nullptr };
    float_t *       p_sum { nullptr };
    const int *        p_u { nullptr };
    const int *        p_g { nullptr };

    __device__ void apply( const int & i ) const
    {
        p_sum[ p_g[ i ] ] += p_v[ p_u[ i ] ];
        return;
    };

    __host__ std::tuple< dim3, dim3, int >
    resource( const int & n_th_lim ) const
    {
        const int t = std::min
            ( n_th_lim, real_vec_t::n_th_max );
        return std::make_tuple
            ( dim3( real_vec_t::n_grid ), dim3( t ), 0 );
    };
};

struct fs_get_t
{
    float_t *             p_v { nullptr };
    const float_t *     p_sum { nullptr };
    const int *            p_u { nullptr };
    const int *            p_g { nullptr };

    __device__ void apply( const int & i ) const
    {
        p_v[ p_u[ i ] ] = p_sum[ p_g[ i ] ];
        return;
    };

    __host__ std::tuple< dim3, dim3, int >
    resource( const int & n_th_lim ) const
    {
        const int t = std::min
            ( n_th_lim, real_vec_t::n_th_max );
        return std::make_tuple
            ( dim3( real_vec_t::n_grid ), dim3( t ), 0 );
    };
};

//  `fs_scale_t`:  the right-hand side of a cycle at the
//  shared unknowns of a block,  divided by the number of
//  their holders.

struct fs_scale_t
{
    float_t *             p_v { nullptr };
    const float_t *         p_n { nullptr };
    const int *            p_u { nullptr };
    const int *            p_g { nullptr };

    __device__ void apply( const int & i ) const
    {
        p_v[ p_u[ i ] ] *= p_n[ p_g[ i ] ];
        return;
    };

    __host__ std::tuple< dim3, dim3, int >
    resource( const int & n_th_lim ) const
    {
        const int t = std::min
            ( n_th_lim, real_vec_t::n_th_max );
        return std::make_tuple
            ( dim3( real_vec_t::n_grid ), dim3( t ), 0 );
    };
};

//  The diagonal passes.  A block holds the INVERSE of its
//  partial diagonal,  and the inverse of a sum is not the
//  sum of the inverses.

struct fs_put_d_t
{
    const float_t * p_v { nullptr };
    float_t *       p_sum { nullptr };
    const int *        p_u { nullptr };
    const int *        p_g { nullptr };

    __device__ void apply( const int & i ) const
    {
        p_sum[ p_g[ i ] ] +=
            float_t( 1. ) / p_v[ p_u[ i ] ];
        return;
    };

    __host__ std::tuple< dim3, dim3, int >
    resource( const int & n_th_lim ) const
    {
        const int t = std::min
            ( n_th_lim, real_vec_t::n_th_max );
        return std::make_tuple
            ( dim3( real_vec_t::n_grid ), dim3( t ), 0 );
    };
};

struct fs_get_d_t
{
    float_t *             p_v { nullptr };
    const float_t *     p_sum { nullptr };
    const int *            p_u { nullptr };
    const int *            p_g { nullptr };

    __device__ void apply( const int & i ) const
    {
        p_v[ p_u[ i ] ] = float_t( 1. ) / p_sum[ p_g[ i ] ];
        return;
    };

    __host__ std::tuple< dim3, dim3, int >
    resource( const int & n_th_lim ) const
    {
        const int t = std::min
            ( n_th_lim, real_vec_t::n_th_max );
        return std::make_tuple
            ( dim3( real_vec_t::n_grid ), dim3( t ), 0 );
    };
};

}  // namespace

template< class op_T >
__host__ void face_sync_t::_pass
( device::base_t & d, const op_T & op, const int & n )
{
    const auto [ n_bl, n_th, s_sh ] =
        op.resource( real_vec_t::n_th_lim_def );
    d.launch( real_k< op_T >, n_bl, n_th, s_sh, nullptr, op,
              n );
    return;
};

face_sync_t::face_sync_t( )
{
    n_sum = 0;
    n_red = 0;
    p_dev = nullptr;
    p_com = nullptr;
    ready = false;
    return;
};

face_sync_t::~face_sync_t( )
{
    free( );
    return;
};

////////////////////////////////////////////////////////
//  The tables

__host__ std::array< int, 4 > face_sync_t::_edge_key
( const idx_t & i, const int & e, const int ( & reg )[ 3 ],
  const int ( & nb )[ 3 ], const int ( & na )[ 3 ],
  const bool ( & per )[ 3 ] )
{
    const int a = e / 4;
    const int bb = utils::mod3( a + 1 );
    const int cc = utils::mod3( a + 2 );
    const int sb = ( e % 4 ) / 2;
    const int sl = ( e & 1 );
    std::array< int, 4 > k = { a, 0, 0, 0 };
    for( int t = 0; t < 3; ++ t )
    {
        int x = int( i[ t ] ) + reg[ t ] * nb[ t ];
        if( t == bb )
            x += sb;
        if( t == cc )
            x += sl;
        if( per[ t ] )
        {
            int dq, dr;
            utils::divmod( dq, dr, x, na[ t ] );
            x = dr;
        }
        k[ std::size_t( t ) + 1 ] = x;
    }
    return k;
};

void face_sync_t::build
( device::base_t & dev, const std::vector< block_t > & b_,
  const index3_t & n_reg, const bool ( & per )[ 3 ],
  comm::base_t * p_com_ )
{
    free( );
    if( b_.empty( ) )
        return;
    p_dev = &dev;
    p_com = p_com_;
    blk   = b_;
    const int n_lvl = blk[ 0 ].mf->n_lvl;
    for( const block_t & b : blk )
        if( b.mf->n_lvl != n_lvl )
            throw std::runtime_error
                ( "edge_mg::multiblock::face_sync_t: the"
                  " blocks do not end their hierarchies on"
                  " one level" );
    lv.assign( std::size_t( n_lvl ), lvl_t( ) );
    std::vector< int > keep, comp, seen, hu, hg;
    int eb[ 12 ];
    for( int l = 0; l < n_lvl; ++ l )
    {
        lvl_t & L = lv[ std::size_t( l ) ];
        //  1.  the shared edges of the mesh at this level:
        //  the edges on the planes between two regions.
        //  A plane is at a multiple of the cells of a
        //  block;  one on a periodic axis closes the mesh
        //  on itself and counts,  one on a wall does not.
        int nb[ 3 ], na[ 3 ];
        for( int a = 0; a < 3; ++ a )
        {
        nb[ a ] = int( blk[ 0 ].mf->lv[ std::size_t( l ) ]
                           .c.n[ a ] );
            na[ a ] = int( n_reg[ a ] ) * nb[ a ];
            for( const block_t & b : blk )
                if
            ( int( b.mf->lv[ std::size_t( l ) ].c.n[ a ] )
                    != nb[ a ] )
                    throw std::runtime_error
                    ( "edge_mg::multiblock::face_sync_t:"
                          " the"
                          " blocks do not tile the mesh" );
        }
        std::map< std::array< int, 4 >, int > key;
        for( int a = 0; a < 3; ++ a )
        {
            const int b = utils::mod3( a + 1 );
            const int c = utils::mod3( a + 2 );
            for( const int & q : { b, c } )
            {
                if( n_reg[ q ] < 2 )
                    continue;
                const int p = ( q == b ) ? c : b;
                const int np =
                    na[ p ] + ( per[ p ] ? 0 : 1 );
                const int m0 = per[ q ] ? 0 : 1;
                for( int m = m0;
                    m < int( n_reg[ q ] ); ++ m)
                    for( int i = 0; i < np; ++ i )
                        for( int j = 0; j < na[ a ]; ++ j )
                        {
                            std::array< int, 4 > k
                                = { a, 0, 0, 0 };
                            k[ std::size_t( q ) + 1 ]
                                = m * nb[ q ];
                            k[ std::size_t( p ) + 1 ] = i;
                            k[ std::size_t( a ) + 1 ] = j;
                            key.emplace( k,
                                int( key.size( ) ) );
                        }
            }
        }
        L.n_shared = int( key.size( ) );
        if( L.n_shared <= 0 )
            continue;
        //  the holders of each:  one block more per
        //  plane it lies on.  A plane is between two
        //  blocks;  the ends of a wall are not planes.
        std::vector< float_t
            > hn( std::size_t( L.n_shared ) );
        for( const auto & kv : key )
        {
            int n_e = 1;
            for( int q = 0; q < 3; ++ q )
            {
                if( q == kv.first[ 0 ] || n_reg[ q ] < 2 )
                    continue;
                const int x =
                    kv.first[ std::size_t( q ) + 1 ];
                int dm_q, dm_r;
                utils::divmod( dm_q, dm_r, x, nb[ q ] );
                if( dm_r != 0 )
                    continue;
                const int m = x / nb[ q ];
                if( m >= ( per[ q ] ? 0 : 1 )
                    && m < int( n_reg[ q ] ) )
                    n_e *= 2;
            }
            hn[ std::size_t( kv.second ) ]
                = float_t( 1. ) / float_t( n_e );
        }
        L.p_n = static_cast< float_t * >( dev.f_malloc
            ( sizeof( float_t ) * hn.size( ) ) );
        dev.cp( L.p_n, hn.data( ), hn.size( ) );
        //  2.  per block,  its unknowns on those edges
        L.u.assign( blk.size( ) + 1, 0 );
        hu.clear( );
        hg.clear( );
        for( std::size_t s = 0; s < blk.size( ); ++ s )
        {
            const mf_lvl_t & m
                = blk[ s ].mf->lv[ std::size_t( l ) ];
            const cplx_t & cb = m.c;
            if( m.n_compact > 0 )
            {
                keep.resize( std::size_t( cb.n_edge ) );
                comp.resize( std::size_t( cb.n_edge ) );
                seen.assign( std::size_t( cb.n_edge ), -1 );
                dev.cp( keep.data( ), m.p_keep,
                        std::size_t( cb.n_edge ) );
                dev.cp( comp.data( ), m.p_comp,
                        std::size_t( cb.n_edge ) );
                for( int lc = 0;
                    lc < int( cb.n_cell ); ++ lc)
                {
                    int q0, r0, q1, r1;
                    utils::divmod( q0, r0, lc, nb[ 0 ] );
                    utils::divmod( q1, r1, q0, nb[ 1 ] );
                    const idx_t i( r0, r1, q1 );
                    cb.cell_edges( i, eb );
                    for( int e = 0; e < 12; ++ e )
                    {
                        const int g = eb[ e ];
                        if( keep[ std::size_t( g ) ] == 0
                            || seen[ std::size_t( g ) ]
                                >= 0 )
                            continue;
                        seen[ std::size_t( g ) ] = 0;
                        //  the edge is along a,  at the
                        //  corner ( sb, sl ) of the cell in
                        //  the other two axes
                        const auto k = _edge_key
                        ( i, e, blk[ s ].reg, nb, na, per );
                        const auto it = key.find( k );
                        if( it == key.end( ) )
                            continue;
                        hu.push_back(
                            comp[ std::size_t( g ) ] );
                        hg.push_back( it->second );
                    }
                }
            }
            L.u[ s + 1 ] = int( hu.size( ) );
        }
        //  3.  the tables and the sum,  on the device
        for( std::size_t s = 0; s < blk.size( ); ++ s )
        {
            const std::size_t n =
                std::size_t( L.u[ s + 1 ] - L.u[ s ] );
            int * pu = static_cast< int * >( dev.f_malloc
                ( sizeof( int )
                  * std::max( n, std::size_t( 1 ) ) ) );
            int * pg = static_cast< int * >( dev.f_malloc
                ( sizeof( int )
                  * std::max( n, std::size_t( 1 ) ) ) );
            if( n > 0 )
            {
                dev.cp( pu, hu.data( ) + L.u[ s ], n );
                dev.cp( pg, hg.data( ) + L.u[ s ], n );
            }
            L.p_u.push_back( pu );
            L.p_g.push_back( pg );
        }
        L.p_sum = static_cast< float_t * >( dev.f_malloc
        ( sizeof( float_t ) * std::size_t( L.n_shared ) ) );
    }
    dev.sync_all_streams( );
    ready = true;
    return;
};

void face_sync_t::free( )
{
    if( p_dev != nullptr )
        for( lvl_t & L : lv )
        {
            for( int * p : L.p_u )
                p_dev->f_free( p );
            for( int * p : L.p_g )
                p_dev->f_free( p );
            if( L.p_sum != nullptr )
                p_dev->f_free( L.p_sum );
            if( L.p_n != nullptr )
                p_dev->f_free( L.p_n );
        }
    for( lvl_t & L : lv )
    {
        L.p_u.clear( );
        L.p_g.clear( );
        L.p_sum = nullptr;
        L.p_n   = nullptr;
    }
    lv.clear( );
    blk.clear( );
    ready  = false;
    p_dev  = nullptr;
    p_com  = nullptr;
    n_sum  = 0;
    n_red  = 0;
    return;
};

////////////////////////////////////////////////////////
//  The sums

//  The partial residuals of level `l`:  summed over the
//  holders and over the ranks,  back into every block.
//  Called between `cycle_resid` and `cycle_update` of
//  every block,  so no block has moved yet.

void face_sync_t::sum_residuals( const int & l )
{
    if( ! ready )
        return;
    lvl_t & L = lv[ std::size_t( l ) ];
    if( L.n_shared <= 0 )
        return;
    //  the blocks refill one after another:  the diagonal
    //  sums and the damping wait for the first sweep
    if( L.dirty )
    {
        _all( l, true );
        _damping( l );
        L.dirty = false;
    }
    _all( l, false );
    return;
};

void face_sync_t::diag_sync( mf_t & m, const int & l )
{
    if( ! ready )
        return;
    for( const block_t & b : blk )
        if( b.mf == &m )
        {
            lv[ std::size_t( l ) ].dirty = true;
            return;
        }
    return;
};

//  The damping factors of a level,  over the blocks

void face_sync_t::_damping( const int & l )
{
    float_t om = float_t( 0. ), la = float_t( 0. );
    bool first = true;
    for( const block_t & b : blk )
    {
        mf_lvl_t & m = b.mf->lv[ std::size_t( l ) ];
        if( m.n_compact <= 0 )
            continue;
        float_t o, a;
        p_dev->cp( & o, m.p_om, std::size_t( 1 ) );
        p_dev->cp( & a, m.p_lam, std::size_t( 1 ) );
        if( first )
            om = o;
        else
            om = std::min( om, o );
        la  = std::max( la, a );
        first = false;
    }
    if( first )
        return;
    for( const block_t & b : blk )
    {
        mf_lvl_t & m = b.mf->lv[ std::size_t( l ) ];
        if( m.n_compact <= 0 )
            continue;
        p_dev->cp( m.p_om, & om, std::size_t( 1 ) );
        p_dev->cp( m.p_lam, & la, std::size_t( 1 ) );
    }
    p_dev->sync_all_streams( );
    return;
};

void face_sync_t::scale
( mf_t & m, const int & l, float_t * p_v )
{
    if( ! ready )
        return;
    for( std::size_t s = 0; s < blk.size( ); ++ s )
        if( blk[ s ].mf == &m )
        {
            lvl_t & L = lv[ std::size_t( l ) ];
            const int n = L.u[ s + 1 ] - L.u[ s ];
            if( L.n_shared > 0 && n > 0 )
            {
                fs_scale_t op;
                op.p_v = p_v;
                op.p_n = L.p_n;
                op.p_u = L.p_u[ s ];
                op.p_g = L.p_g[ s ];
                _pass( * p_dev, op, n );
                p_dev->sync_all_streams( );
            }
            return;
        }
    return;
};

//  One pass over every block of the level.  The diagonal
//  pass (`diag`):  one over the sum of the partial
//  diagonals into the `p_inv` of every block.  The
//  residual pass:  the sum of the partial residuals into
//  the `p_r` of every block.  Each block puts its part
//  before any of them takes the sum.

void face_sync_t::_all( const int & l, const bool & diag )
{
    lvl_t & L = lv[ std::size_t( l ) ];
    if( L.n_shared <= 0 )
        return;
    p_dev->f_mset( L.p_sum, 0,
                   sizeof( float_t )
                       * std::size_t( L.n_shared ),
                   nullptr );
    for( std::size_t s = 0; s < blk.size( ); ++ s )
    {
        const int n = L.u[ s + 1 ] - L.u[ s ];
        if( n <= 0 )
            continue;
        mf_lvl_t & m = blk[ s ].mf->lv[ std::size_t( l ) ];
        if( diag )
        {
            fs_put_d_t op;
            op.p_v = m.p_inv;
            op.p_sum = L.p_sum;
            op.p_u = L.p_u[ s ];
            op.p_g = L.p_g[ s ];
            _pass( * p_dev, op, n );
        }
        else
        {
            fs_put_t op;
            op.p_v = m.p_r;
            op.p_sum = L.p_sum;
            op.p_u = L.p_u[ s ];
            op.p_g = L.p_g[ s ];
            _pass( * p_dev, op, n );
        }
    }
    p_dev->sync_all_streams( );
    ++ n_sum;
    //  over the ranks:  each rank put its own blocks
    if( p_com != nullptr && p_com->n_rank( ) > 1 )
    {
        L.h_sum.resize( std::size_t( L.n_shared ) );
        p_dev->cp( L.h_sum.data( ), L.p_sum,
                   std::size_t( L.n_shared ) );
        p_com->reduce_all( L.h_sum.data( ), comm::sum,
                           L.n_shared );
        p_dev->cp( L.p_sum, L.h_sum.data( ),
                   std::size_t( L.n_shared ) );
        ++ n_red;
    }
    for( std::size_t s = 0; s < blk.size( ); ++ s )
    {
        const int n = L.u[ s + 1 ] - L.u[ s ];
        if( n <= 0 )
            continue;
        mf_lvl_t & m = blk[ s ].mf->lv[ std::size_t( l ) ];
        if( diag )
        {
            fs_get_d_t op;
            op.p_v = m.p_inv;
            op.p_sum = L.p_sum;
            op.p_u = L.p_u[ s ];
            op.p_g = L.p_g[ s ];
            _pass( * p_dev, op, n );
        }
        else
        {
            fs_get_t op;
            op.p_v = m.p_r;
            op.p_sum = L.p_sum;
            op.p_u = L.p_u[ s ];
            op.p_g = L.p_g[ s ];
            _pass( * p_dev, op, n );
        }
    }
    p_dev->sync_all_streams( );
    return;
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
