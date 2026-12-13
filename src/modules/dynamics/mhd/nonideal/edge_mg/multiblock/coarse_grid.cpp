#include "coarse_grid.h"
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

//////////////////////////////////////////////////////////
//  The three passes between the blocks and the grid.
//  Plain loops over an index range,  so no atomic and no
//  dependence on the thread schedule.
//
//  `cg_put_t`:  the residual of a block's coarsest level
//  added into the grid's vector.  The entries of one
//  block are distinct and the blocks follow one another
//  on the stream,  so the copies of an edge on a block
//  face add up without an atomic.
//  `cg_get_t`:  the grid's correction added to the coarsest
//  iterate of a block.
//  `cg_copy_t`:  the gathered blocks of the blocks of the
//  mesh,  cell by cell,  into level 0 of the grid.

struct cg_put_t
{
    const float_t * p_src { nullptr };
    float_t *       p_dst { nullptr };
    const int *     p_map { nullptr };

    __device__ void apply( const int & i ) const
    {
        p_dst[ p_map[ i ] ] += p_src[ i ];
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

struct cg_get_t
{
    const float_t * p_src { nullptr };
    float_t *       p_dst { nullptr };
    const int *     p_map { nullptr };

    __device__ void apply( const int & i ) const
    {
        p_dst[ i ] += p_src[ p_map[ i ] ];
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

struct cg_copy_t
{
    const float_t * p_src { nullptr };
    float_t *       p_dst { nullptr };
    const int *     p_map { nullptr };

    __device__ void apply( const int & i ) const
    {
        const int c = i / 144;
        p_dst[ i ] = p_src[ p_map[ c ] * 144 + i % 144 ];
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

//  The coarsest level of a block is its level 0 when the
//  hierarchy ends there ( a block of a few cells has one
//  level ).  Level 0 of a block is not a dense matrix:  its
//  operator is the cells' `m1 + dt k` ( `blk_agg_t::a_of`
//  ),
//  so the grid reads it here instead of copying `p_ablk`.
struct cg_lvl0_t
{
    const cell_blk_t *  p_blk { nullptr };
    float_t *           p_out { nullptr };
    float_t                dt { 0. };

    __device__ void apply( const int & ic ) const
    {
        for( int q = 0; q < 144; ++ q )
        {
            p_out[ ic * 144 + q ]
                = float_t( p_blk[ ic ].m1[ q ] )
                  + dt * float_t( p_blk[ ic ].k[ q ] );
        }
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

//  `cg_res_t`:  x = r - x.   `cg_add_t`:  y += x.
//  The two steps of a stationary cycle of the grid.

struct cg_res_t
{
    const float_t * p_r { nullptr };
    float_t *       p_x { nullptr };

    __device__ void apply( const int & i ) const
    {
        p_x[ i ] = p_r[ i ] - p_x[ i ];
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

struct cg_add_t
{
    const float_t * p_x { nullptr };
    float_t *       p_y { nullptr };

    __device__ void apply( const int & i ) const
    {
        p_y[ i ] += p_x[ i ];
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

//////////////////////////////////////////////////////////
//  Life cycle

coarse_grid_t::coarse_grid_t( )
    : h( ), gm( ), mf( ), g_blk( )
{
    n_solve = 0;
    n_vcyc = 0;
    n_coarse_it = 0;
    verb = false;
    p_dev = nullptr;
    p_com = nullptr;
    ready = false;
    filled = false;
    n_lvl_blk = 0;
    n_cell_blk = 0;
    n_blk_all = 0;
    n_dof0 = 0;
    n_cyc_ = 1;
    coarse_iter_ = 0;
    contraction_ = 0.;
    p_cmap = nullptr;
    p_src = nullptr;
    p_r = nullptr;
    p_w = nullptr;
    p_y = nullptr;
    return;
};

coarse_grid_t::~coarse_grid_t( )
{
    free( );
    return;
};

//////////////////////////////////////////////////////////
//  The tables

void coarse_grid_t::build
( device::base_t & dev, const std::vector< block_t > & blk,
  const int & n_blk_all_, const mesh::idx_t & n_top,
  const bool ( & per )[ 3 ], const int ( & wall )[ 3 ][ 2 ],
  const bool & pole_lo, const bool & pole_hi,
  const int ( & cdir )[ 3 ], const int & n_lvl_max,
  const int & bc_edge, const float_t & coarse_tol,
  comm::base_t * p_com_ )
{
    if( ready )
    {
        throw std::logic_error
            ( "edge_mg::multiblock::coarse_grid_t:"
              " build again" );
    }
    if( blk.empty( ) )
    {
        throw std::invalid_argument
            ( "edge_mg::multiblock::coarse_grid_t: no "
              "block" );
    }
    p_dev     = & dev;
    p_com     = p_com_;
    n_blk_all = n_blk_all_;
    //  1. the blocks: one depth, one coarsest shape, and
    //  the larger of their cycle settings
    n_lvl_blk  = blk[ 0 ].mf->n_lvl;
    if( n_lvl_blk < 1 )
    {
        throw std::runtime_error
            ( "edge_mg::multiblock::coarse_grid_t: a block"
              " has no level" );
    }
    const std::size_t top = std::size_t( n_lvl_blk - 1 );
    n_cell_blk = int( blk[ 0 ].mf->lv[ top ].c.n_cell );
    int n_sm = 0;
    int c_it = 0;
    for( const block_t & b : blk )
    {
        if( b.mf->n_lvl < 1 || b.mf->n_lvl != n_lvl_blk
            || int( b.mf->lv[ top ].c.n_cell )
                != n_cell_blk )
        {
            throw std::runtime_error
                ( "edge_mg::multiblock::coarse_grid_t:"
                  " the blocks do not end their "
                  "hierarchies on"
                  " one shape" );
        }
        n_sm  = std::max( n_sm,  b.mf->n_smooth );
        c_it  = std::max( c_it,  b.mf->coarse_iter );
        mf.push_back( b.mf );
        g_blk.push_back( b.g_blk );
    }
    //  2.  the hierarchy of the grid,  from the coarsest
    //  cells of the blocks;  the same cycle settings on
    //  every rank
    h.site_major = 1;
    h.bc_edge    = bc_edge;
    h.build( n_top, per, cdir, n_lvl_max, pole_lo, pole_hi,
             wall );
    if( h.L.empty( ) )
    {
        throw std::runtime_error
            ( "edge_mg::multiblock::coarse_grid_t: the grid"
              " has no level" );
    }
    gm.dense0      = true;
    gm.n_smooth    = n_sm;
    gm.coarse_iter = c_it;
    gm.coarse_tol  = coarse_tol;
    if( p_com != nullptr && p_com->n_rank( ) > 1 )
    {
        int s = gm.n_smooth;
        int c = gm.coarse_iter;
        p_com->reduce_all( s, comm::max );
        p_com->reduce_all( c, comm::max );
        gm.n_smooth    = s;
        gm.coarse_iter = c;
    }
    gm.build( dev, h, 256 );
    coarse_iter_ = gm.coarse_iter;
    n_dof0       = gm.lv[ 0 ].n_compact;
    const cplx_t & cg = gm.lv[ 0 ].c;
    if( std::size_t( n_blk_all ) * std::size_t( n_cell_blk )
        != std::size_t( cg.n_cell ) )
    {
        throw std::runtime_error
            ( "edge_mg::multiblock::coarse_grid_t: the "
              "blocks"
              " do not tile the grid" );
    }
    //  3. the two maps: the unknowns of the coarsest level
    //  of a block are the edges of its cells,  and a cell
    //  of a block is the cell of the grid it sits on
    const std::vector< int > & keep_g = h.L[ 0 ].dof.keep;
    const std::vector< int > & comp_g = h.L[ 0 ].dof.comp;
    const int ng[ 3 ] = { int( cg.n[ 0 ] ),
                          int( cg.n[ 1 ] ),
                          int( cg.n[ 2 ] ) };
    h_cmap.assign( std::size_t( cg.n_cell ), -1 );
    std::vector< int > keep_b, comp_b;
    int eb[ 12 ];
    int eg[ 12 ];
    for( std::size_t b = 0; b < mf.size( ); ++ b )
    {
        const mf_lvl_t & lv = mf[ b ]->lv[ top ];
        const cplx_t & cb = lv.c;
        const block_t & sb = blk[ b ];
        keep_b.resize( std::size_t( cb.n_edge ) );
        comp_b.resize( std::size_t( cb.n_edge ) );
        dev.cp( keep_b.data( ), lv.p_keep,
                std::size_t( cb.n_edge ) );
        dev.cp( comp_b.data( ), lv.p_comp,
                std::size_t( cb.n_edge ) );
        const std::size_t nc = std::size_t( lv.n_compact );
        std::vector< int > map( nc, -1 );
        const int nb[ 3 ] = { int( cb.n[ 0 ] ),
                              int( cb.n[ 1 ] ),
                              int( cb.n[ 2 ] ) };
        for( int lc = 0; lc < int( cb.n_cell ); ++ lc )
        {
            int q0, r0, q1, r1;
            utils::divmod( q0, r0, lc, nb[ 0 ] );
            utils::divmod( q1, r1, q0, nb[ 1 ] );
            const idx_t i( r0, r1, q1 );
            int gi[ 3 ];
            bool inside = true;
            for( int a = 0; a < 3; ++ a )
            {
                gi[ a ] = int( i[ a ] + sb.off[ a ] );
                inside = inside && gi[ a ] >= 0
                         && gi[ a ] < ng[ a ];
            }
            if( ! inside )
            {
                throw std::runtime_error
                    ( "edge_mg::multiblock::coarse_grid_t: "
                      "a"
                      " block sits outside the grid" );
            }
            const int gc = gi[ 0 ]
                           + ( gi[ 1 ] + gi[ 2 ] * ng[ 1 ] )
                           * ng[ 0 ];
            if( h_cmap[ std::size_t( gc ) ] != -1
                && h_cmap[ std::size_t( gc ) ]
                   != sb.g_blk * n_cell_blk + lc )
            {
                throw std::runtime_error
                    ( "edge_mg::multiblock::coarse_grid_t: "
                      "two"
                      " blocks hold one cell of the grid" );
            }
            h_cmap[ std::size_t( gc ) ]
                = sb.g_blk * n_cell_blk + lc;
            cb.cell_edges( i, eb );
            const idx_t g( gi[ 0 ], gi[ 1 ], gi[ 2 ] );
            cg.cell_edges( g, eg );
            for( int e = 0; e < 12; ++ e )
            {
                if( keep_b[ std::size_t( eb[ e ] ) ] == 0 )
                {
                    continue;
                }
                if( keep_g[ std::size_t( eg[ e ] ) ] == 0 )
                {
                    throw std::runtime_error
                    ( "edge_mg::multiblock::coarse_grid_t:"
                          " the grid drops an edge a block"
                          " keeps" );
                }
                const int u =
                    comp_b[ std::size_t( eb[ e ] ) ];
                map[ std::size_t( u ) ]
                    = comp_g[ std::size_t( eg[ e ] ) ];
            }
        }
        for( const int & m : map )
        {
            if( m < 0 )
            {
                throw std::runtime_error
                    ( "edge_mg::multiblock::coarse_grid_t: "
                      "the"
                      " grid does not hold an unknown of a"
                      " block" );
            }
        }
        h_map.push_back( map );
    }
    //  A rank holds only its own blocks ( the sum over the
    //  ranks completes `p_src` in `refill` ),  and the grid
    //  solve runs on every rank,  so the map must cover the
    //  whole grid here:  it follows from the shapes of the
    //  blocks, which every rank knows. The blocks tile the
    //  mesh `n_reg` times along each axis.
    int n_reg[ 3 ];
    {
        int n_cb[ 3 ] = {
            int( mf[ 0 ]->lv[ top ].c.n[ 0 ] ),
            int( mf[ 0 ]->lv[ top ].c.n[ 1 ] ),
            int( mf[ 0 ]->lv[ top ].c.n[ 2 ] ) };
        for( int a = 0; a < 3; ++ a )
        {
            int dm_q = 0, dm_r = 1;
            if( n_cb[ a ] > 0 )
                utils::divmod( dm_q, dm_r, ng[ a ], n_cb[ a ] );
            if( n_cb[ a ] <= 0 || dm_r != 0 )
            {
                throw std::runtime_error
                    ( "edge_mg::multiblock::coarse_grid_t: "
                      "the"
                      " blocks do not tile the grid" );
            }
            n_reg[ a ] = dm_q;
        }
        if
        ( n_reg[ 0 ] * n_reg[ 1 ] * n_reg[ 2 ]
          != n_blk_all )
        {
            throw std::runtime_error
                ( "edge_mg::multiblock::coarse_grid_t: the"
                  " blocks do not tile the grid" );
        }
        for( int gc = 0; gc < int( cg.n_cell ); ++ gc )
        {
            int q0, r0, q1, r1;
            utils::divmod( q0, r0, gc, ng[ 0 ] );
            utils::divmod( q1, r1, q0, ng[ 1 ] );
            const idx_t g( r0, r1, q1 );
            int gb = 0, lc = 0, str = 1;
            for( int a = 0; a < 3; ++ a )
            {
                gb = gb * n_reg[ a ]
                     + int( g[ a ] ) / n_cb[ a ];
                int dq, dr;
                utils::divmod( dq, dr, int( g[ a ] ), n_cb[ a ] );
                lc += dr * str;
                str *= n_cb[ a ];
            }
            if( h_cmap[ std::size_t( gc ) ] != -1
                && h_cmap[ std::size_t( gc ) ]
                   != gb * n_cell_blk + lc )
            {
                throw std::runtime_error
                    ( "edge_mg::multiblock::coarse_grid_t: "
                      "the"
                      " cells of the blocks do not tile the"
                      " grid" );
            }
            h_cmap[ std::size_t( gc ) ]
                = gb * n_cell_blk + lc;
        }
        for( const int & m : h_cmap )
        {
            if( m < 0 )
            {
                throw std::runtime_error
                    ( "edge_mg::multiblock::coarse_grid_t: "
                      "no"
                      " block holds a cell of the grid" );
            }
        }
    }
    //  4.  the maps and the buffers on the device
    for( std::size_t b = 0; b < mf.size( ); ++ b )
    {
        int * p = static_cast< int * >( dev.f_malloc
            ( sizeof( int ) * h_map[ b ].size( ) ) );
        dev.cp
        ( p, h_map[ b ].data( ), h_map[ b ].size( ) );
        p_map.push_back( p );
    }
    p_cmap = static_cast< int * >( dev.f_malloc
        ( sizeof( int ) * h_cmap.size( ) ) );
    dev.cp( p_cmap, h_cmap.data( ), h_cmap.size( ) );
    p_src = static_cast< float_t * >( dev.f_malloc
        ( sizeof( float_t ) * std::size_t( n_blk_all )
          * std::size_t( n_cell_blk ) * 144 ) );
    p_r = static_cast< float_t * >( dev.f_malloc
        ( sizeof( float_t ) * std::size_t( n_dof0 ) ) );
    p_y = static_cast< float_t * >( dev.f_malloc
        ( sizeof( float_t ) * std::size_t( n_dof0 ) ) );
    p_w = static_cast< float_t * >( dev.f_malloc
        ( sizeof( float_t ) * std::size_t( n_dof0 ) ) );
    dev.sync_all_streams( );
    ready = true;
    return;
};

void coarse_grid_t::free( )
{
    if( p_dev != nullptr )
    {
        for( int * p : p_map )
            p_dev->f_free( p );
        if( p_cmap != nullptr )
            p_dev->f_free( p_cmap );
        if( p_src != nullptr )
            p_dev->f_free( p_src );
        if( p_r != nullptr )
            p_dev->f_free( p_r );
        if( p_y != nullptr )
            p_dev->f_free( p_y );
        if( p_w != nullptr )
            p_dev->f_free( p_w );
    }
    gm.free( );
    h = hier_t( );
    mf.clear( );
    g_blk.clear( );
    h_map.clear( );
    p_map.clear( );
    h_cmap.clear( );
    h_src.clear( );
    h_r.clear( );
    p_cmap = nullptr;
    p_src  = nullptr;
    p_r    = nullptr;
    p_y    = nullptr;
    p_w    = nullptr;
    n_lvl_blk = n_cell_blk = n_blk_all = n_dof0 = 0;
    n_cyc_ = 1;
    coarse_iter_ = 0;
    contraction_ = float_t( 0. );
    n_solve = n_vcyc = n_coarse_it = 0;
    ready = false;
    filled = false;
    p_dev = nullptr;
    p_com = nullptr;
    return;
};

//////////////////////////////////////////////////////////
//  The operator of the grid

void coarse_grid_t::refill( )
{
    if( ! ready )
    {
        throw std::logic_error
            ( "edge_mg::multiblock::coarse_grid_t: refill"
              " before build" );
    }
    const std::size_t top = std::size_t( n_lvl_blk - 1 );
    const std::size_t n_b = std::size_t( n_cell_blk ) * 144;
    const std::size_t n_all =
        std::size_t( n_blk_all ) * n_b;
    //  1.  the coarsest blocks of the blocks of this rank,
    //  each into its block of the mesh;  over ranks every
    //  rank fills its own and the sum completes them
    p_dev->f_mset( p_src, 0, sizeof( float_t ) * n_all,
                   nullptr );
    for( std::size_t b = 0; b < mf.size( ); ++ b )
        _put_coarse( b, p_src
                        + std::size_t( g_blk[ b ] ) * n_b );
    p_dev->sync_all_streams( );
    if( p_com != nullptr && p_com->n_rank( ) > 1 )
    {
        h_src.assign( n_all, float_t( 0. ) );
        p_dev->cp( h_src.data( ), p_src, n_all );
        p_com->reduce_all( h_src.data( ), comm::sum,
                           int( n_all ) );
        p_dev->cp( p_src, h_src.data( ), n_all );
    }
    //  2.  level 0 of the grid,  cell by cell
    {
        cg_copy_t op;
        op.p_src = p_src;
        op.p_dst = gm.lv[ 0 ].p_ablk;
        op.p_map = p_cmap;
        const auto [ n_bl, n_th, s_sh ] = op.resource
            ( 256 );
        const int n = int( gm.lv[ 0 ].c.n_cell ) * 144;
        p_dev->launch
            ( real_k< cg_copy_t >, n_bl, n_th, s_sh,
                       nullptr, op, n );
        p_dev->sync_all_streams( );
    }
    //  3.  the coarser levels
    gm.refill_coarse( );
    if( ! filled )
    {
        filled = true;
        _check( );
    }
    return;
};

//////////////////////////////////////////////////////////
//  The solve the blocks share

void coarse_grid_t::solve( )
{
    if( ! ready || ! filled )
    {
        throw std::logic_error
            ( "edge_mg::multiblock::coarse_grid_t: solve"
              " before refill" );
    }
    const std::size_t top = std::size_t( n_lvl_blk - 1 );
    p_dev->f_mset( p_r, 0,
               sizeof( float_t ) * std::size_t( n_dof0 ),
                   nullptr );
    //  1.  the residuals the blocks hand over
    for( std::size_t b = 0; b < mf.size( ); ++ b )
    {
        const int n = mf[ b ]->lv[ top ].n_compact;
        if( n <= 0 )
        {
            continue;
        }
        cg_put_t op;
        op.p_src = mf[ b ]->lv[ top ].p_r;
        op.p_dst = p_r;
        op.p_map = p_map[ b ];
        const auto [ n_bl, n_th, s_sh ] = op.resource
            ( 256 );
        p_dev->launch( real_k< cg_put_t >, n_bl, n_th, s_sh,
                       nullptr, op, n );
    }
    p_dev->sync_all_streams( );
    //  2.  over the ranks:  each rank filled its own blocks
    if( p_com != nullptr && p_com->n_rank( ) > 1 )
    {
        h_r.resize( std::size_t( n_dof0 ) );
        p_dev->cp( h_r.data( ), p_r,
                   std::size_t( n_dof0 ) );
        p_com->reduce_all
            ( h_r.data( ), comm::sum, n_dof0 );
        p_dev->cp( p_r, h_r.data( ),
                   std::size_t( n_dof0 ) );
    }
    //  3.  the grid on the sum,  on every rank
    _stationary( p_r, n_cyc_ );
    ++ n_solve;
    //  4.  the correction into the coarsest iterate of
    //  every block
    for( std::size_t b = 0; b < mf.size( ); ++ b )
    {
        const int n = mf[ b ]->lv[ top ].n_compact;
        if( n <= 0 )
        {
            continue;
        }
        cg_get_t op;
        op.p_src = p_w;
        op.p_dst = mf[ b ]->lv[ top ].p_w;
        op.p_map = p_map[ b ];
        const auto [ n_bl, n_th, s_sh ] = op.resource
            ( 256 );
        p_dev->launch( real_k< cg_get_t >, n_bl, n_th, s_sh,
                       nullptr, op, n );
    }
    p_dev->sync_all_streams( );
    n_coarse_it = gm.n_coarse_it;
    return;
};

//////////////////////////////////////////////////////////
//  The solve on the grid

void coarse_grid_t::_stationary
( const float_t * p_r, const int & n )
{
    //  w = 0;  n times:  w += B ( r - A w ),  with B one
    //  V-cycle of the grid.  The error after n cycles is
    //  ( I - B A )^n,  a fixed operator.
    const std::size_t nb
        = sizeof( float_t ) * std::size_t( n_dof0 );
    p_dev->f_mset( p_w, 0, nb, nullptr );
    for( int k = 0; k < n; ++ k )
    {
        p_dev->f_mset( p_y, 0, nb, nullptr );
        gm.apply( 0, p_w, p_y );
        cg_res_t res;
        res.p_r = p_r;
        res.p_x = p_y;
        const auto [ n_bl, n_th, s_sh ] = res.resource
            ( 256 );
        p_dev->launch( real_k< cg_res_t >, n_bl, n_th, s_sh,
                       nullptr, res, n_dof0 );
        p_dev->sync_all_streams( );
        const float_t * p_c = gm.cycle_apply( 0, p_y );
        cg_add_t add;
        add.p_x = p_c;
        add.p_y = p_w;
        p_dev->launch( real_k< cg_add_t >, n_bl, n_th, s_sh,
                       nullptr, add, n_dof0 );
        p_dev->sync_all_streams( );
        ++ n_vcyc;
    }
    return;
};

float_t coarse_grid_t::_contraction( const int & n )
{
    //  w = B_n r on a test residual r,  so | r - A w | /
    //  | r | is what n cycles leave of r.
    const int n_d = n_dof0;
    std::vector< float_t > r( ( std::size_t( n_d ) ) );
    std::vector< float_t > a( ( std::size_t( n_d ) ) );
    for( int i = 0; i < n_d; ++ i )
        r[ std::size_t( i ) ]
        = float_t( std::cos( 0.3771 * type::float2_t( i + 1 ) ) );
    p_dev->cp( p_r, r.data( ), std::size_t( n_d ) );
    _stationary( p_r, n );
    p_dev->f_mset( p_y, 0,
                   sizeof( float_t ) * std::size_t( n_d ),
                   nullptr );
    gm.apply( 0, p_w, p_y );
    p_dev->cp( a.data( ), p_y, std::size_t( n_d ) );
    type::float2_t nd = 0.;
    type::float2_t nh = 0.;
    for( int i = 0; i < n_d; ++ i )
    {
        const type::float2_t d = type::float2_t( r[ std::size_t( i ) ] )
                       - type::float2_t( a[ std::size_t( i ) ] );
        nd += d * d;
        nh += type::float2_t( r[ std::size_t( i ) ] )
              * type::float2_t( r[ std::size_t( i ) ] );
    }
    return
        float_t( std::sqrt( nd / ( nh > 0. ? nh : 1. ) ) );
};

void coarse_grid_t::_check( )
{
    //  One V-cycle of the grid leaves a fixed share of
    //  the residual,  and the coarsest solve of the grid
    //  is truncated by its cap.  The cap starts at the
    //  larger of those of the blocks,  the cycles at one;
    //  first the cycles double up to a solve that leaves
    //  the target share,  and when even the most cycles
    //  leave more than the target the cap is doubled and
    //  the search starts again.  The solve is then
    //  settled for good.
    const float_t target = float_t( 1.e-3 );
    const float_t band   = float_t( 0.5 );
    const int n_ladder[ 8 ] = { 1, 2, 3, 4, 6, 8, 12, 16 };
    const int cap0 = gm.coarse_iter;
    contraction_ = float_t( 2. );
    for( int k = 0; k < 4 && contraction_ > target; ++ k )
    {
        gm.coarse_iter = std::max( cap0 << k, 1 );
        for( const int & n : n_ladder )
        {
            contraction_ = _contraction( n );
            if( contraction_ <= target )
            {
                n_cyc_ = n;
                break;
            }
        }
    }
    if( !( contraction_ <= band ) )
    {
        std::printf( "CXX cg-cyc FAIL :  the solve on the"
                     " coarse grid over the blocks leaves "
                     "%.3e"
                     " of a test residual ( the band is"
                     " 0.5 )\n",
                     type::float2_t( contraction_ ) );
        throw std::runtime_error
            ( "edge_mg::multiblock::coarse_grid_t: the "
              "solve"
              " on the coarse grid over the blocks does not"
              " contract;  refusing to solve with it" );
    }
    if( contraction_ > target )
    {
        n_cyc_ = n_ladder[ 7 ];
    }
    coarse_iter_ = gm.coarse_iter;
    if( verb )
    {
        const cplx_t & c = gm.lv[ 0 ].c;
        std::printf( "EE cg: cells %d %d %d,  levels %d,"
                     "  unknowns %d,  smooth %d,  cycles "
                     "%d,"
                     "  coarse cap %d,  contraction %.3e\n",
                     int( c.n[ 0 ] ), int( c.n[ 1 ] ),
                     int( c.n[ 2 ] ), gm.n_lvl, n_dof0,
                     gm.n_smooth, n_cyc_, coarse_iter_,
                     type::float2_t( contraction_ ) );
    }
    return;
};

//  The coarsest operator of block `b`,  into a region of
//  the mesh's cells. A block that ends on its level 0 has
//  no
//  `p_ablk` there and fills the region from its cells;  one
//  that ends lower copies its dense coarsest matrix.
void coarse_grid_t::_put_coarse
( const std::size_t & b, float_t * p_dst )
{
    const std::size_t top = std::size_t( n_lvl_blk - 1 );
    const mf_t & m = * mf[ b ];
    const mf_lvl_t & L = m.lv[ top ];
    if( L.p_ablk != nullptr )
    {
        m.vec.copy( * p_dev, L.p_ablk, p_dst,
                   int( std::size_t( n_cell_blk ) * 144 ) );
        return;
    }
    cg_lvl0_t op;
    op.p_blk = m.p_blk0;
    op.p_out = p_dst;
    op.dt    = m.dt;
    const auto [ n_bl, n_th, s_sh ] =
        op.resource( real_vec_t::n_th_lim_def );
    p_dev->launch( real_k< cg_lvl0_t >, n_bl, n_th, s_sh,
                   nullptr, op, int( L.c.n_cell ) );
    return;
};

//////////////////////////////////////////////////////////
//  The settings

int coarse_grid_t::n_smooth( ) const
{
    return gm.n_smooth;
};

int coarse_grid_t::n_cyc( ) const
{
    return n_cyc_;
};

int coarse_grid_t::coarse_iter( ) const
{
    return coarse_iter_;
};

float_t coarse_grid_t::contraction( ) const
{
    return contraction_;
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
