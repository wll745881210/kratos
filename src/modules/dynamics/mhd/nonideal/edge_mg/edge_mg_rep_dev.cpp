#include "edge_mg_rep_dev.h"
#include "../../../../../utilities/mapping/mapping.h"

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <vector>

////////////////////////////////////////////////////////////
//  The host half of the device representation.
//
//  Three kernels and a device CG,  no host chain:  the mask
//  and the per-face counts are topology, the 6x6 blocks are
//  read in place,  and the solve's scalars never leave the
//  device -- the host DISPATCHES and does not compute.
//  Nothing here is device code: the `__global__` wrappers
//  are
//  in kernels/ni_ie_kernels.h and the seven kernel-op
//  structs
//  stay in the header.
////////////////////////////////////////////////////////////

namespace mhd_ee::ni::edge_mg
{

__host__ void rep_dev_t::free( device::base_t & dev )
{
    if( p_deg != nullptr )
    {
        dev.f_free( p_deg );
    }
    if( p_cnt != nullptr )
    {
        dev.f_free( p_cnt );
    }
    if( p_rhs != nullptr )
    {
        dev.f_free( p_rhs );
    }
    if( p_z != nullptr )
    {
        dev.f_free( p_z );
    }
    if( p_r != nullptr )
    {
        dev.f_free( p_r );
    }
    if( p_p != nullptr )
    {
        dev.f_free( p_p );
    }
    if( p_ap != nullptr )
    {
        dev.f_free( p_ap );
    }
    if( p_part != nullptr )
    {
        dev.f_free( p_part );
    }
    if( p_sc != nullptr )
    {
        dev.f_free( p_sc );
    }
    * this = rep_dev_t(  );
    return;
};

__host__ void rep_dev_t::setup
( device::base_t & dev, const cplx_t & c )
{
    free( dev );
    n_face = c.n_face;
    n_edge = c.n_edge;
    n_cell = c.n_cell;
    p_deg = ( int * ) dev.f_malloc
        ( sizeof( int ) * size_t( c.n_face ) );
    p_cnt = ( int * ) dev.f_malloc
        ( sizeof( int ) * size_t( c.n_face ) );
    p_rhs = ( float_t * ) dev.f_malloc
        ( sizeof( float_t ) * size_t( c.n_face ) );
    p_z = ( float_t * ) dev.f_malloc
        ( sizeof( float_t ) * size_t( c.n_face ) );
    p_r = ( float_t * ) dev.f_malloc
        ( sizeof( float_t ) * size_t( c.n_face ) );
    p_p = ( float_t * ) dev.f_malloc
        ( sizeof( float_t ) * size_t( c.n_face ) );
    p_ap = ( float_t * ) dev.f_malloc
        ( sizeof( float_t ) * size_t( c.n_face ) );
    p_part = ( float_t * ) dev.f_malloc
        ( sizeof( float_t ) * size_t( vec.n_blk ) );
    p_sc = ( float_t * ) dev.f_malloc
        ( sizeof( float_t ) * size_t( 8 ) );
    //  the mask and the counts are TOPOLOGY: computed once
    //  on
    //  the host,  uploaded once,  never rebuilt
    std::vector< int > deg( size_t( c.n_face ), 0 );
    std::vector< int > cnt( size_t( c.n_face ), 0 );
    for( int f = 0; f < c.n_face; ++ f )
    {
        deg[ size_t( f ) ] = c.degenerate_f( f ) ? 1 : 0;
    }
    for( int ic = 0; ic < c.n_cell; ++ ic )
    {
                int q0, r0, q1, r1;
        utils::divmod( q0, r0, ic, int( c.n[ 0 ] ) );
        utils::divmod( q1, r1, q0, int( c.n[ 1 ] ) );
        const idx_t i( r0, r1, q1 );
        int gf[ 6 ];
        c.cell_faces( i, gf );
        for( int f = 0; f < 6; ++ f )
        {
            if( deg[ size_t( gf[ f ] ) ] == 0 )
            {
                ++ cnt[ size_t( gf[ f ] ) ];
            }
        }
    }
    dev.f_cp( p_deg, deg.data(  ),
              sizeof( int ) * size_t( c.n_face ) );
    dev.f_cp( p_cnt, cnt.data(  ),
              sizeof( int ) * size_t( c.n_face ) );
    dev.f_mset( p_rhs, 0,
                sizeof( float_t ) * size_t( c.n_face ), nullptr );
    dev.f_mset( p_z, 0,
                sizeof( float_t ) * size_t( c.n_face ), nullptr );
    dev.f_mset( p_r, 0,
                sizeof( float_t ) * size_t( c.n_face ), nullptr );
    dev.f_mset( p_p, 0,
                sizeof( float_t ) * size_t( c.n_face ), nullptr );
    dev.f_mset( p_ap, 0,
                sizeof( float_t ) * size_t( c.n_face ), nullptr );
    dev.f_mset( p_sc, 0,
                sizeof( float_t ) * size_t( 8 ), nullptr );
    dev.sync_all_streams(  );
    return;
};

__host__ void rep_dev_t::ensure
( device::base_t & dev, const cplx_t & c, const int & n_th_lim )
{
    if( n_face != c.n_face || n_edge != c.n_edge
     || n_cell != c.n_cell || p_deg == nullptr )
    {
        setup( dev, c );
    }
    if( n_th_lim > 0 )
    {
        vec.n_th_lim = n_th_lim;
    }
    return;
};

__host__ void rep_dev_t::rhs
( device::base_t & dev, const cplx_t & c,
  const cell_blk_t * p_blk, const float2_t * p_a )
{
    dev.f_mset( p_rhs, 0,
                sizeof( float_t ) * size_t( n_face ), nullptr );
    rep_rhs_op_t op;
    op.c     = c;
    op.p_blk = p_blk;
    op.p_a   = p_a;
    op.p_deg = p_deg;
    op.p_r   = p_rhs;
    const int n = c.n_cell > 0 ? c.n_cell : 1;
    const int t = std::min( vec.n_th_lim, n );
    dev.launch( rep_cell_k< rep_rhs_op_t >,
                dim3( ( n + t - 1 ) / t ), dim3( t ), 0, nullptr,
                op, c.n_cell );
    dev.sync_all_streams(  );
    return;
};

__host__ void rep_dev_t::matvec
( device::base_t & dev, const cplx_t & c,
  const cell_blk_t * p_blk, const float_t * p_x,
  float_t * p_y ) const
{
    dev.f_mset( p_y, 0,
                sizeof( float_t ) * size_t( n_face ), nullptr );
    rep_mv_op_t op;
    op.c     = c;
    op.p_blk = p_blk;
    op.p_deg = p_deg;
    op.p_x   = p_x;
    op.p_y   = p_y;
    {
        const int n = c.n_cell > 0 ? c.n_cell : 1;
        const int t = std::min( vec.n_th_lim, n );
        dev.launch( rep_cell_k< rep_mv_op_t >,
                    dim3( ( n + t - 1 ) / t ), dim3( t ), 0, nullptr,
                    op, c.n_cell );
    }
    {
        rep_mask_op_t mk;
        mk.p_deg = p_deg;
        mk.p_x   = p_x;
        mk.p_y   = p_y;
        const int n = n_face > 0 ? n_face : 1;
        const int t = std::min( vec.n_th_lim, n );
        dev.launch( rep_cell_k< rep_mask_op_t >,
                    dim3( ( n + t - 1 ) / t ), dim3( t ), 0, nullptr,
                    mk, n_face );
    }
    dev.sync_all_streams(  );
    return;
};

__host__ const float_t * rep_dev_t::pre
( device::base_t & dev, const cplx_t & c,
  const cell_blk_t * p_blk, const float_t * p_r ) const
{
    dev.f_mset( p_z, 0,
                sizeof( float_t ) * size_t( n_face ), nullptr );
    rep_blk_op_t op;
    op.c     = c;
    op.p_blk = p_blk;
    op.p_deg = p_deg;
    op.p_r   = p_r;
    op.p_z   = p_z;
    {
        const int n = c.n_cell > 0 ? c.n_cell : 1;
        const int t = std::min( vec.n_th_lim, n );
        dev.launch( rep_cell_k< rep_blk_op_t >,
                    dim3( ( n + t - 1 ) / t ), dim3( t ), 0, nullptr,
                    op, c.n_cell );
    }
    {
        rep_scale_op_t sc;
        sc.p_cnt = p_cnt;
        sc.p_r   = p_r;
        sc.p_z   = p_z;
        const int n = n_face > 0 ? n_face : 1;
        const int t = std::min( vec.n_th_lim, n );
        dev.launch( rep_cell_k< rep_scale_op_t >,
                    dim3( ( n + t - 1 ) / t ), dim3( t ), 0, nullptr,
                    sc, n_face );
    }
    dev.sync_all_streams(  );
    return p_z;
};

__host__ rep_solve_stat_t rep_dev_t::solve
( device::base_t & dev, const cplx_t & c,
  const cell_blk_t * p_blk, float_t * p_rep,
  const float_t * p_x0, const float_t & tol, const int & it_max ) const
{
    rep_solve_stat_t out;
    const int n = n_face;
    float_t * p_rz  = p_sc + 0;
    float_t * p_rn  = p_sc + 1;
    float_t * p_al  = p_sc + 2;
    float_t * p_be  = p_sc + 3;
    float_t * p_rr  = p_sc + 4;   //  also pAp
    float_t * p_b2s = p_sc + 5;
    float_t * p_ok  = p_sc + 6;
    float_t * p_res = p_sc + 7;
    //  the starting point and its residual
    if( p_x0 == nullptr )
    {
        dev.f_mset( p_rep, 0, sizeof( float_t ) * size_t( n ), nullptr );
        vec.copy( dev, p_rhs, p_r, n );
    }
    else
    {
        vec.copy( dev, p_x0, p_rep, n );
        matvec( dev, c, p_blk, p_rep, p_r );
        rep_resid_op_t rs;
        rs.p_rhs = p_rhs;
        rs.p_r   = p_r;
        const int m = n > 0 ? n : 1;
        const int t = std::min( vec.n_th_lim, m );
        dev.launch( rep_cell_k< rep_resid_op_t >,
                    dim3( ( m + t - 1 ) / t ), dim3( t ), 0, nullptr,
                    rs, n );
    }
    vec.dot_dev( dev, p_rhs, p_rhs, p_part, n, p_b2s );
    {
        cg_b2s_t op;
        op.p_b2  = p_b2s;
        op.p_b2s = p_b2s;
        dev.launch( real_one_k< cg_b2s_t >, dim3( 1 ), dim3( 1 ),
                    0, nullptr, op );
    }
    const float_t * z = pre( dev, c, p_blk, p_r );
    vec.dot_dev( dev, p_r, z, p_part, n, p_rz );
    vec.copy( dev, z, p_p, n );
    vec.dot_dev( dev, p_r, p_r, p_part, n, p_rr );
    {
        cg_res_t op;
        op.p_rr  = p_rr;
        op.p_b2s = p_b2s;
        op.p_res = p_res;
        dev.launch( real_one_k< cg_res_t >, dim3( 1 ), dim3( 1 ),
                    0, nullptr, op );
    }
    float_t h[ 8 ];
    dev.cp( h, p_sc, 8 );
    out.res = h[ 7 ];
    //  Round-off guard. The M2 system's attainable relative
    //  residual on a stretched spherical block sits around
    //  1e-9 ( block-Jacobi is the only preconditioner here
    //  ),
    //  so a tolerance below that floor is unreachable:  the
    //  recurrence residual then wanders instead of falling
    //  and
    //  the loop would burn its whole cap. Stop as soon as
    //  the
    //  residual has not improved by a factor for `n_stag`
    //  iterations,  and report the BEST residual seen.
    float_t best_res = out.res;
    int     best_it  = 0;
    const int n_stag = 20;
    while( out.res > tol && out.it < it_max )
    {
        matvec( dev, c, p_blk, p_p, p_ap );
        //  pAp goes into the `rr` slot: rr is recomputed
        //  from
        //  scratch at the end of the iteration anyway.
        vec.dot_dev( dev, p_p, p_ap, p_part, n, p_rr );
        {
            cg_alpha_t op;
            op.p_rz  = p_rz;
            op.p_pap = p_rr;
            op.p_al  = p_al;
            op.p_ok  = p_ok;
            dev.launch( real_one_k< cg_alpha_t >, dim3( 1 ), dim3( 1 ),
                        0, nullptr, op );
        }
        vec.axpy_dev( dev, p_p,  p_rep, p_al, float_t(  1. ), n, p_ok );
        vec.axpy_dev( dev, p_ap, p_r, p_al, float_t( -1. ), n, p_ok );
        z = pre( dev, c, p_blk, p_r );
        vec.dot_dev( dev, p_r, z, p_part, n, p_rn );
        {
            cg_beta_t op;
            op.p_rn = p_rn;
            op.p_rz = p_rz;
            op.p_be = p_be;
            dev.launch( real_one_k< cg_beta_t >, dim3( 1 ), dim3( 1 ),
                        0, nullptr, op );
        }
        vec.xpay_dev( dev, z, p_p, p_be, n, p_ok );
        vec.dot_dev( dev, p_r, p_r, p_part, n, p_rr );
        {
            cg_res_t op;
            op.p_rr  = p_rr;
            op.p_b2s = p_b2s;
            op.p_res = p_res;
            dev.launch( real_one_k< cg_res_t >, dim3( 1 ), dim3( 1 ),
                        0, nullptr, op );
        }
        ++ out.it;
        //  THE host read of an iteration.
        dev.cp( h, p_sc, 8 );
        out.res = h[ 7 ];
        if( dbg & 1 )
        {
            std::printf( "EE_REP it %d res %.6e\n",
                         out.it, type::float2_t( out.res ) );
            std::fflush( stdout );
        }
        if( out.res < best_res )
        {
            best_res = out.res;
            best_it  = out.it;
        }
        else if( out.it - best_it >= n_stag )
        {
            break;
        }
        if( !( h[ 6 ] > float_t( 0. ) ) )
        {
            //  A non-positive curvature: alpha was zero and
            //  the
            //  guard kept both updates off, so the state is
            //  clean.
            break;
        }
    }
    if( best_res < out.res )
    {
        out.res = best_res;
    }
    return out;
};

__host__ void rep_dev_t::represent
( device::base_t & dev, const cplx_t & c,
  const cell_blk_t * p_blk, const float2_t * p_a,
  float_t * p_rep, const float_t & tol, const int & it_max,
  int & it, float_t & res, const int & n_th_lim,
  const float_t * p_x0 )
{
    ensure( dev, c, n_th_lim );
    rhs( dev, c, p_blk, p_a );
    const rep_solve_stat_t s = solve( dev, c, p_blk, p_rep, p_x0, tol, it_max );
    it  = s.it;
    res = s.res;
    return;
};

__host__ std::tuple< dim3, dim3, int >
rep_rhs_raw_op_t::resource( const int & n_th_lim ) const
{
    const int n = int( c.n_cell );
    const int t = std::min( n_th_lim > 0 ? n_th_lim : 128,
                            n > 0 ? n : 1 );
    return std::make_tuple( dim3( ( n + t - 1 ) / t ), dim3( t ), 0 );
};

__host__ void rep_dev_t::rhs_raw
( device::base_t & dev, const cplx_t & c,
  const cell_blk_t * p_blk, const float_t * p_a )
{
    dev.f_mset( p_rhs, 0,
                sizeof( float_t ) * size_t( n_face ), nullptr );
    rep_rhs_raw_op_t op;
    op.c = c;
    op.p_blk = p_blk;
    op.p_a = p_a;
    op.p_deg = p_deg;
    op.p_r = p_rhs;
    const auto [ n_bl, n_th, s_sh ] = op.resource( vec.n_th_lim );
    dev.launch( rep_rhs_raw_k< rep_rhs_raw_op_t >, n_bl, n_th, s_sh,
                nullptr, op, int( c.n_cell ) );
    return;
};

__host__ void rep_dev_t::represent_raw
( device::base_t & dev, const cplx_t & c,
  const cell_blk_t * p_blk, const float_t * p_a,
  float_t * p_rep, const float_t & tol, const int & it_max,
  int & it, float_t & res, const int & n_th_lim,
  const float_t * p_x0 )
{
    ensure( dev, c, n_th_lim );
    rhs_raw( dev, c, p_blk, p_a );
    const rep_solve_stat_t s = solve( dev, c, p_blk, p_rep, p_x0, tol, it_max );
    it  = s.it;
    res = s.res;
    return;
};

};    // namespace mhd_ee::ni::edge_mg