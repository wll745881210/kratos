#include "edge_mg_driver.h"
#include "../../../../../utilities/mapping/mapping.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "../../../../../../src/device/device.h"
#include "../../../../../../src/io/args/input.h"
#include "../../../../../../src/utilities/functions.h"
#include "../../../../../../src/utilities/mapping/reduction.h"

////////////////////////////////////////////////////////////
//  The implicit step's host side:  every action of one
//  step,  and the setup-time jobs it calls.
//
//  The declarations are in edge_mg_driver.h;  the phase
//  methods are private members of driver_t there,  so the
//  order of the definitions below is:  the setup-time jobs
//  first ( they are what a phase calls ),  then the phases
//  in the order a step runs them,  then step( ) itself.
//
//  Host-side only: the eta tensor arrives as plain data and
//  the complex is built here, so the pgen TU instantiates
//  no
//  kernel of this module.

namespace mhd_ee::ni::edge_mg
{

////////////////////////////////////////////////////////////
//  The setup-time jobs

//  Build the complex of a block WITH ITS POLE FLAGS.
//
//  Every cplx_t of a block goes through here. The flags are
//  a
//  property of the GEOMETRY, not of the caller: a probe
//  that
//  built its own complex from the two-argument setup()
//  would
//  silently disagree with the assembler about where the
//  axis
//  is, so the zero-length phi edges on the pole ring stay
//  in
//  the system as ordinary degrees of freedom and `M1 + dt
//  K`
//  is near singular there. One entry point, so a new caller
//  cannot forget.
__host__ void driver_t::build_complex
( cplx_t & c, const mesh::geo_t & geo, const idx_t & n_ceff,
  const bool ( & per )[ 3 ],
  const int ( * wall )[ 2 ] ) const
{
    bool lo( false ), hi( false );
    geo_sph_t::pole_flags( geo, n_ceff, lo, hi );
    if( per[ 1 ] && lo && hi )
    {
        throw std::runtime_error
            ( "edge_mg:  a theta-periodic complex cannot represent"
              " two distinct polar rings;  use non-periodic polar"
              " boundaries on a full-polar mesh." );
    }
    c.setup( n_ceff, per, lo, hi, wall );
    return;
};

//  the six face areas of a cell, from the policy
template< class geo_T >
__host__ void driver_t::face_areas
( const geo_T & g, const idx_t & i,
  float2_t ( & area )[ 6 ] ) const
{
    for( int s = 0; s < 6; ++ s )
    {
        const int a = s / 2;
        const int b = utils::mod3( a + 1 );
        const int l = utils::mod3( a + 2 );
        float2_t acc( 0 );
        for( int qb = 0; qb < 3; ++ qb )
        {
            for( int qc = 0; qc < 3; ++ qc )
            {
                float2_t xi[ 3 ];
                xi[ a ] = float2_t( ( s & 1 ) );
                xi[ b ] = gauss3_t::gq_x( qb );
                xi[ l ] = gauss3_t::gq_x( qc );
                float2_t x[ 3 ], J[ 3 ][ 3 ], det;
                g.map( i, xi, x, J, det );
                float2_t ds[ 3 ];
                ds[ 0 ] = J[ 1 ][ b ] * J[ 2 ][ l ]
                        - J[ 2 ][ b ] * J[ 1 ][ l ];
                ds[ 1 ] = J[ 2 ][ b ] * J[ 0 ][ l ]
                        - J[ 0 ][ b ] * J[ 2 ][ l ];
                ds[ 2 ] = J[ 0 ][ b ] * J[ 1 ][ l ]
                        - J[ 1 ][ b ] * J[ 0 ][ l ];
                acc += sqrt( ds[ 0 ] * ds[ 0 ] + ds[ 1 ] * ds[ 1 ]
                           + ds[ 2 ] * ds[ 2 ] )
                     * gauss3_t::gq_w( qb )
                     * gauss3_t::gq_w( qc );
            }
        }
        area[ s ] = acc;
    }
    return;
};

template< class geo_T >
__host__ void driver_t::cells_dev_eta
( device::base_t & dev, const geo_T & g, const cplx_t & c,
  const float2_t * p_eta, const float2_t * p_deta,
  const float2_t * p_xc, cell_blk_t * p_dev, int * p_n_thr )
{
    blk_assemble_t< geo_T > op;
    op.g       = g;
    op.c       = c;
    op.p_blk   = p_dev;
    op.n_cell  = c.n_cell;
    op.p_n_thr = p_n_thr;
    op.p_eta   = p_eta;
    op.p_deta  = p_deta;
    op.p_xc    = p_xc;
    const auto [ n_bl, n_th, s_sh ] = op.resource( n_th_lim );
    dev.launch( blk_assemble_k< blk_assemble_t< geo_T > >,
                n_bl, n_th, s_sh, nullptr, op, c.n_cell );
    dev.sync_all_streams(  );
    return;
};

////////////////////////////////////////////////////////////
//  PRODUCTION M12:  the sparse product.
//
//  This is the operator `a_from_bf` needs,  applied cell by
//  cell:  each cell scatters its 12x6 block onto the global
//  edges.

__host__ void driver_t::prod_rhs_m12
( const mesh::geo_t & geo, const idx_t & n_ceff,
  const bool ( & per )[ 3 ], const cell_blk_t * p_blk,
  const float2_t * p_b, float2_t * p_r ) const
{
    cplx_t c;
    build_complex( c, geo, n_ceff, per );
    for( int e = 0; e < c.n_edge; ++ e )
    {
        p_r[ e ] = float2_t( 0 );
    }
    int k( 0 );
    for( int i2 = 0; i2 < int( n_ceff[ 2 ] ); ++ i2 )
    {
        for( int i1 = 0; i1 < int( n_ceff[ 1 ] ); ++ i1 )
        {
            for( int i0 = 0; i0 < int( n_ceff[ 0 ] ); ++ i0 )
            {
                idx_t i( i0, i1, i2 );
                int ge[ 12 ], gf[ 6 ];
                c.cell_edges( i, ge );
                c.cell_faces( i, gf );
                for( int e = 0; e < 12; ++ e )
                {
                    float2_t t( 0 );
                    for( int f = 0; f < 6; ++ f )
                    {
                        t += float2_t( p_blk[ k ].m12[ e * 6 + f ] )
                           * p_b[ gf[ f ] ];
                    }
                    p_r[ ge[ e ] ] += t;
                }
                ++ k;
            }
        }
    }
    return;
};

//  Representation IN, once when no edge state is available:
//
//      a <- M1^{-1} M12 b.
//
//  The face array stores B.n,  whereas M12 consumes a face
//  FLUX.  Both lower and upper owner faces must be filled;
//  the upper physical walls have no lower-cell owner.
//  There is deliberately NO representation OUT here:  the
//  face state is updated by the divergence-free increment.
__host__ bool driver_t::a_all_zero
( const std::vector< float_t > & a )
{
    for( const auto & v : a )
    {
        if( v != 0. )
        {
            return false;
        }
    }
    return true;
};

__host__ float_t driver_t::a_from_bf
( device::base_t & dev, const view_t & v, const cplx_t & c,
  const geo_sph_t & g, const geo_t & geo_h,
  const bool ( & per )[ 3 ], const float_t & tol )
{
    read_arr( st.bf_h.size(  ), sizeof( float2_t ) );
    dev.cp( st.bf_h.data(  ), v.bf.dat, st.bf_h.size(  ) );
    dat_3d_t< float2_t > bh;
    bh = v.bf;
    bh.dat = st.bf_h.data(  );
    std::vector< float2_t > fb
        ( std::size_t( c.n_face ), float2_t( 0 ) );
    for( int ic = 0; ic < c.n_cell; ++ ic )
    {
        int q0, r0, q1, r1;
        utils::divmod( q0, r0, ic, int( c.n[ 0 ] ) );
        utils::divmod( q1, r1, q0, int( c.n[ 1 ] ) );
        const idx_t i( r0, r1, q1 );
        int gf[ 6 ];
        c.cell_faces( i, gf );
        float2_t ar[ 6 ];
        face_areas( g, i, ar );
        for( int a = 0; a < 3; ++ a )
        {
            const int f = gf[ 2 * a ];
            fb[ std::size_t( f ) ]
                = bh.at( i )[ a ] * ar[ 2 * a ];
            idx_t h( i );
            ++ h[ a ];
            const int fh = gf[ 2 * a + 1 ];
            fb[ std::size_t( fh ) ]
                = bh.at( h )[ a ] * ar[ 2 * a + 1 ];
        }
    }
    std::vector< float2_t > r2
        ( std::size_t( c.n_edge ), 0. );
    prod_rhs_m12( geo_h, geo_h.n_ceff, per,
                  st.blk_h.data(  ), fb.data(  ),
                  r2.data(  ) );
    std::vector< float_t > rr
        ( std::size_t( c.n_edge ), 0. );
    for( int e = 0; e < c.n_edge; ++ e )
    {
        rr[ std::size_t( e ) ]
            = float_t( r2[ std::size_t( e ) ] );
    }
    std::vector< float_t > a_red
        ( std::size_t( st.dof.n_compact ), 0. );
    st.dof.reduce_rhs( c.n_edge, drop_t::compact,
                rr, a_red );
    std::vector< float_t > xa
        ( std::size_t( st.dof.n_compact ), 0. );
    int it( 0 );
    const float_t res = st.M1.cg( a_red, xa, tol, 4000, it );
    std::vector< float_t > araw;
    st.dof.expand_sol( c.n_edge, drop_t::compact, xa,
                araw );
    dat_3d_t< float_t > ah;
    ah = v.a;
    ah.dat = st.a_h.data(  );
    for( int e = 0; e < c.n_edge; ++ e )
    {
        int   a_( 0 );
        idx_t nd( 0 );
        c.edge_key( e, a_, nd );
        ah.at( nd )[ a_ ] = araw[ std::size_t( e ) ];
    }
    write_arr( st.a_h.size(  ), sizeof( float_t ) );
    dev.cp( v.a.dat, st.a_h.data(  ), st.a_h.size(  ) );
    return res;
}

////////////////////////////////////////////////////////////
//  The two invariants the matrix-free backend must satisfy
//  before a step is allowed to solve with it.
//
//  ( 1 ) Level by level, `A_l x` from the aggregated
//  per-cell
//  blocks must be `Sl[l] x` from the host Galerkin product
//  the
//  assembled path solves. The two are the same operator up
//  to
//  the floating-point summation order, so anything above
//  that
//  means the aggregation plan and the prolongation disagree
//  --
//  and then nothing downstream can be trusted.  Level 0 is
//  checked too:  there the device applies the per-step cell
//  blocks and the host the assembled M1 + dt K.
//
//  ( 2 ) One V-cycle on a test residual must contract it.
//  The
//  band is 0.5, not 1.0: "it contracts at all" is too weak
//  a
//  claim for a preconditioner the outer loop then relies
//  on.
//  Across the meshes this line runs the contraction lands
//  between 2.7e-03 and 2.7e-01, so 0.5 is a tripwire, not a
//  tuning knob.
//
//  Both are enforced by throwing, not by printing: a wrong
//  aggregation or a non-contracting cycle only shows up as
//  an
//  iteration count in some caller's output otherwise.
//
//  The NUMBERS a human reads -- the per-level ladder,  the
//  Galerkin image, the smoother's lambda -- are NOT printed
//  here. They are a diagnostic, they cost a device
//  read-back
//  of lam,  and they go to the optional audit hook.
//  measure_hierarchy( ) measures the two scalars and hands
//  them to that report;  assert_hierarchy( ) throws if
//  either is out of band.
__host__ void driver_t::measure_hierarchy
( device::base_t & dev, const hier_t & h,
  const std::vector< op_lvl_t > & op, mf_t & mf,
  type::float2_t & worst_agg, type::float2_t & contraction )
{
    const int n_max = mf.lv[ 0 ].n_compact;
    worst_agg   = 0.;
    contraction = 0.;
    float_t * px = ( float_t * ) dev.f_malloc
                 ( sizeof( float_t ) * size_t( n_max ) );
    float_t * py = ( float_t * ) dev.f_malloc
                 ( sizeof( float_t ) * size_t( n_max ) );
    for( int l = 0; l < mf.n_lvl; ++ l )
    {
        const int n = mf.lv[ l ].n_compact;
        std::vector< float_t > xh( size_t( n ), 0. );
        for( int i = 0; i < n; ++ i )
        {
            xh[ size_t( i ) ]
                = float_t( std::sin( 0.7321 * type::float2_t( i + 1 ) ) );
        }
        dev.f_cp( px, xh.data(  ), sizeof( float_t ) * size_t( n ) );
        dev.f_mset( py, 0, sizeof( float_t ) * size_t( n ), nullptr );
        mf.apply( l, px, py );
        std::vector< float_t > yd( size_t( n ), 0. );
        dev.f_cp( yd.data(  ), py, sizeof( float_t ) * size_t( n ) );
        std::vector< float_t > yh( size_t( n ), 0. );
        op[ size_t( l ) ].A.mul( xh, yh );
        type::float2_t nd( 0. ), nh( 0. );
        for( int i = 0; i < n; ++ i )
        {
            const type::float2_t d = type::float2_t( yd[ size_t( i ) ] )
                           - type::float2_t( yh[ size_t( i ) ] );
            nd += d * d;
            nh += type::float2_t( yh[ size_t( i ) ] )
                * type::float2_t( yh[ size_t( i ) ] );
        }
        const type::float2_t rel = std::sqrt( nd / ( nh > 0. ? nh : 1. ) );
        if( !( rel <= worst_agg ) )   // NaN-aware
        {
            worst_agg = rel;
        }
    }
    //  --- the cycle itself: one V-cycle on a test residual
    //  must contract it.  v2 = A( B r ),  so
    //  | r - v2 | / | r | is the one-cycle contraction.
    {
        const int n = mf.lv[ 0 ].n_compact;
        std::vector< float_t > rh( size_t( n ), 0. );
        std::vector< float_t > ah( size_t( n ), 0. );
        for( int i = 0; i < n; ++ i )
        {
            rh[ size_t( i ) ]
                = float_t( std::cos( 0.3771 * type::float2_t( i + 1 ) ) );
        }
        dev.f_cp( px, rh.data(  ), sizeof( float_t ) * size_t( n ) );
        const float_t * pz = mf.cycle_apply( 0, px );
        dev.f_mset( py, 0, sizeof( float_t ) * size_t( n ), nullptr );
        mf.apply( 0, pz, py );
        dev.f_cp( ah.data(  ), py, sizeof( float_t ) * size_t( n ) );
        type::float2_t nd( 0. ), nh( 0. );
        for( int i = 0; i < n; ++ i )
        {
            const type::float2_t d = type::float2_t( rh[ size_t( i ) ] )
                           - type::float2_t( ah[ size_t( i ) ] );
            nd += d * d;
            nh += type::float2_t( rh[ size_t( i ) ] ) * type::float2_t( rh[ size_t( i ) ] );
        }
        contraction = std::sqrt( nd / ( nh > 0. ? nh : 1. ) );
    }
    dev.f_free( px );
    dev.f_free( py );
    //  the optional report, with the contraction this
    //  function
    //  measured ( the report never runs the cycle twice )
    if( p_audit != nullptr )
    {
        p_audit( p_audit_ctx, dev, h, op, mf, contraction );
    }
    return;
};

__host__ void driver_t::assert_hierarchy
( const type::float2_t & worst_agg,
  const type::float2_t & contraction,
  const type::float2_t & contract_band )
{
    //  The operator entries are stored in float_t.  At single
    //  precision the device-vs-host relative mismatch sits on
    //  the FP32 round-off floor (~1e-7), so the band scales
    //  with the storage precision; 1e-5 still catches a real
    //  aggregation error (which is O(1), not round-off).
    const type::float2_t agg_band
        = sizeof( type::float_t ) == sizeof( float )
        ? type::float2_t( 1.e-5 ) : type::float2_t( 1.e-10 );
    if( !( worst_agg <= agg_band ) )
    {
        std::printf( "CXX mf-agg FAIL :  the worst per-level"
                     " operator mismatch is %.3e\n", worst_agg );
        throw std::runtime_error
            ( "mhd_ee::ni::edge_mg:  mf_t:  the device per-level"
              " operator does not match the assembled one;"
              " refusing to solve with it." );
    }
    if( !( contraction <= contract_band ) )
    {
        std::printf( "CXX mf-cyc FAIL :  one V-cycle contracts"
                     " by only %.3e ( the band is %.3e )\n",
                     contraction, contract_band );
        throw std::runtime_error
            ( "mhd_ee::ni::edge_mg:  mf_t:  one V-cycle does not"
              " contract;  refusing to solve with it." );
    }
    return;
};

__host__ void driver_t::check_hierarchy
( device::base_t & dev, const hier_t & h,
  const std::vector< op_lvl_t > & op, mf_t & mf )
{
    type::float2_t worst_agg = 0.;
    type::float2_t contraction = 0.;
    measure_hierarchy( dev, h, op, mf, worst_agg,
                       contraction );
    assert_hierarchy( worst_agg, contraction );
    return;
};

//////////////////////////////////////////////////////////
//  The cycle settings of one block.  ee_n_smooth and
//  ee_coarse_iter decide whether its V-cycle contracts,
//  and what it needs is a property of the block:  a cycle
//  that contracts on a wedge of 8 x 16 x 32 cells fails on
//  a block two cells thick,  on one resolved twice as far,
//  and on one with more cells along phi ( phi is never
//  coarsened,  so the coarsest level keeps them all ).  A
//  par file that leaves one of the two out therefore gets
//  no number that is right for some other block:  on its
//  first step the block walks a short ladder and keeps the
//  first pair whose cycle contracts.  The ladder starts at
//  four sweeps and the smallest cap and raises the cap
//  before the sweeps:  a cap costs iterations of a small
//  system on the coarsest level only,  a sweep costs on
//  every level.
//  The cap goes from the smallest to the largest value in
//  one step:  a cap in between passes the check on a thin
//  block while the outer solve over a grid of such blocks
//  then creeps,  and the largest makes the coarse solve
//  exact to its tolerance wherever the coarsest level is
//  small.  Four sweeps first because two pass the check on
//  blocks where the outer solve then stalls or creeps ( a
//  coarse solve cut off after two iterations is not one
//  fixed linear preconditioner ).  A value the par file
//  gives is kept.  When no pair contracts the last one
//  stays built,  and the caller's assertion reports it.
__host__ void driver_t::choose_cycle
( device::base_t & dev, const hier_t & h,
  const std::vector< op_lvl_t > & op, const par_t & par,
  const float_t & dt,
  type::float2_t & worst_agg, type::float2_t & contraction )
{
    const bool free_s  = ! par.ee_n_smooth_set;
    const bool free_ci = ! par.ee_coarse_iter_set;
    //  `ee_n_smooth` counts the sweeps of a side of a level
    //  ( V( k, k ) ). The ladder runs over sweep counts:
    //  the
    //  shipped default is 16 -- the V-cycle the keys used
    //  to
    //  produce when the number was squared --  and a block
    //  that needs more goes up to 48.
    const int s0     = free_s ? 16 : par.ee_n_smooth;
    const int n_s    = free_s ? 3 : 1;
    const int ci_ladder[ 2 ]
        = { free_ci ? 2 : par.ee_coarse_iter, 30 };
    const int n_ci   = free_ci ? 2 : 1;
    for( int is = 0; is < n_s; ++ is )
        for( int ic = 0; ic < n_ci; ++ ic )
        {
            st.mf.free(  );
            st.mf.n_smooth    = s0 + 16 * is;
            st.mf.coarse_iter = ci_ladder[ ic ];
            st.mf.coarse_tol  = par.ee_coarse_tol;
            st.mf.dbg         = par.ee_dbg;
            st.mf.build( dev, h, n_th_lim );
            st.mf.refill( ( const cell_blk_t * ) st.p_blk,
                          dt );
            measure_hierarchy( dev, h, op, st.mf,
                               worst_agg, contraction );
            if( contraction <= type::float2_t( par.ee_contract_band ) )
                return;
        }
    return;
};

__host__ int driver_t::n_smooth( void ) const
{
    return st.mf.n_smooth;
};

__host__ int driver_t::coarse_iter( void ) const
{
    return st.mf.coarse_iter;
};

////////////////////////////////////////////////////////////
//  Install an optional hierarchy report. The driver keeps
//  the
//  pointer and calls it from check_hierarchy( ).

__host__ void driver_t::audit( void * ctx, hier_audit_t fn )
{
    p_audit_ctx = ctx;
    p_audit     = fn;
    return;
};

//////////////////////////////////////////////////////////
//  The meter,  the state's lifetime,  and the mirrors

__host__ void driver_t::read_arr
( const std::size_t & n, const std::size_t & el )
{
    if( tr_on )
    {
        ++ tr_n_read;
        tr_b_read += int( n * el );
    }
    return;
};

__host__ void driver_t::write_arr
( const std::size_t & n, const std::size_t & el )
{
    if( tr_on )
    {
        ++ tr_n_write;
        tr_b_write += int( n * el );
    }
    return;
};

__host__ void driver_t::traffic
( int & n_read, int & n_write, int & b_read,
  int & b_write ) const
{
    n_read  = tr_n_read;
    n_write = tr_n_write;
    b_read  = tr_b_read;
    b_write = tr_b_write;
    return;
};

__host__ bool driver_t::traffic_on(  ) const
{
    return tr_on;
};

__host__ void driver_t::release( device::base_t & dev )
{
    for( auto * p : { & st.p_blk, & st.p_lat, & st.p_gr, & st.p_xc } )
    {
        if( * p != nullptr )
        {
            dev.f_free( * p );
            * p = nullptr;
        }
    }
    if( st.mf_ready )
    {
        st.mf.free(  );
        st.mf_ready = false;
    }
    if( st.mf_m1_ready )
    {
        st.mf_m1.free(  );
        st.mf_m1_ready = false;
    }
    if( st.tail_ready )
    {
        st.rep_dev.free( dev );
        st.wb.free( dev );
        st.wb0.free( dev );
        if( st.p_rep_old != nullptr )
        {
            dev.f_free( st.p_rep_old );
            st.p_rep_old = nullptr;
        }
        if( st.p_rep_new != nullptr )
        {
            dev.f_free( st.p_rep_new );
            st.p_rep_new = nullptr;
        }
        st.tail_ready = false;
    }
    st.built = false;
    return;
};

__host__ driver_t::driver_t(  )
{
    tr_on = false;
    tr_n_read = 0;
    tr_n_write = 0;
    tr_b_read = 0;
    tr_b_write = 0;
    p_dev = nullptr;
    p_audit_ctx = nullptr;
    p_audit = nullptr;
    dt_ = 0.;
    per_[ 0 ] = false;
    per_[ 1 ] = false;
    per_[ 2 ] = false;
    wall_on_ = false;
    return;
};

__host__ driver_t::~driver_t(  )
{
    //  The solver's finalize( ) frees through free( ) while
    //  the
    //  device is alive; this is the guard for a driver that
    //  is
    //  destroyed without it.
    if( p_dev != nullptr )
    {
        release( * p_dev );
    }
    return;
};

__host__ void driver_t::free(  )
{
    if( p_dev != nullptr )
    {
        release( * p_dev );
    }
    return;
};

//  Read-only handles on the step state's host mirrors.  The
//  step never calls this: a caller that wants to prove a
//  step
//  touched no host mirror poisons them, runs one step, and
//  asserts they are untouched.

__host__ void driver_t::mirror
( const int & what, void ** pp, int & n, int & on_dev )
{
    void *  p[ 9 ]
    { st.blk_h.data( ), st.lat_h.data( ), st.eta_h.data( ),
      st.a_h.data( ), st.bf_h.data( ), st.far.data( ),
      nullptr,
      st.mf.lv.empty( ) ? nullptr : st.mf.lv[ 0 ].p_x, nullptr };
    int     m[ 9 ]
    { int( st.blk_h.size( ) ), int( st.lat_h.size( ) ),
      int( st.eta_h.size( ) ), int( st.a_h.size( ) ),
      int( st.bf_h.size( ) ), int( st.far.size( ) ),
      0,
      st.mf.lv.empty( ) ? 0 : st.mf.lv[ 0 ].n_compact, 0 };
    const int k = ( what >= 0 && what <= 7 ) ? what : 8;
    * pp = p[ k ];
    n = m[ k ];
    on_dev = ( k == 7 ) ? 1 : 0;
    return;
};

////////////////////////////////////////////////////////////
//  The seven phases of one step

//  ---- 0. one allocation per shape
__host__ void driver_t::_allocate
( device::base_t & dev, const view_t & v, const cplx_t & c )
{
    const int ne = c.n_edge;
    const int nc = c.n_cell;
    const int nf = c.n_face;
    if( st.built && st.n_edge == ne && st.n_cell == nc )
    {
        return;
    }
    release( dev );
    st.cx     = c;
    st.n_edge = ne;
    st.n_cell = nc;
    st.n_face = nf;
    st.p_blk = dev.f_malloc( sizeof( cell_blk_t ) * std::size_t( nc ) );
    st.p_lat = dev.f_malloc( sizeof( float2_t ) * std::size_t( nc ) * 6 );
    st.p_gr  = dev.f_malloc( sizeof( float2_t ) * std::size_t( nc ) * 18 );
    st.p_xc  = dev.f_malloc( sizeof( float2_t ) * std::size_t( nc ) * 3 );
    st.blk_h.resize( std::size_t( nc ) );
    st.a_h.resize( std::size_t( v.a.n_ctot ) );
    st.bf_h.resize( std::size_t( v.bf.n_ctot ) );
    st.eta_h.resize( std::size_t( v.eta.n_ctot ) );
    st.far.assign( std::size_t( nc ) * 6, 0. );
    st.built = true;
    return;
};

//  ---- 1. the eta lattice,  on the device
__host__ void driver_t::_lattice
( device::base_t & dev, const view_t & v )
{
    eta_lat_t::launch
        ( dev, v.geo, v.eta, ( float2_t * ) st.p_lat, n_th_lim );
    return;
};

//  ---- 2. the sub-cell gradient
__host__ void driver_t::_gradient
( device::base_t & dev, const geo_sph_t & g, const cplx_t & c,
  float2_t *& p_deta, float2_t *& p_xc )
{
    eta_grad_t::launch( dev, g, c, ( const float2_t * ) st.p_lat,
                        ( float2_t * ) st.p_gr, n_th_lim );
    eta_xc_t::launch
        ( dev, g, c.n, ( float2_t * ) st.p_xc, n_th_lim );
    p_deta = ( float2_t * ) st.p_gr;
    p_xc   = ( float2_t * ) st.p_xc;
    return;
};

//  ---- 3. the blocks,  assembled on the device
//
//  A matrix-free step with the device
//  write-back consumes them IN PLACE: level 0 reads them as
//  they are and every coarse level aggregates them.  The
//  read-back below therefore happens ONCE,  when the device
//  hierarchy is extracted from the assembled one,  not once
//  per step.
//
//  The matrix-free step's DEVICE TAIL is defined for both
//  write-back modes. Mode 1 forms a consistent-M1
//  constitutive
//  EMF; mode 0 forms the strong eta-J EMF. Both update bf
//  by
//  the same incidence channel, and neither copies an array.
__host__ void driver_t::_blocks
( device::base_t & dev, const geo_sph_t & g, const cplx_t & c,
  const float2_t * p_deta, const float2_t * p_xc )
{
    cells_dev_eta< geo_sph_t >
        ( dev, g, c, ( const float2_t * ) st.p_lat, p_deta, p_xc,
          ( cell_blk_t * ) st.p_blk, nullptr );
    //  The ONE read-back: the build step needs the host
    //  blocks
    //  for the reference operator of the G-AGG check ( and
    //  for
    //  nothing else ).  Every later step skips this.
    if( ! st.mf_ready )
    {
        read_arr( std::size_t( c.n_cell ), sizeof( cell_blk_t ) );
        dev.cp( st.blk_h.data(  ), ( const cell_blk_t * ) st.p_blk,
                std::size_t( c.n_cell ) );
    }
    return;
};

//  ---- 4a. the operator: ONE matrix-free hierarchy, built
//  ONCE.
//
//  That build is the only place the prolongation operators
//  and the 2:1 cell hierarchy are defined,  so reading the
//  TOPOLOGY off it is cheaper and much safer than deriving
//  it
//  a second time.  What it also
//  leaves behind is the numbering ( keep / comp ) and the
//  level-0 M1, which is all the matrix-free backend needs
//  to
//  build its own device hierarchy.  After this block the
//  assembled operator exists only for setup-time jobs:  the
//  representation IN ( 4b ),  and the G-AGG invariant.
__host__ void driver_t::_build
( device::base_t & dev, view_t & v, const par_t & par,
  const geo_sph_t & g, const geo_t & geo_h, const cplx_t & c,
  const bool ( & per )[ 3 ], const float_t & dt )
{
    const idx_t n = v.geo.n_ceff;
    const int cdir[ 3 ] = { ( par.ee_coarsen & 1 ) ? 1 : 0,
                            ( par.ee_coarsen & 2 ) ? 1 : 0,
                            ( par.ee_coarsen & 4 ) ? 1 : 0 };
    hier_t h;
    h.site_major = 1;
    h.bc_edge    = par.bc_edge;
    h.build( n, per, cdir, par.ee_nlevel,
             g.pole_lo, g.pole_hi,
             wall_on_ ? wall_ : nullptr );
    st.dof.keep      = h.L[ 0 ].dof.keep;
    st.dof.comp      = h.L[ 0 ].dof.comp;
    st.dof.n_compact = h.L[ 0 ].dof.n_compact;
    std::vector< op_lvl_t > op;
    op_lvl_t::build( h, st.blk_h.data(  ), dt, op );
    st.M1 = op[ 0 ].M1;
    //  The hierarchy, refilled so that the check sees what
    //  a
    //  step sees, with the cycle settings the par file gave
    //  or this block chose;  then the two invariants.
    type::float2_t worst_agg = 0.;
    type::float2_t contraction = 0.;
    choose_cycle( dev, h, op, par, dt, worst_agg,
                  contraction );
    assert_hierarchy( worst_agg, contraction,
                      type::float2_t( par.ee_contract_band ) );
    //  The constitutive EMF's hierarchy: the SAME topology
    //  and
    //  the same level numbering, but refilled with dt = 0,
    //  so
    //  its operator is exactly M1. M1 does not change
    //  between
    //  steps,  so this is the only refill it ever needs.
    st.mf_m1.n_smooth    = st.mf.n_smooth;
    st.mf_m1.coarse_iter = st.mf.coarse_iter;
    st.mf_m1.coarse_tol  = par.ee_coarse_tol;
    st.mf_m1.dbg         = par.ee_dbg;
    st.mf_m1.build( dev, h, n_th_lim );
    st.mf_m1.refill( ( const cell_blk_t * ) st.p_blk,
                     float_t( 0. ) );
    st.mf_m1_ready = true;
    //  The representation IN ( M1 a = M12 bf ) and the
    //  DEVICE
    //  TAIL.  Both need only the setup-time numbers.
    _bridge_in( dev, v, par, g, geo_h, c, per );
    _tail_setup( dev, v, par, g, geo_h );
    st.tail_ready = true;
    st.mf_ready   = true;
    return;
};

//  ---- 4b. the representation IN ( M1 a = M12 bf ).  A
//  restart from bf arrives with a zero edge state, so this
//  is
//  the one place that has to look at the host mirror of `a`
//  -- and it must run BEFORE the tail seeds rep_old from
//  the
//  incoming state, otherwise the first step's face
//  increment
//  counts the bridged state twice.
__host__ void driver_t::_bridge_in
( device::base_t & dev, const view_t & v, const par_t & par,
  const geo_sph_t & g, const geo_t & geo_h, const cplx_t & c,
  const bool ( & per )[ 3 ] )
{
    if( par.ee_a_bridge == 0 || st.bridge_done )
    {
        return;
    }
    read_arr( st.a_h.size(  ), sizeof( float_t ) );
    dev.cp( st.a_h.data(  ), v.a.dat, st.a_h.size(  ) );
    if( a_all_zero( st.a_h ) )
    {
        const float_t bridge_res
            = a_from_bf( dev, v, c, g, v.p_geo_h == nullptr
                                   ? v.geo : * v.p_geo_h, per,
                         float_t( par.ee_tol ) );
        if( bridge_res > 10 * par.ee_tol )
        {
            throw std::runtime_error
            ( "edge_mg:  bf -> a representation-in did not"
              " converge" );
        }
    }
    st.bridge_done = true;
    return;
};

//  ---- 4c. the DEVICE TAIL.  The face write-back needs a
//  per-face table ( owner cell, face-local side, owner
//  area,
//  degenerate mask ), all geometry: rebuilding the per-cell
//  areas every step is pure waste,  so the table is built
//  here, once. Mode 1 forms its EMF from the edge state, so
//  there is no representation cache any more;  mode 0's own
//  table ( the cell -> edge CSR ) is built alongside.
__host__ void driver_t::_tail_setup
( device::base_t & dev, view_t & v, const par_t & par,
  const geo_sph_t & g, const geo_t & geo_h )
{
    const idx_t n = v.geo.n_ceff;
    const cplx_t & c = st.cx;
    const int nc = c.n_cell;
    st.rep_dev.ensure( dev, c, n_th_lim );
    st.rep_dev.dbg = par.ee_dbg;
    for( int ic = 0; ic < nc; ++ ic )
    {
        int q0, r0, q1, r1;
        utils::divmod( q0, r0, ic, int( n[ 0 ] ) );
        utils::divmod( q1, r1, q0, int( n[ 1 ] ) );
        const idx_t i( r0, r1, q1 );
        float2_t ar[ 6 ];
        face_areas( g, i, ar );
        for( int s_ = 0; s_ < 6; ++ s_ )
        {
            st.far[ std::size_t( ic ) * 6 + s_ ]
                = float_t( ar[ s_ ] );
        }
    }
    st.wb.setup( dev, geo_h, c, st.far.data(  ), v.bf );
    //  Mode 0's own table:  the cell -> edge CSR ( so the
    //  accumulation order is the host's ), the cached d1
    //  face
    //  rows and the wall-edge mask.
    st.wb0.setup( dev, geo_h, c, st.far.data(  ),
                   v.a, v.bf );
    //  Mode 1 no longer caches a representation: the
    //  write-back
    //  forms its EMF from the edge state ( the constitutive
    //  projection ), so there is no M2 solve per step and
    //  no
    //  rep_old to seed. `st.p_rep_old` / `st.p_rep_new`
    //  stay
    //  null; the rep kernels are still exercised by the K6
    //  gate.
    return;
};

//  ---- 5. the right-hand side of the edge solve.  The
//  cell blocks are already on the device ( phase 3 );  the
//  coarse side of the V-cycle is refreshed from them and
//  the right-hand side is M1 applied to the gathered edge
//  state.  The solve itself spans the blocks of the rank
//  ( multiblock/mb_driver.h ).
__host__ void driver_t::edge_rhs
( device::base_t & dev, view_t & v, const float_t & dt )
{
    ( void ) dev;
    st.mf.refill( ( const cell_blk_t * ) st.p_blk, dt );
    st.mf.gather( v.a, st.mf.lv[ 0 ].p_z );
    st.mf.rhs_m1( st.mf.lv[ 0 ].p_z, st.mf.lv[ 0 ].p_b );
    return;
};

//  ---- 6a. the solution of the edge solve,  expanded
//  onto the edge field.
__host__ void driver_t::expand
( device::base_t & dev, view_t & v )
{
    ( void ) dev;
    st.mf.expand( v.a, st.mf.lv[ 0 ].p_x, nullptr );
    return;
};

//  ---- 6b. the right-hand side of the constitutive EMF
//  ( write-back mode 1 ).  The EMF of the step's edge
//  state is solved in the SAME mass-matrix metric the
//  implicit solve uses,
//
//      M1 E = M12^T ( eta J flux ),
//
//  and the face write-back then adds
//  bf += -dt d1( E ) / geo.surface.  The CT flux
//  increment is a discrete curl,  so `d2 d1 = 0` keeps
//  div B exact for ANY eta;  the Hodge star lives in the
//  CONSTITUTIVE law ( flux -> edge 1-form ) and never
//  touches the CT state directly.  The solve reuses this
//  step's hierarchy refilled at dt = 0,  whose operator is
//  exactly M1,  so the constitutive projection is
//  consistent to O( h^2 ) instead of the row-sum lumping's
//  first order.  It spans the blocks of the rank as well.
__host__ void driver_t::emf_rhs
( device::base_t & dev, view_t & v )
{
    dev.f_mset( st.mf_m1.lv[ 0 ].p_b, 0,
                sizeof( float_t )
                * std::size_t( st.mf_m1.lv[ 0 ].n_compact ),
                nullptr );
    st.wb0.emf_rhs( dev, ( const cell_blk_t * ) st.p_blk,
          ( const int * ) st.mf_m1.lv[ 0 ].p_keep,
          ( const int * ) st.mf_m1.lv[ 0 ].p_comp,
          v.a, ( const float2_t * ) st.p_lat,
          st.mf_m1.lv[ 0 ].p_b, n_th_lim );
    return;
};

//  ---- 6c. the solution of the constitutive EMF solve,
//  packed for the face write-back.
__host__ void driver_t::emf_pack
( device::base_t & dev, const par_t & par )
{
    st.wb0.emf_pack( dev, ( const int * ) st.mf_m1.lv[ 0 ].p_keep,
          ( const int * ) st.mf_m1.lv[ 0 ].p_comp,
          par.bc_edge, st.mf_m1.lv[ 0 ].p_x,
          st.wb0.p_eemf, n_th_lim );
    return;
};

//  ---- 6d. write-back mode 0,  the shipped default:  the
//  EMF of the strong -dt d1( eta J ) increment.  The cells
//  around an edge on a block face lie in two blocks,  so
//  the block sums its own  ( 6d )  and takes the mean over
//  the blocks  ( global_solve_t::emf0_average ),  which
//  emf0_pack turns into its EMF,  made regular on the
//  polar rings of the block.  A ring cut by block faces is
//  averaged over its blocks by the step over the blocks
//  before the faces are updated.
__host__ void driver_t::emf0_part
( device::base_t & dev, view_t & v )
{
    st.wb0.emf0_part( dev, st.wb, v.a,
          ( const float2_t * ) st.p_lat, n_th_lim );
    return;
};

__host__ float_t * driver_t::emf0_acc(  )
{
    return st.wb0.p_ee;
};

__host__ float_t * driver_t::emf0_n(  )
{
    return st.wb0.p_en;
};

__host__ void driver_t::emf0_pack
( device::base_t & dev, const par_t & par,
  const float_t * p_x )
{
    st.wb0.emf0_pack( dev, par.bc_edge, p_x, st.wb0.p_ee, n_th_lim );
    return;
};

//  ---- the polar groups of the write-back.  The table is
//  the tail's;  these only read it and move one scalar per
//  group,  a host read the step over the blocks needs to
//  average a ring over its blocks.  `mode` picks the EMF:
//  1 the packed constitutive EMF,  0 the strong one.
__host__ int driver_t::pole_n(  ) const
{
    return st.wb0.n_pole_grp;
};

__host__ int driver_t::pole_side( const int & g ) const
{
    return st.wb0.pole_side.at( std::size_t( g ) );
};

__host__ int driver_t::pole_node( const int & g ) const
{
    return st.wb0.pole_node.at( std::size_t( g ) );
};

__host__ int driver_t::pole_size( const int & g ) const
{
    return st.wb0.pole_ptr.at( std::size_t( g ) + 1 )
         - st.wb0.pole_ptr.at( std::size_t( g ) );
};

__host__ int driver_t::pole_edge( const int & q ) const
{
    return st.wb0.pole_edge.at( std::size_t( q ) );
};

__host__ int driver_t::pole_begin( const int & g ) const
{
    return st.wb0.pole_ptr.at( std::size_t( g ) );
};

__host__ int driver_t::comp( const int & e ) const
{
    return st.dof.comp.at( std::size_t( e ) );
};

__host__ float_t driver_t::pole_mean
( const int & g, const int & mode ) const
{
    const float_t * p_e = mode == 1 ? st.wb0.p_eemf
                                    : st.wb0.p_ee;
    float_t m = float_t( 0. );
    p_dev->cp( & m, p_e + std::size_t( st.wb0.pole_edge.at(
                 std::size_t( st.wb0.pole_ptr.at(
                     std::size_t( g ) ) ) ) ), 1 );
    return m;
};

__host__ void driver_t::pole_set
( device::base_t & dev, const float_t * p_val,
  const int & mode, const signed char * p_sel )
{
    st.wb0.pole_set( dev, p_val,
          mode == 1 ? st.wb0.p_eemf : st.wb0.p_ee, n_th_lim,
          p_sel );
    return;
};

//  ---- 6e. the device tail:  the face write-back on the
//  arrays the step already owns,  from the EMF of the
//  step's mode.  Nothing here returns to the host.
__host__ void driver_t::_tail
( device::base_t & dev, view_t & v, const par_t & par,
  const float_t & dt, solve_stat_t & out )
{
    ( void ) out;
    const float_t * p_e = par.ee_writeback == 1
                        ? st.wb0.p_eemf : st.wb0.p_ee;
    st.wb0.face_inc( dev, st.wb, v.bf, p_e, dt, n_th_lim );
    return;
};

__host__ void driver_t::finish_legacy
( device::base_t & dev, view_t & v, const par_t & par )
{
    st.wb0.writeback0( dev, st.wb, v.bf, v.a,
          ( const float2_t * ) st.p_lat, dt_, par.bc_edge,
          n_th_lim );
    return;
};

//////////////////////////////////////////////////////////
//  The assembly of one step.

__host__ void driver_t::prepare
( device::base_t & dev, view_t & v, const par_t & par,
  const mesh::tree_t * tree,
  const mesh::region_logic_t * reg )
{
    p_dev = & dev;
    n_th_lim = par.ee_thread_limit > 0
             ? par.ee_thread_limit : real_vec_t::n_th_lim_def;
    tr_on = true;
    tr_n_read  = 0;
    tr_n_write = 0;
    tr_b_read  = 0;
    tr_b_write = 0;
    //  Host-side geometry:  the policy's tables are host
    //  pointers, so every host call ( face areas, pole
    //  flags,
    //  the write-back tables ) must see the HOST geo -- the
    //  device one is for the kernels only.
    if( v.p_geo_h == nullptr && ! ( v.geo.is_uniform[ 0 ]
                                 && v.geo.is_uniform[ 1 ] ) )
    {
        throw std::runtime_error
        ( "edge_mg:  a stretched block needs the host geo in the view"
          " ( view.p_geo_h );  the device copy carries device tables." );
    }
    const mesh::geo_t & geo = v.p_geo_h == nullptr
                            ? v.geo : * v.p_geo_h;
    const idx_t n = geo.n_ceff;
    wall_on_ = false;
    for( int a = 0; a < 3; ++ a )
    {
        wall_[ a ][ 0 ] = 0;
        wall_[ a ][ 1 ] = 0;
    }
    if( tree != nullptr && reg != nullptr )
    {
        //  The rule of a block grid:  periodic only where
        //  the block is alone, walls on its physical faces.
        for( int a = 0; a < 3; ++ a )
        {
            const bool alone = a >= tree->n_dim
                || ( ( int ) tree->reg_max[ a ]
                     << reg->level ) == 1;
            per_[ a ] = alone
                && ! geo.phybnd_flag[ a ][ 0 ]
                && ! geo.phybnd_flag[ a ][ 1 ];
            for( int s = 0; s < 2; ++ s )
                wall_[ a ][ s ]
                    = geo.phybnd_flag[ a ][ s ] ? 1 : 0;
        }
        wall_on_ = true;
    }
    else
    {
        //  The rule of a mesh of one block.
        for( int a = 0; a < 3; ++ a )
        {
            per_[ a ] = ! ( geo.phybnd_flag[ a ][ 0 ]
                         || geo.phybnd_flag[ a ][ 1 ] );
        }
    }
    geo_sph_t g;
    if( ! geo_sph_t::from( geo, v.geo, g ) )
    {
        throw std::runtime_error
        ( "edge_mg:  ee_solve needs a ( r, theta ) spherical block;"
          " the cartesian policy has no mu parameterisation yet." );
    }
    cplx_t c;
    build_complex( c, geo, n, per_,
                   wall_on_ ? wall_ : nullptr );
    dt_ = float_t( v.dt );
    _allocate( dev, v, c );
    _lattice( dev, v );
    float2_t * p_deta( nullptr );
    float2_t * p_xc( nullptr );
    if( par.subcell )
    {
        _gradient( dev, g, c, p_deta, p_xc );
    }
    _blocks( dev, g, c, p_deta, p_xc );
    if( ! st.mf_ready )
    {
        _build( dev, v, par, g, geo, c, per_, dt_ );
    }
    return;
};

//////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////
//  The write-back of one step.

__host__ void driver_t::finish
( device::base_t & dev, view_t & v, const par_t & par,
  solve_stat_t & out )
{
    _tail( dev, v, par, dt_, out );
    if( par.ee_verb > 0 )
    {
        std::printf
            ( "EE1 m=5 it=%d n_red=%d n_comm=%d res=%.3e"
              "  emf it=%d res=%.3e"
              "  ( ne %d,  nc %d )\n",
              std::min( out.it, par.ee_iter ), out.n_red,
              out.n_comm, out.res, out.emf_it, out.emf_res,
              st.n_edge, st.n_cell );
    }
    tr_on = false;
    return;
};

};    // namespace mhd_ee::ni::edge_mg
