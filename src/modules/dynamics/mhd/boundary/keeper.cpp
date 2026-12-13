#include "keeper.h"
#include "../../../../utilities/mapping/mapping.h"

namespace dynamics::mhd::boundary
{

keeper_t::keeper_t(  )
{
    f_zeroed   = false;
    ghost_init = 0.0;
    enroll_phys< reflect_t<  > > ( "ref" );
    enroll_phys< outflow_t<  > > ( "out" );
    enroll_phys<    free_t<  > > ( "fre" );
    enroll_phys<    pole_t<  > > ( "pol" );
    enroll_phys<    axis_t<  > > ( "axs" );
    p_fixd = enroll_phys< fixed_t<  > > ( "fixd" );
    return;
};

void keeper_t::init( const input & args, mesh_t & mesh )
{
    ghost_init = args.get< type::float_t >
                 ( "boundary", "ghost_init", 0.0 );
    //  fixd: Dirichlet ghost state = the ambient medium.
    //  The
    //  boundary functors operate on the PRIMITIVE w, so the
    //  ghost is simply ( rho0, pre0, vel0, b0 ).
    {
        const auto rho0 = args.get< type::float2_t >
                        ( "init", "rho0", 0 );
        const auto pre0 = args.get< type::float2_t >
                        ( "init", "pre0", 0 );
        const auto vel0 = args.get< type::coord2_t >
                        ( "init", "vel0", 0 );
        const auto   b0 = args.get< type::coord2_t >
                        ( "init",  "b0", 0 );
        p_fixd->w_fix[ idx::rho ] = rho0;
        p_fixd->w_fix[ idx::ene ] = pre0;
        for( int n = 0; n < 3; ++ n )
        {
            p_fixd->w_fix[ idx::mom + n ] = vel0[ n ];
            p_fixd->b_fix[ n ]           =   b0[ n ];
        }
    }
    hydro::boundary::keeper_t::init( args, mesh );
    return;
};

void keeper_t::assign_phys( block_t & b, mesh_t & mesh )
{
    hydro::boundary::keeper_t::assign_phys( b, mesh );
    auto & mod( * p_mod );
    auto & geo
        ( mod.p_data( b.reg )->d(  )
               .derive< block_data_t >(  ).geo );
    for( int a = 0; a < 3; ++ a )
        for( int s = 0; s < 2; ++ s )
            geo.bnd_out[ a ][ s ] = false;
    for( auto & h : bnd_phys[ b.reg ] )
    {
        const int a( h.side / 2 );
        const int s( ( h.side & 1 ) );
        const bool adv
        (    dynamic_cast
             < const outflow_t<  > * >( h.p.get(  ) )
         || dynamic_cast
             < const free_t<  > * >( h.p.get(  ) ) );
        geo.bnd_out[ a ][ s ] = adv;
    }
    return;
};

void keeper_t::update( mesh_t & mesh )
{
    hydro::boundary::keeper_t::update( mesh );
    //  ee / ec edge-corner E and the flux arrays are read
    //  by
    //  calc_field before the first exchange on refined
    //  interfaces ( and a slot may have no writer at all );
    //  stale heap debris there drove the SMR annihilation.
    //  Zero them once at setup.  w is NOT zeroed: cons2prim
    //  owns it,  and the chemistry solver may read species
    //  slots from w before the first cons2prim pass.
    if( ! f_zeroed && bnd_comm.size(  ) > 0 )
    {
        f_zeroed = true;
        for( const auto & [ reg, h_map ] : bnd_comm )
            for( const auto & [ nb, h ] : h_map )
            {
                auto & bd ( h.p_d->d(  )
                    .derive< block_data_t >(  ) );
                auto & fld ( bd.fld );
                p_dev->f_mset
                    ( fld.ee.dat, 0, fld.ee.n_size, nullptr );
                p_dev->f_mset
                    ( fld.ec.dat, 0, fld.ec.n_size, nullptr );
                for( int a = 0; a < 3; ++ a )
                    p_dev->f_mset( bd.hyd.f[ a ].dat, 0,
                                   bd.hyd.f[ a ].n_size,
                                   nullptr );
                //  Non-ideal scratch ( e_dif / j_edge /
                //  heat ):
                //  zero at setup,  as ee / ec.
                if( fld_t::need_ni_ee )
                {
                    //  a_edge is state, not scratch: zero
                    //  only
                    //  on a fresh start; a restart reads it
                    //  from
                    //  the snapshot.
                    if( ! mesh.is_restart(  ) )
                        p_dev->f_mset( fld.a_edge.dat, 0,
                                       fld.a_edge.n_size,
                                       nullptr );
                    p_dev->f_mset( fld.eta_cc.dat, 0,
                                   fld.eta_cc.n_size,
                                   nullptr );
                }
                if( fld_t::need_ni )
                {
                    p_dev->f_mset( fld.e_dif .dat, 0,
                                   fld.e_dif .n_size,
                                   nullptr );
                    p_dev->f_mset( fld.j_edge.dat, 0,
                                   fld.j_edge.n_size,
                                   nullptr );
                    p_dev->f_mset( fld.heat  .dat, 0,
                                   fld.heat  .n_size,
                                   nullptr );
                }
                //  w / bf ghost-shell fill: no correct run
                //  reads
                //  them before the exchange writes them, so
                //  the
                //  physics must be invariant under this
                //  value.
                const auto fill_ghost =
                [ & ] ( const auto & arr )
                {
                    if( ! arr )
                        return;
                    const unsigned n_bl
                    ( ( arr.n_ctot + 255 ) / 256 );
                    p_dev->launch
                    ( ker_ghost_fill< std::decay_t
                      < decltype( arr ) > >,
                      dim3( n_bl ), dim3( 256 ), 0,
                      nullptr, arr,
                      ( typename std::decay_t
                        < decltype( arr ) > :: f_t )
                      ghost_init );
                    return;
                };
                fill_ghost( bd.hyd.w   );
                fill_ghost( bd.fld.bf  );
            }
        p_dev->sync_all_streams(  );
    }
    return;
};

bool keeper_t::desired_mode( const neighbor_t & nb )
{
    //  MHD's CT / E machinery reads edge and corner ghost
    //  cells, so mode 1 and mode 2 holders must be enrolled
    //  ( hydro enrolls faces only ); the offset_c-aware
    //  band
    //  math keeps mode 2 safe.
    return ( nb.mode < 3 );
};

void keeper_t::act_bnd( mesh_t & mesh, const int & step )
{
    hydro::boundary::keeper_t::act_bnd( mesh, step );
    for( auto & [ reg , v_pb ] : bnd_phys )
        for( auto & h : v_pb )
            h.launch( h,  -1 ) ;
    //  Then re-assert the thin-axis wrap slots ( the ghost
    //  fill above zeroes them ).
    for( auto & b : mesh )
    {
        auto & bd( p_mod->p_data( b.reg )->d(  )
                   .derive< block_data_t >(  ) );
        int n_t( 0 );
        for( int a = 0; a < 3; ++ a )
        {
            if( bd.geo.n_ceff[ a ] != 1 )
                continue;
            if(    bd.geo.phybnd_flag[ a ][ 0 ]
                || bd.geo.phybnd_flag[ a ][ 1 ] )
                continue;
            const int g( bd.geo.n_gh );
            n_t = std::max
                ( n_t, ( int( bd.geo.n_ceff
                              [ utils::mod3( a + 1 ) ] ) + 2 * g )
                     * ( int( bd.geo.n_ceff
                              [ utils::mod3( a + 2 ) ] ) + 2 * g ) );
        }
        if( n_t > 0 )
        p_dev->launch
        ( thin_axis_sync_k< std::remove_const_t
            < std::remove_reference_t
              < decltype( bd ) > > >,
          std::make_tuple
          ( dim3( ( n_t + 127 ) / 128 ), dim3( 128 ), 0 ),
          mesh.p_cyc->stream, bd );
    }
    p_dev->sync_all_streams(  );
    return;
};

};                     // namespace dynamics::mhd::boundary
