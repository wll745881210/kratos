#include "edge_mg_iface.h"
#include "edge_mg_dev_vec.h"
#include "edge_mg_driver.h"
#include "multiblock/mb_driver.h"

#include <cstdio>

#include "../../../../../../src/device/device.h"
#include "../../../../../../src/io/args/input.h"

////////////////////////////////////////////////////////////
//  Edge-centred implicit tensor diffusion:  the module
//  interface.
//
//  This TU is what a pgen links against:  the knobs
//  ( par_t ),  the solver's own state ( solver_t ) and the
//  one-shot divergence diagnostic.  The implicit step
//  itself -- every host action it has,  and the state it
//  keeps between steps -- lives in edge_mg_driver.h/.cpp
//  and
//  is reached through driver_t,  which solver_t owns.
//
//  No template on the block data and no device code here:
//  the pgen sees a plain C++ interface and the eta tensor
//  as
//  data.
//
//  The diagnostic leg exists,  allocates,  is switched by
//  [nonideal] ee_enable, and leaves the state
//  BIT-IDENTICAL.
//  The face-flux divergence printed here is a plumbing
//  check,
//  not a convergence test.

namespace mhd_ee::ni::edge_mg
{

__host__ par_t::par_t(  )
{
    enable     =    0;
    solve      =    0;      // 0 = divergence diagnostic only,  state untouched
    subcell    =    0;      // one tensor a cell
    ee_coarsen =    3;      // r and theta,  never phi
    ee_verb    =    0;
    ee_iter    =  100;
    ee_nlevel  =    8;
    ee_n_smooth =  16;      // sweeps of a side ( V( k, k ) )
    ee_n_smooth_set    = false;
    ee_coarse_iter_set = false;
    bc_edge    =   0;
    ee_writeback = 0;
    ee_dt      =   0.;
    ee_a_bridge =  0;
    ee_tol     = edge_mg_default_ee_tol;
    ee_emf_tol = float_t( 1e-4 );
    ee_coarse_iter = 2;
    ee_coarse_tol  = float_t( 1e-10 );
    ee_contract_band = float_t( 0.5 );
    ee_dbg     =    0;
    ee_thread_limit = 0;
    return;
};

__host__ void par_t::read( const input & args )
{
    enable     = args.get< int >
               ( "nonideal", "ee_enable", 0 );
    solve      = args.get< int >
               ( "nonideal", "ee_solve", 0 );
    subcell    = args.get< int >
               ( "nonideal", "ee_subcell", 0 );
    ee_nlevel  = args.get< int >
               ( "nonideal", "ee_nlevel", 8 );
    ee_n_smooth_set = args
        ( "nonideal", "ee_n_smooth", ee_n_smooth );
    bc_edge    = args.get< int >
               ( "nonideal", "bc_edge", 0 );
    ee_writeback = args.get< int >
               ( "nonideal", "ee_writeback", 0 );
    ee_dt      = args.get< type::float_t >
               ( "nonideal", "ee_dt", 0. );
    ee_a_bridge = args.get< int >
               ( "nonideal", "ee_a_bridge", 0 );
    if( ee_dt < 0. )
    {
        throw std::runtime_error
        ( "mhd_ee::ni::edge_mg:  ee_dt must be >= 0"
          " ( 0 = the cycle dt )." );
    }
    if( bc_edge < 0 || bc_edge > 2 )
    {
        throw std::runtime_error
        ( "mhd_ee::ni::edge_mg:  bc_edge must be"
          " 0, 1 or 2" );
    }
    if( ee_writeback < 0 || ee_writeback > 1 )
    {
        throw std::runtime_error
        ( "mhd_ee::ni::edge_mg:  ee_writeback must be"
          " 0 ( strong curl ) or 1"
          " ( constitutive EMF )" );
    }
    ee_coarsen = args.get< int >
               ( "nonideal", "ee_coarsen", 3 );
    ee_verb    = args.get< int >
               ( "nonideal", "ee_verb", 0 );
    ee_dbg     = args.get< int >
               ( "nonideal", "ee_dbg", 0 );
    ee_thread_limit = args.get< int >
               ( "nonideal", "ee_thread_limit", 0 );
    if( ee_thread_limit < 0 )
    {
        throw std::runtime_error
        ( "mhd_ee::ni::edge_mg:  ee_thread_limit must be >= 0"
          " ( 0 = the built-in default )." );
    }
    ee_iter    = args.get< int >
               ( "nonideal", "ee_iter", 100 );
    ee_tol     = args.get< type::float_t >
               ( "nonideal", "ee_tol",
                 edge_mg_default_ee_tol );
    ee_emf_tol = args.get< type::float_t >
               ( "nonideal", "ee_emf_tol", float_t( 1e-4 ) );
    if( ! ( ee_emf_tol > float_t( 0. ) ) )
    {
        throw std::runtime_error
        ( "mhd_ee::ni::edge_mg:  ee_emf_tol must be > 0." );
    }
    ee_coarse_iter_set = args
        ( "nonideal", "ee_coarse_iter", ee_coarse_iter );
    ee_coarse_tol = args.get< type::float_t >
               ( "nonideal", "ee_coarse_tol", float_t( 1e-10 ) );
    ee_contract_band = args.get< type::float_t >
               ( "nonideal", "ee_contract_band", float_t( 0.5 ) );
    if( ! ( ee_contract_band > float_t( 0. )
            && ee_contract_band < float_t( 1. ) ) )
        throw std::runtime_error
            ( "mhd_ee::ni::edge_mg:  ee_contract_band must be"
              " in (0,1)." );
    if( ee_coarse_iter < 1 )
    {
        throw std::runtime_error
        ( "mhd_ee::ni::edge_mg:  ee_coarse_iter must be >= 1"
          " ( it caps the nested PCG of the coarsest level )." );
    }
    if( ! ( ee_coarse_tol > float_t( 0. ) ) )
    {
        throw std::runtime_error
        ( "mhd_ee::ni::edge_mg:  ee_coarse_tol must be > 0." );
    }
    if( subcell != 0 && subcell != 1 )
    {
        throw std::runtime_error
        ( "mhd_ee::ni::edge_mg:  ee_subcell must be 0 or 1." );
    }
    return;
};

////////////////////////////////////////////////////////////
//  Driver

__host__ solver_t::solver_t(  )
{
    ready     = false;
    p_dmax    = nullptr;
    div_dmax  = 0;
    last_it   = 0;
    last_nred = 0;
    last_ncomm = 0;
    last_res  = 0.;
    p_mb      = nullptr;
    return;
};

__host__ solver_t::~solver_t(  )
{
    //  The device side is released by finalize( ), while
    //  the
    //  device is still alive;  this only reclaims the host
    //  object ( its own destructor guards the case where
    //  finalize was never called ).
    delete p_mb;
    p_mb = nullptr;
    return;
};

__host__ void solver_t::read( const input & args )
{
    par.read( args );
    return;
};

__host__ void solver_t::setup( device::base_t & dev )
{
    if( ready )
    {
        return;
    }
    p_dmax = dev.malloc< float_t >( 1, false );
    ready  = true;
    return;
};

__host__ void solver_t::step
( device::base_t & dev, const void * stream, view_t & v )
{
    ( void ) stream;
    if( ! par.enable )
    {
        return;
    }
    setup( dev );
    //  The step runs on the default stream;  the streams
    //  of the caller are joined at both ends of it.
    dev.sync_all_streams(  );
    if( par.solve )
    {
        //  a mesh of one block
        solve_stat_t ss;
        if( p_mb == nullptr )
            p_mb = new multiblock::mb_driver_t;
        p_mb->step( dev, v, par, ss );
        last_it    = ss.it;
        last_nred  = ss.n_red;
        last_ncomm = ss.n_comm;
        last_res   = ss.res;
        dev.sync_all_streams(  );
        return;
    }
    dev.f_mset( p_dmax, 0, sizeof( float_t ), nullptr );
    const idx_t n = v.geo.n_ceff;
    div_op_t dop;
    dop.v      = v;
    dop.p_dmax = p_dmax;
    dop.n0     = int( n[ 0 ] );
    dev.launch( ee_div_k< div_op_t >,
                std::make_tuple
                ( dim3( n[ 1 ], n[ 2 ], 1 ),
                  dim3( real_vec_t::n_div_th ), 0 ),
                nullptr, dop );
    dev.cp( &div_dmax, p_dmax, 1 );
    if( par.ee_verb > 0 )
    {
        std::printf
        ( "EE0 div|max = %.6e  ( n = %d %d %d )\n",
          float_t( div_dmax ), int( n[ 0 ] ),
          int( n[ 1 ] ), int( n[ 2 ] ) );
    }
    return;
};

__host__ void solver_t::step
( device::base_t & dev, std::vector< view_t > & v,
  const std::vector< mesh::region_logic_t > & reg,
  const mesh::tree_t & tree, comm::base_t * p_com )
{
    if( ! par.enable )
    {
        return;
    }
    setup( dev );
    if( ! par.solve )
    {
        for( view_t & b : v )
            step( dev, nullptr, b );
        return;
    }
    //  ---- THE IMPLICIT STEP. The state of every block and
    //  the whole host side of one step live in the step
    //  over
    //  the blocks ( multiblock/mb_driver.h ); this function
    //  only owns the solver's slot and the scalars a caller
    //  quotes.  The step runs on the default stream while a
    //  module fills the fields of its blocks on their own
    //  streams:  the streams are joined before the step and
    //  the step is joined before the caller goes on.
    dev.sync_all_streams(  );
    solve_stat_t ss;
    if( p_mb == nullptr )
        p_mb = new multiblock::mb_driver_t;
    p_mb->step( dev, v, reg, tree, par, ss, p_com );
    last_it    = ss.it;
    last_nred  = ss.n_red;
    last_ncomm = ss.n_comm;
    last_res   = ss.res;
    dev.sync_all_streams(  );
    return;
};

__host__ driver_t * solver_t::driver( void )
{
    if( p_mb == nullptr )
        p_mb = new multiblock::mb_driver_t;
    return p_mb->driver(  );
};

__host__ driver_t * solver_t::driver( const int & b )
{
    if( p_mb == nullptr )
        p_mb = new multiblock::mb_driver_t;
    return p_mb->blocks(  ).at( std::size_t( b ) )
        .drv.get(  );
};

__host__ void solver_t::finalize( device::base_t & dev )
{
    if( p_dmax )
    {
        dev.free_device( p_dmax );
        p_dmax = nullptr;
    }
    if( p_mb != nullptr )
    {
        p_mb->free(  );
        delete p_mb;
        p_mb = nullptr;
    }
    ready = false;
    return;
};

__host__ void solver_t::traffic_read
( int & n_read, int & n_write, int & b_read,
  int & b_write ) const
{
    if( p_mb == nullptr || p_mb->blocks(  ).empty(  ) )
    {
        n_read  = 0;
        n_write = 0;
        b_read  = 0;
        b_write = 0;
        return;
    }
    p_mb->blocks(  )[ 0 ].drv->traffic( n_read, n_write,
                                        b_read, b_write );
    return;
};

__host__ bool solver_t::traffic_on( void ) const
{
    return p_mb == nullptr || p_mb->blocks(  ).empty(  )
         ? false
         : p_mb->blocks(  )[ 0 ].drv->traffic_on(  );
};

};    // namespace mhd_ee::ni::edge_mg
