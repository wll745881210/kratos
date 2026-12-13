#include "mb_driver.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

#include "../../../../../../../src/comm/comm.h"

namespace mhd_ee::ni::edge_mg::multiblock
{

//////////////////////////////////////////////////////////
//  Life cycle

mb_driver_t::mb_driver_t( )
    : blk( ), topo( ), em( ), gs( ), built( false )
{
    p_com = nullptr;
    built = false;
    p_pole_val = nullptr;
    p_pole_sel = nullptr;
    n_pole_cap = 0;
    p_dev = nullptr;
    return;
};

mb_driver_t::~mb_driver_t( )
{
    free( );
    return;
};

void mb_driver_t::free( )
{
    for( auto & b : blk )
        if( b.drv != nullptr )
            b.drv->free( );
    _drop( );
    topo.reset( );
    if( p_dev != nullptr )
    {
        if( p_pole_val != nullptr )
            p_dev->free_device( p_pole_val );
        if( p_pole_sel != nullptr )
            p_dev->free_device( p_pole_sel );
    }
    p_pole_val = nullptr;
    p_pole_sel = nullptr;
    p_dev       = nullptr;
    n_pole_cap  = 0;
    val_ring.clear( );
    return;
};

void mb_driver_t::_drop( )
{
    //  the hierarchies of the blocks outlive the tables.
    //  A block whose preparation threw has no driver yet --
    //  the entries are resized before the loop that fills
    //  them -- and nothing points at the tables then.
    for( const block_t & b : blk )
    {
        if( b.drv == nullptr )
            continue;
        b.drv->st.mf.sync    = nullptr;
        b.drv->st.mf_m1.sync = nullptr;
    }
    fs[ 0 ].reset( );
    fs[ 1 ].reset( );
    cg[ 0 ].reset( );
    cg[ 1 ].reset( );
    gs.free( );
    plan.reset( );
    em = edge_map_t( );
    built = false;
    return;
};

//////////////////////////////////////////////////////////
//  The tables

void mb_driver_t::_build
( device::base_t & dev, const mesh::tree_t & tree,
  const par_t & par, const std::vector< view_t > & v )
{
    if( blk.empty( ) )
    {
        throw std::runtime_error
            ( "edge_mg::multiblock::mb_driver_t:"
              " no block" );
    }
    //  Two levels of leaves:  a static 2:1 grid.  Its keys
    //  and its interface relation come from refine_t;  the
    //  same-level topology, the coarse grid over the blocks
    //  and the shared-unknown tables of a level describe a
    //  conforming grid only,  so a mixed one runs the
    //  additive preconditioner of the blocks.
    bool mixed = false;
    {
        int l0 = -1;
        for( const auto & p : tree )
        {
            if( p.second.mask )
                continue;
            if( l0 < 0 )
                l0 = p.first.level;
            mixed = mixed || p.first.level != l0;
        }
    }
    if( mixed )
    {
        _build_refined( tree, par );
        return;
    }
    topo = std::make_unique< global_topology_t >
        ( tree, blk[ 0 ].drv->st.cx.n );
    for( const auto & b : blk )
    {
        const cplx_t & c = b.drv->st.cx;
        std::vector< int > drop( std::size_t( c.n_edge ),
                                 0 );
        for( int e = 0; e < c.n_edge; ++ e )
            drop[ std::size_t( e ) ]
                = c.degenerate_e( e )
               || ( par.bc_edge == 2
                    && c.wall_tangent_e( e ) );
        em.add_block( * topo, c, b.reg, drop );
    }
    em.close( );
    std::vector< global_solve_t::block_t > gb(
        blk.size( ) );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        gb[ b ].mf     = & blk[ b ].drv->st.mf;
        gb[ b ].mf_m1  = & blk[ b ].drv->st.mf_m1;
        gb[ b ].comp   = & blk[ b ].drv->st.dof.comp;
    }
    //  The share of this rank in the edge spaces,  when
    //  the blocks lie on more than one rank:  the lists
    //  with the other ranks are exchanged here.
    if( p_com != nullptr && p_com->n_rank( ) > 1 )
        plan = std::make_unique< rank_plan_t >( * p_com,
                                               * topo );
    gs.build( dev, em, gb, plan.get( ) );
    if( topo->n_blocks( ) > 1 )
        _coarse_grid( dev, par, v );
    built = true;
    return;
};

void mb_driver_t::_build_refined
( const mesh::tree_t & tree, const par_t & par )
{
    ref = std::make_unique< refine_t >
        ( tree, blk[ 0 ].drv->st.cx.n );
    std::vector< std::vector< key_t >
        > bkey( blk.size( ) );
    for( std::size_t bi = 0; bi < blk.size( ); ++ bi )
    {
        const block_t & b = blk[ bi ];
        const cplx_t & c = b.drv->st.cx;
        std::vector< int
            > drop( std::size_t( c.n_edge ), 0 );
        for( int e = 0; e < c.n_edge; ++ e )
            drop[ std::size_t( e ) ]
                = c.degenerate_e( e )
               || ( par.bc_edge == 2
                    && c.wall_tangent_e( e ) );
        //  the keys of this block's own edges,  on the
        //  finest lattice,  in the order of its complex
        std::vector< key_t > key( std::size_t( c.n_edge ) );
        for( int e = 0; e < c.n_edge; ++ e )
        {
            int   a( 0 );
            mesh::idx_t nd( 0 );
            c.edge_key( e, a, nd );
            key[ std::size_t( e ) ]
            = ref->canonical( ref->edge( b.reg, nd, a ) );
        }
        bkey[ bi ] = key;
        em.add_block_keys( key, drop );
    }
    //  every interface edge:  the coarse copy and the two
    //  halves,  named by their block and their place in it
    std::set< std::pair< key_t, key_t > > seen;
    for( const refine_t::pair_t & p :
         ref->interface_edges( ) )
    {
        //  the keys on the finest lattice, with the
        //  periodic
        //  axes wrapped,  to match what the blocks stored
        const key_t kc = ref->canonical( p.coarse );
        const key_t k1 = ref->canonical( p.fine[ 1 ] );
        //  a periodic wrap makes the two images of one
        //  interface edge:  it is one physical edge
        if
        ( ! seen.insert( std::make_pair( kc, k1 ) ).second )
            continue;
        std::size_t b_c( 0 ), b_0( 0 ), b_1( 0 );
        int         e_c( -1 ), e_0( -1 ), e_1( -1 );
        for( std::size_t b = 0; b < blk.size( ); ++ b )
        {
            if( blk[ b ].reg.level == ref->lvl_min( )
                && e_c < 0
                && em.find_copy( b, kc, e_c ) )
            {
                b_c = b;
            }
        }
        for( std::size_t b = 0; b < blk.size( ); ++ b )
        {
            if( blk[ b ].reg.level != ref->lvl_max( ) )
                continue;
            if( e_0 < 0 && em.find_copy( b, kc, e_0 ) )
                b_0 = b;
            if( e_1 < 0 && em.find_copy( b, k1, e_1 ) )
                b_1 = b;
        }
        if( ! ( e_c >= 0 && e_0 >= 0 && e_1 >= 0 ) )
        {
            char buf[ 192 ];
            std::snprintf
                ( buf, sizeof( buf ),
                  "edge_mg::multiblock::mb_driver_t: an"
                  " interface edge names no copy ( coarse"
                  " %d,  halves %d %d;  coarse key"
                  " %d,%d,%d axis %d )",
                  e_c, e_0, e_1, int( kc.i[ 0 ] ),
                  int( kc.i[ 1 ] ), int( kc.i[ 2 ] ),
                  kc.axis );
            throw std::runtime_error( buf );
        }
        em.add_interface( kc, k1, b_c, e_c,
                          b_0, e_0, b_1, e_1 );
        //  An interface edge on a seam of two fine leaves
        //  is held by both,  and one on a periodic seam
        //  twice by one leaf:  every copy of a half IS
        //  that half.  The two copies above are the first
        //  found;  the others take the half weight here
        //  ( a copy named twice keeps it ).
        for( const key_t & k : { kc, k1 } )
        {
            for( std::size_t b = 0; b < blk.size( ); ++ b )
            {
                if( blk[ b ].reg.level != ref->lvl_max( ) )
                    continue;
                for
                    ( std::size_t e =
                        0; e < bkey[ b ].size( );
                     ++ e )
                    if( bkey[ b ][ e ] == k )
                        em.add_half( b, int( e ) );
            }
        }
    }
    em.close( );
    std::vector< global_solve_t::block_t
        > gb( blk.size( ) );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        gb[ b ].mf    = & blk[ b ].drv->st.mf;
        gb[ b ].mf_m1 = & blk[ b ].drv->st.mf_m1;
        gb[ b ].comp  = & blk[ b ].drv->st.dof.comp;
    }
    gs.set_coarse( nullptr, nullptr, nullptr, nullptr );
    gs.build( * p_dev, em, gb, nullptr );
    built = true;
    return;
};

////////////////////////////////////////////////////////
//  The coarse grid over the blocks
//
//  Its cells are the coarsest cells of the blocks,  laid
//  out over the mesh;  the rules of the mesh --  periodic
//  axes,  walls,  poles --  are those of a block that was
//  the whole mesh.  The two systems share the layout.

void mb_driver_t::_coarse_grid
( device::base_t & dev, const par_t & par,
  const std::vector< view_t > & v )
{
    const mesh::idx_t n_cb = topo->n_cell_block( );
    const index3_t n_reg   = topo->n_region( );
    const index3_t n_all   = topo->n_cell( );
    bool per[ 3 ];
    int wall[ 3 ][ 2 ];
    int pole[ 2 ] = { 0, 0 };
    for( int a = 0; a < 3; ++ a )
    {
        per[ a ] = ! ( v[ 0 ].geo.phybnd_flag[ a ][ 0 ]
                    || v[ 0 ].geo.phybnd_flag[ a ][ 1 ] );
        for( int s = 0; s < 2; ++ s )
            wall[ a ][ s ]
                = v[ 0 ].geo.phybnd_flag[ a ][ s ] ? 1 : 0;
    }
    const int n_lvl = blk[ 0 ].drv->st.mf.n_lvl;
    for( const block_t & b : blk )
    {
        pole[ 0 ] = pole[ 0 ] != 0
                    || b.drv->st.cx.pole[ 0 ] != 0;
        pole[ 1 ] = pole[ 1 ] != 0
                    || b.drv->st.cx.pole[ 1 ] != 0;
        if( b.drv->st.mf.n_lvl != n_lvl )
        {
            throw std::runtime_error
                ( "edge_mg::multiblock::mb_driver_t: the"
                  " blocks do not end their hierarchies on"
                  " one level" );
        }
    }
    //  the poles of the mesh,  over the ranks
    int pl = pole[ 0 ] + 2 * pole[ 1 ];
    if( p_com != nullptr && p_com->n_rank( ) > 1 )
        p_com->reduce_all( pl, comm::max );
    pole[ 0 ] = ( pl & 1 );
    pole[ 1 ] = pl / 2;
    const int cdir[ 3 ] = { ( par.ee_coarsen & 1 ) ? 1 : 0,
                            ( par.ee_coarsen & 2 ) ? 1 : 0,
                        ( par.ee_coarsen & 4 ) ? 1 : 0 };
    //  a coarsened axis is halved once per level
    int shift[ 3 ];
    mesh::idx_t n_top( 0, 0, 0 );
    for( int a = 0; a < 3; ++ a )
    {
        shift[ a ] = cdir[ a ] ? n_lvl - 1 : 0;
        n_top[ a ] = int( n_all[ a ] >> shift[ a ] );
    }
    //  the blocks of this rank that hold unknowns
    std::vector< coarse_grid_t::block_t > cb, cb1;
    for( const block_t & b : blk )
    {
        if( b.drv->st.mf.lv[ 0 ].n_compact <= 0 )
            continue;
        coarse_grid_t::block_t c;
        c.mf   = & b.drv->st.mf;
        c.g_blk = 0;
        for( int a = 0; a < 3; ++ a )
        {
            const int r =
                a < topo->n_dim( ) ? b.reg[ a ] : 0;
            c.g_blk = c.g_blk * int( n_reg[ a ] ) + r;
            c.off[ a ] = int( ( index_t( r ) * n_cb[ a ] )
                                >> shift[ a ] );
        }
        cb.push_back( c );
        c.mf = & b.drv->st.mf_m1;
        cb1.push_back( c );
    }
    cg[ 0 ] = std::make_unique< coarse_grid_t >( );
    cg[ 1 ] = std::make_unique< coarse_grid_t >( );
    cg[ 0 ]->build( dev, cb, int( topo->n_blocks( ) ),
                    n_top, per, wall, pole[ 0 ] != 0,
                    pole[ 1 ] != 0, cdir, par.ee_nlevel,
                    par.bc_edge,
                        float_t( par.ee_coarse_tol ),
                    p_com );
    //  the constitutive EMF has a constant operator
    cg[ 1 ]->build( dev, cb1, int( topo->n_blocks( ) ),
                    n_top, per, wall, pole[ 0 ] != 0,
                    pole[ 1 ] != 0, cdir, par.ee_nlevel,
                    par.bc_edge,
                        float_t( par.ee_coarse_tol ),
                    p_com );
    cg[ 0 ]->verb = par.ee_verb != 0;
    cg[ 1 ]->verb = par.ee_verb != 0;
    cg[ 1 ]->refill( );
    //  the shared unknowns:  the sweeps of the blocks
    //  smooth with the residual and the diagonal of the
    //  mesh,  so the cycles over the blocks are one cycle
    //  over the mesh ( face_sync.h )
    std::vector< face_sync_t::block_t > fb, fb1;
    for( const block_t & b : blk )
    {
        if( b.drv->st.mf.lv[ 0 ].n_compact <= 0 )
            continue;
        face_sync_t::block_t f;
        for( int a = 0; a < 3; ++ a )
            f.reg[ a ] =
                a < topo->n_dim( ) ? b.reg[ a ] : 0;
        f.mf = & b.drv->st.mf;
        fb.push_back( f );
        f.mf = & b.drv->st.mf_m1;
        fb1.push_back( f );
    }
    for( int k = 0; k < 2; ++ k )
    {
        fs[ k ] = std::make_unique< face_sync_t >( );
        fs[ k ]->build( dev, k == 0 ? fb : fb1, n_reg, per,
                        p_com );
    }
    for( std::size_t s = 0; s < fb.size( ); ++ s )
    {
        fb[ s ].mf->sync  = fs[ 0 ].get( );
        fb1[ s ].mf->sync = fs[ 1 ].get( );
    }
    gs.set_coarse( cg[ 0 ].get( ), cg[ 1 ].get( ),
                   fs[ 0 ].get( ), fs[ 1 ].get( ) );
    return;
};

////////////////////////////////////////////////////////
//  A failure over the ranks

bool mb_driver_t::_any_failed( std::exception_ptr & err )
{
    int failed = err != nullptr ? 1 : 0;
    if( p_com != nullptr )
        p_com->reduce_all( failed, comm::max );
    if( failed != 0 && err == nullptr )
        err = std::make_exception_ptr( std::runtime_error(
            "edge_mg::multiblock::mb_driver_t: the step"
            " failed on another rank" ) );
    return err != nullptr;
};

//////////////////////////////////////////////////////////
//  One step

void mb_driver_t::step
( device::base_t & dev, view_t & v, const par_t & par,
  solve_stat_t & out )
{
    //  The tree of a mesh of one block:  the root region
    //  is its only leaf,  alone along every axis,  so the
    //  rule of a block grid is the rule of one block.
    mesh::tree_t tree;
    tree.n_dim   = 0;
    tree.reg_max = mesh::idx_t( 1, 1, 1 );
    tree.insert( mesh::region_logic_t( ) );
    std::vector< view_t > vv{ v };
    std::vector< mesh::region_logic_t > reg( 1 );
    return step( dev, vv, reg, tree, par, out );
};

void mb_driver_t::step
( device::base_t & dev, std::vector< view_t > & v,
  const std::vector< mesh::region_logic_t > & reg,
  const mesh::tree_t & tree, const par_t & par,
  solve_stat_t & out, comm::base_t * p_com_ )
{
    p_dev = & dev;
    p_com = p_com_;
    //  A rank that fails tells the others before they wait
    //  for it:  once after the assembly,  where the tables
    //  and their exchange are still to come,  and once at
    //  the end.  The tables are dropped on every rank,  so
    //  that the next step builds them,  with new tags.  A
    //  rank without a block fails here,  together with the
    //  ranks that have one.
    std::exception_ptr err;
    try
    {
    if( v.size( ) != reg.size( ) || v.empty( ) )
    {
        throw std::invalid_argument
            ( "edge_mg::multiblock::mb_driver_t: one view"
              " and one region per block" );
    }
    //  1.  the assembly of every block
    blk.resize( v.size( ) );
    for( std::size_t b = 0; b < v.size( ); ++ b )
    {
        blk[ b ].reg = reg[ b ];
        if( blk[ b ].drv == nullptr )
            blk[ b ].drv.reset( new driver_t );
        blk[ b ].drv->prepare( dev, v[ b ], par, & tree,
                               & reg[ b ] );
    }
    }
    catch( ... )
    {
        err = std::current_exception( );
    }
    if( _any_failed( err ) )
    {
        _drop( );
        std::rethrow_exception( err );
    }
    try
    {
    //  2.  the tables,  once
    if( ! built )
        _build( dev, tree, par, v );
    //  3.  the right-hand sides the blocks hand over,  and
    //  the edge solve over the edge space of the rank
    const float_t dt = float_t( v[ 0 ].dt );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
        blk[ b ].drv->edge_rhs( dev, v[ b ], dt );
    gs.rhs( dt );
    const pcg_stat_t ps = gs.solve
        ( float_t( par.ee_tol ), par.ee_iter, true );
    gs.scatter( );
    if( par.ee_verb > 0 )
    {
        std::printf
            ( "EE mb: %zu block(s),  %lld cycle(s),"
              "  %lld sum(s) over the holders,  %lld"
              " reduction(s),  %lld coarse solve(s),"
              "  it %d,  res %.3e\n",
              blk.size( ), gs.n_cyc( 0 ), gs.n_sum( 0 ),
              gs.n_red( 0 ), gs.n_solve( 0 ), ps.it,
              type::float2_t( ps.res ) );
        std::fflush( stdout );
    }
    for( std::size_t b = 0; b < blk.size( ); ++ b )
        blk[ b ].drv->expand( dev, v[ b ] );
    //  4.  the EMF of the write-back.  Mode 1:  the
    //  constitutive EMF of the edge state,  solved over
    //  the same edge space.  Mode 0:  the strong one,  the
    //  mean of the blocks' sums over the cells around each
    //  edge ( the cells around an edge on a block face lie
    //  in two blocks ).
    out.emf_it  = 0;
    out.emf_res = float_t( 0. );
    if( par.ee_writeback == 1 )
    {
        for( std::size_t b = 0; b < blk.size( ); ++ b )
            blk[ b ].drv->emf_rhs( dev, v[ b ] );
        gs.rhs_emf( );
        const pcg_stat_t es = gs.solve_emf
            ( float_t( par.ee_emf_tol ), par.ee_iter,
              true );
        gs.scatter_emf( );
        for( std::size_t b = 0; b < blk.size( ); ++ b )
            blk[ b ].drv->emf_pack( dev, par );
        out.emf_it  = es.it;
        out.emf_res = es.res;
    }
    else
    {
        std::vector< float_t * > acc( blk.size( ) );
        std::vector< float_t * > cnt( blk.size( ) );
        for( std::size_t b = 0; b < blk.size( ); ++ b )
        {
            blk[ b ].drv->emf0_part( dev, v[ b ] );
            acc[ b ] = blk[ b ].drv->emf0_acc( );
            cnt[ b ] = blk[ b ].drv->emf0_n( );
        }
        gs.emf0_average( dev, acc, cnt );
        for( std::size_t b = 0; b < blk.size( ); ++ b )
            blk[ b ].drv->emf0_pack( dev, par,
                                     gs.emf0( b ) );
    }
    //  5.  a polar ring cut by block faces is one value
    //  over its blocks
    _ring_average( dev, par.ee_writeback );
    //  6.  the face write-back of every block;  the
    //  statistics of the edge solve come first,  since
    //  the write-back reports them
    out.it     = ps.it;
    out.n_red  = ps.n_red;
    out.n_comm = ps.n_red;
    out.res    = ps.res;
    for( std::size_t b = 0; b < blk.size( ); ++ b )
        blk[ b ].drv->finish( dev, v[ b ], par, out );
    }
    catch( ... )
    {
        err = std::current_exception( );
    }
    if( _any_failed( err ) )
    {
        _drop( );
        std::rethrow_exception( err );
    }
    return;
};

//////////////////////////////////////////////////////////
//  The rings of the axis

void mb_driver_t::_ring_average
( device::base_t & dev, const int & mode )
{
    //  A ring is its pole and its radial node in the
    //  domain.
    //  Over the blocks it collects the global edges of its
    //  positions and the blocks that hold them.
    using ring_t = std::pair< int, int >;
    struct arcs_t
    {
        //  the ring's global edges among the unknowns ( the
        //  constitutive EMF ) and among all the edges ( the
        //  strong one ),  and the blocks holding them
        std::set< int >          dof;
        std::set< int >          dof_all;
        std::set< std::size_t >  blk;
    };
    std::map< ring_t, arcs_t > ring;
    val_ring.clear( );
    const int n_r = int( blk[ 0 ].drv->st.cx.n[ 0 ] );
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        driver_t & d = * blk[ b ].drv;
        const int n_g = d.pole_n( );
        if( n_g == 0 )
            continue;
        const int off = int( blk[ b ].reg[ 0 ] ) * n_r;
        for( int g = 0; g < n_g; ++ g )
        {
            const ring_t k( d.pole_side( g ),
                            off + d.pole_node( g ) );
            arcs_t & r = ring[ k ];
            const int q1 = d.pole_begin( g + 1 );
            for( int q = d.pole_begin( g ); q < q1; ++ q )
            {
                const int e = d.pole_edge( q );
                const int c = d.comp( e );
                if( c >= 0 )
                    r.dof.insert( gs.cid( b, c ) );
                r.dof_all.insert( gs.cid_all( b, e ) );
            }
            r.blk.insert( b );
        }
    }
    //  Over more than one rank the blocks of a ring lie on
    //  several ranks.  Its blocks are counted over them,
    //  and its sums run over the edges this rank owns, each
    //  once:  the owner of an edge holds it.
    if( p_com != nullptr && p_com->n_rank( ) > 1 )
    {
        const int n_node = int( topo->n_cell( )[ 0 ] ) + 1;
        const std::size_t n = std::size_t( 2 * n_node );
        std::vector< type::float2_t > s( n, 0. ), c( n, 0. );
        std::vector< type::float2_t > nb( n, 0. );
        const int space = mode == 1
        ? rank_plan_t::space_dof : rank_plan_t::space_all;
        for( const auto & [ key, r ] : ring )
        {
            const std::size_t k
                = std::size_t( key.first )
                * std::size_t( n_node )
                + std::size_t( key.second );
            nb[ k ] += type::float2_t( r.blk.size( ) );
            std::vector< int > g;
            for( const int & e : ( mode == 1 ? r.dof
                                             : r.dof_all ) )
                if( plan->owner( space, e ) < 0 )
                    g.push_back( e );
            if( mode == 1 )
            {
                std::vector< float_t > e;
                gs.emf1_pick( dev, g, e );
                for( const float_t & x : e )
                    s[ k ] += type::float2_t( x );
                c[ k ] += type::float2_t( g.size( ) );
            }
            else
            {
                std::vector< float_t > a, m;
                gs.emf0_pick( dev, g, a, m );
                for( std::size_t q = 0;
                    q < a.size( ); ++ q)
                {
                    s[ k ] += type::float2_t( a[ q ] );
                    c[ k ] += type::float2_t( m[ q ] );
                }
            }
        }
        p_com->reduce_all
            ( s.data( ), comm::sum, int( n ) );
        p_com->reduce_all
            ( c.data( ), comm::sum, int( n ) );
        p_com->reduce_all( nb.data( ), comm::sum,
                           int( n ) );
        for( const auto & [ key, r ] : ring )
        {
            const std::size_t k
                = std::size_t( key.first )
                * std::size_t( n_node )
                + std::size_t( key.second );
            if( nb[ k ] < 1.5 )
                continue;
            const float_t val = c[ k ] > 0.
            ? float_t( s[ k ] / c[ k ] ) : float_t( 0. );
            for( const std::size_t & b : r.blk )
                val_ring[ std::make_pair( b, key ) ] = val;
        }
    }
    else
    //  a ring of one block keeps the average of its arc: it
    //  is
    //  the whole ring. A ring of more blocks is one value
    //  over
    //  its positions: in mode 0 the mean over the cells
    //  around
    //  them ( the blocks' sums over the edge space ), in
    //  mode
    //  1 the mean of the constitutive EMF.
    for( auto & [ key, r ] : ring )
    {
        if( r.blk.size( ) < 2 )
            continue;
        std::vector< int > dof( r.dof.begin( ),
                                r.dof.end( ) );
        float_t val( 0. );
        if( mode == 1 )
        {
            std::vector< float_t > e;
            gs.emf1_pick( dev, dof, e );
            type::float2_t s( 0. );
            for( const float_t & x : e )
                s += type::float2_t( x );
            val = float_t( s / type::float2_t( dof.size( ) ) );
        }
        else
        {
            std::vector< float_t > acc, n;
            std::vector< int > all( r.dof_all.begin( ),
                                    r.dof_all.end( ) );
            gs.emf0_pick( dev, all, acc, n );
            type::float2_t sa( 0. ), sn( 0. );
            for( std::size_t q = 0; q < acc.size( ); ++ q )
            {
                sa += type::float2_t( acc[ q ] );
                sn += type::float2_t( n[ q ] );
            }
            val = sn > 0. ? float_t( sa / sn )
                          : float_t( 0. );
        }
        for( const std::size_t & b : r.blk )
            val_ring[ std::make_pair( b, key ) ] = val;
    }
    //  one upload and one launch per block
    for( std::size_t b = 0; b < blk.size( ); ++ b )
    {
        driver_t & d = * blk[ b ].drv;
        const int n_g = d.pole_n( );
        if( n_g == 0 )
            continue;
        const int off = int( blk[ b ].reg[ 0 ] ) * n_r;
        const std::size_t ng = std::size_t( n_g );
        std::vector< float_t >    val( ng );
        std::vector< signed char > sel( ng, 0 );
        bool any = false;
        for( int g = 0; g < n_g; ++ g )
        {
            const ring_t k( d.pole_side( g ),
                            off + d.pole_node( g ) );
            const auto it = ring.find( k );
            if( it == ring.end( )
             || it->second.blk.size( ) < 2 )
                continue;
            val[ std::size_t( g ) ] = val_ring.at(
                std::make_pair( b, it->first ) );
            sel[ std::size_t( g ) ] = 1;
            any = true;
        }
        if( ! any )
            continue;
        if( n_pole_cap < n_g )
        {
            if( p_pole_val != nullptr )
                dev.free_device( p_pole_val );
            if( p_pole_sel != nullptr )
                dev.free_device( p_pole_sel );
            p_pole_val = dev.malloc< float_t >
                ( n_g, false );
            p_pole_sel = dev.malloc< signed char >
                ( n_g, false );
            n_pole_cap = n_g;
        }
        dev.cp( p_pole_val, val.data( ),
                std::size_t( n_g ) );
        dev.cp( p_pole_sel, sel.data( ),
                std::size_t( n_g ) );
        d.pole_set( dev, p_pole_val, mode, p_pole_sel );
    }
    return;
};

//////////////////////////////////////////////////////////
//  Queries

driver_t * mb_driver_t::driver( void )
{
    if( blk.empty( ) )
        blk.resize( 1 );
    if( blk[ 0 ].drv == nullptr )
        blk[ 0 ].drv.reset( new driver_t );
    return blk[ 0 ].drv.get( );
};

const edge_map_t & mb_driver_t::map( ) const
{
    return em;
};

const global_solve_t & mb_driver_t::solver( ) const
{
    return gs;
};

const std::vector< mb_driver_t::block_t > &
mb_driver_t::blocks( ) const
{
    return blk;
};

};  // namespace mhd_ee::ni::edge_mg::multiblock
