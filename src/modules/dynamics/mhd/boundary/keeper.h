#pragma once

#include "../../hydro/boundary/keeper.h"
#include "../../../../utilities/mapping/mapping.h"
#include "comm_functions.h"
#include "phys_functors.h"
#include "comm.h"

namespace dynamics::mhd::boundary
{
////////////////////////////////////////////////////////////
// One-shot ghost-shell fill: writes val into every slot of
// arr whose cell lies outside the interior ( any axis
// storage index < n_gh or >= n_cell - n_gh ), for all
// field components and all steps. Interior is init_cond's
// and is never touched. See keeper_t::update for use.

template< class d3d_T > __global__ void
ker_ghost_fill( const d3d_T arr,
                const typename d3d_T::f_t val )
{
    const int n_ctot = arr.n_ctot;
    const int id = blockIdx.x
                       * ( int ) blockDim.x
                       + threadIdx.x;
    if( id >= n_ctot )
        return;
    const int cell = id / arr.n_int;
    const int n01  = ( int ) arr.n_cell[ 0 ]
                         * arr.n_cell[ 1 ];
    int s2, rem;
    utils::divmod( s2, rem, cell, n01 );
    int s1, s0;
    utils::divmod( s1, s0, rem, arr.n_cell[ 0 ] );
    bool shell = false;
    for( int a = 0; a < 3; ++ a )
    {
        const int s ( a == 0 ? s0 : ( a == 1 ? s1 : s2 ) );
        shell |= ( s < arr.n_gh[ a ] )
              || ( s >= arr.n_cell[ a ] - arr.n_gh[ a ] );
    }
    if( ! shell )
        return;
    for( int s = 0; s < arr.n_step; ++ s )
        arr.dat[ s * n_ctot + id ] = val;
    return;
};

////////////////////////////////////////////////////////////
// Boundary condition keeper

////////////////////////////////////////////////////////////
//  Thin - axis face sync  ( see integrator.h ).   Lives
//  here so it runs AFTER the physical - boundary ghost
//  fill and BEFORE the EMF sweep:  a periodic axis with a
//  single cell has no neighbour,  so its wrap slots must
//  BE the slot - 0 face --  left at the zeroed ghost the
//  corner EMFs read a phantom face and the CT stops
//  telescoping.

template< class bdt_T >
__global__ void thin_axis_sync_k( const bdt_T b_d )
{
    const auto & geo( b_d.geo );
    const int t( blockIdx.x * blockDim.x + threadIdx.x );
    for( int a = 0; a < 3; ++ a )
    {
        if( geo.n_ceff[ a ] != 1 )
            continue;
        if(    geo.phybnd_flag[ a ][ 0 ]
            || geo.phybnd_flag[ a ][ 1 ] )
            continue;
        const int a1( utils::mod3( a + 1 ) );
        const int a2( utils::mod3( a + 2 ) );
        const int g ( geo.n_gh );
        const int N1( geo.n_ceff[ a1 ] + 2 * g );
        const int N2( geo.n_ceff[ a2 ] + 2 * g );
        if( t >= N1 * N2 )
            continue;
        //  Interior AND the ghost band of the other two
        //  axes  ( the corner EMFs read the pole - adjacent
        //  ghost rows ).
        type::idx_t i;
        i[ a  ] = 0;
        int q, r;
        utils::divmod( q, r, t, N1 );
        i[ a1 ] = r - g;
        i[ a2 ] = q - g;
        auto * d0( b_d.fld.bf.at( i ) );
        //  Both the upper and the lower wrap slots.
        for( int k = -g; k <= g; ++ k )
        {
            if( k == 0 )
                continue;
            type::idx_t j( i );
            j[ a ] = k;
            auto * d1( b_d.fld.bf.at( j ) );
            d1[ 0 ] = d0[ 0 ];
            d1[ 1 ] = d0[ 1 ];
            d1[ 2 ] = d0[ 2 ];
        }
    }
    return;
};

class keeper_t : public hydro::boundary::keeper_t
{
    ////////// Initialization //////////
public:                         // Functions
    keeper_t(  );
    virtual void init( const input & args, mesh_t & mesh );

    ////////// Actions //////////
protected:                      // Data
    //  One-shot flag: ee/ec zero-init done.
    bool   f_zeroed;
    //  Fill value for the w / bf ghost shells ( [boundary]
    //  ghost_init; an insane value turns never-computed
    //  ghost
    //  slots into a falsifiable test ).
    type::float_t ghost_init;
    //  Dirichlet ( "fixd" ) boundary functor; its ambient
    //  state is filled from [init] in init.
    std::shared_ptr< fixed_t<  > > p_fixd;
protected:                      // Functions
    //  The out/fre side mask into the block geometry,
    //  driving the boundary-plane advective edge EMF
    virtual void assign_phys( block_t & b, mesh_t & mesh );
    virtual void update( mesh_t & mesh );
    virtual bool desired_mode( const neighbor_t & nb );
public:                         // Functions
    virtual void act_bnd( mesh_t & mesh, const int & step );
};
};                     // namespace dynamics::mhd::boundary
