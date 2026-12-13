#pragma once

#include <cmath>
#include "../../../../../utilities/mapping/mapping.h"
#include <vector>

#include "../../../../../../src/device/device.h"
#include "edge_mg_cplx.h"
#include "edge_mg_geo.h"

//  the __global__ layer of this file lives in the kernels/
//  subdirectory.
#include "kernels/ni_ie_kernels.h"

//  The sub-cell eta gradient, one implementation host and
//  device:
//  eta( x ) = eta_c + ( grad eta )_c . ( x - x_c ). The
//  gradient
//  is derived from a neighbour stencil ( not stored ); the
//  cell
//  centre is the mu midpoint of the theta cell.

namespace mhd_ee::ni::edge_mg
{
using type::float_t;

////////////////////////////////////////////////////////////
//  The sub-cell gradient of one block, host and device. The
//  stencil is shared; lat() gathers whole lines on the
//  host,
//  apply() gathers strided neighbours on the device.

struct eta_grad_t
{
    ////////// Data //////////
    geo_sph_t              g;
    cplx_t                 c;
    const float2_t *   p_lat;   // device: n_cell * 6 lattice
    float2_t *          p_gr;   // device: n_cell * 18 gradient
    ////////// Functions //////////
    //  The 1-D stencil of the first derivative at node i of
    //  a
    //  lattice with n nodes. Centred inside, one-sided
    //  within
    //  two nodes of either end.
    __host__ __device__ static void stencil
    ( const int & i, const int & n, const float2_t & cm2,
      const float2_t & cm, const float2_t & c0, const float2_t & cp,
      const float2_t & cp2, int ( & id )[ 3 ], float_t ( & w )[ 3 ] )
    {
        if( i >= 2 && i <= n - 3 )
        {
            const float_t a = float_t( c0 ) - float_t( cm );
            const float_t b = float_t( cp ) - float_t( c0 );
            w[ 0 ] = -b / ( a * ( a + b ) );
            w[ 1 ] = ( b - a ) / ( a * b );
            w[ 2 ] =  a / ( b * ( a + b ) );
            id[ 0 ] = i - 1;
            id[ 1 ] = i;
            id[ 2 ] = i + 1;
            return;
        }
        if( i < 2 )
        {
            const float_t a = float_t( cp ) - float_t( c0 );
            const float_t b = float_t( cp2 ) - float_t( cp );
            w[ 0 ] = -( 2. * a + b ) / ( a * ( a + b ) );
            w[ 1 ] =  ( a + b ) / ( a * b );
            w[ 2 ] = -a / ( ( a + b ) * b );
            id[ 0 ] = i;
            id[ 1 ] = i + 1;
            id[ 2 ] = i + 2;
            return;
        }
        const float_t a = float_t( c0 ) - float_t( cm );
        const float_t b = float_t( cm ) - float_t( cm2 );
        w[ 0 ] =  ( 2. * a + b ) / ( a * ( a + b ) );
        w[ 1 ] = -( a + b ) / ( a * b );
        w[ 2 ] =  a / ( ( a + b ) * b );
        id[ 0 ] = i;
        id[ 1 ] = i - 1;
        id[ 2 ] = i - 2;
        return;
    };

    //  The DEVICE gradient: one thread per cell, strided
    //  gather.
    __device__ void apply( const int & ic ) const
    {
        const int nr  = int( c.n[ 0 ] );
        const int nt  = int( c.n[ 1 ] );
        const int nph = int( c.n[ 2 ] );
        int q0, i, k2, j;
        utils::divmod( q0, i, ic, nr );
        utils::divmod( k2, j, q0, nt );
        const int km = ( k2 == 0 ? nph - 1 : k2 - 1 );
        const int kp = ( k2 + 1 == nph ? 0 : k2 + 1 );
        const float2_t crm2 = g.r_centre( i > 1 ? i - 2 : i );
        const float2_t crm  = g.r_centre( i > 0 ? i - 1 : i );
        const float2_t cr   = g.r_centre( i );
        const float2_t crp  = g.r_centre( i + 1 < nr ? i + 1 : i );
        const float2_t crp2 = g.r_centre( i + 2 < nr ? i + 2 : i );
        const float2_t ctm2 = g.theta_centre( j > 1 ? j - 2 : j );
        const float2_t ctm  = g.theta_centre( j > 0 ? j - 1 : j );
        const float2_t ct   = g.theta_centre( j );
        const float2_t ctp  = g.theta_centre( j + 1 < nt ? j + 1 : j );
        const float2_t ctp2 = g.theta_centre( j + 2 < nt ? j + 2 : j );
        int    idr[ 3 ], idt[ 3 ];
        float_t  wr[ 3 ],  wt[ 3 ];
        stencil( i, nr, crm2, crm, cr, crp, crp2, idr, wr );
        stencil( j, nt, ctm2, ctm, ct, ctp, ctp2, idt, wt );
        float_t g0[ 18 ];
        const int s_j  = nr * 6;
        const int s_k  = nr * nt * 6;
        for( int q = 0; q < 6; ++ q )
        {
            const int base = ic * 6 + q;
            const float_t vr0 = float_t( p_lat[ base + (
                idr[ 0 ] - i ) * 6 ] );
            const float_t vr1 = float_t( p_lat[ base + (
                idr[ 1 ] - i ) * 6 ] );
            const float_t vr2 = float_t( p_lat[ base + (
                idr[ 2 ] - i ) * 6 ] );
            const float_t vt0 = float_t( p_lat[ base + (
                idt[ 0 ] - j ) * s_j ] );
            const float_t vt1 = float_t( p_lat[ base + (
                idt[ 1 ] - j ) * s_j ] );
            const float_t vt2 = float_t( p_lat[ base + (
                idt[ 2 ] - j ) * s_j ] );
            const float_t vp0 = float_t( p_lat[ base + ( km
                - k2 ) * s_k ] );
            const float_t vp1 = float_t( p_lat[ base + ( kp
                - k2 ) * s_k ] );
            g0[      q ] = wr[ 0 ] * vr0 + wr[ 1 ] * vr1 + wr[ 2 ] * vr2;
            g0[  6 + q ] = wt[ 0 ] * vt0 + wt[ 1 ] * vt1 + wt[ 2 ] * vt2;
            g0[ 12 + q ] = ( vp1 - vp0 ) / ( 2. * float_t( g.dph ) );
        }
        const float_t th = float_t( g.theta_centre( j ) );
        const float_t r  = float_t( g.r_centre( i ) );
        const float_t cs[ 3 ] = { 1., r, r * sin( th ) };
        for( int a = 0; a < 3; ++ a )
        {
            for( int q = 0; q < 6; ++ q )
            {
                p_gr[ ic * 18 + a * 6 + q ]
                    = float2_t( g0[ a * 6 + q ] / cs[ a ] );
            }
        }
        return;
    };

    //  The HOST gradient of a whole block ( line gather ).
    __host__ void lat
    ( const std::vector< float_t > & lat,
      std::vector< float_t > & gr ) const;
    //  One launch and one barrier on the device.
    __host__ static void launch
    ( device::base_t & dev, const geo_sph_t & g, const cplx_t & c,
      const float2_t * p_lat, float2_t * p_gr, const int & n_th_lim );
private:
    //  The derivative at one node of a full 1-D line ( host
    //  ).
    __host__ float_t _d1_line
    ( const std::vector< float_t > & cc,
      const std::vector< float_t > & v, const int & i ) const;
};

};  // namespace mhd_ee::ni::edge_mg
