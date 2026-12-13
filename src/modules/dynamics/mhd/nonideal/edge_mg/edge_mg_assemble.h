#pragma once

#include "edge_mg_cplx.h"
#include "../../../../../utilities/mapping/mapping.h"
#include "edge_mg_data.h"
#include "edge_mg_geo.h"

//  Per-cell local-block assembly, weak form, one
//  implementation
//  shared by host and device:  covariant Piola edge basis,
//  contravariant face basis, analytic Jacobian, 3-point
//  Gauss.
//  Accumulation in float2_t;  the stored block is float_t.

namespace mhd_ee::ni::edge_mg
{
using type::float_t;

////////////////////////////////////////////////////////////
//  3-point Gauss-Legendre on [0,1].  Functions,  not a
//  namespace-scope const array: a host static const array
//  is
//  not readable in device code.

struct gauss3_t
{
    __host__ __device__ static float2_t gq_x( const int & q )
    {
        const float2_t a( 0.7745966692414834 );
        const float2_t h( 0.5 );
        return ( q == 0 ) ? h * ( float2_t( 1 ) - a )
             : ( q == 1 ) ? h
                          : h * ( float2_t( 1 ) + a );
    };
    __host__ __device__ static float2_t gq_w( const int & q )
    {
        return ( q == 1 ) ? float2_t( 8 ) / float2_t( 18 )
                          : float2_t( 5 ) / float2_t( 18 );
    };
};

////////////////////////////////////////////////////////////
//  3x3 inverse ( closed form,  no branches beyond det ).

struct mat3_t
{
    __host__ __device__ static float2_t det3
    ( const float2_t ( & A )[ 3 ][ 3 ] )
    {
        return A[ 0 ][ 0 ] * ( A[ 1 ][ 1 ] * A[ 2 ][ 2 ]
                             - A[ 1 ][ 2 ] * A[ 2 ][ 1 ] )
             - A[ 0 ][ 1 ] * ( A[ 1 ][ 0 ] * A[ 2 ][ 2 ]
                             - A[ 1 ][ 2 ] * A[ 2 ][ 0 ] )
             + A[ 0 ][ 2 ] * ( A[ 1 ][ 0 ] * A[ 2 ][ 1 ]
                             - A[ 1 ][ 1 ] * A[ 2 ][ 0 ] );
    };
    __host__ __device__ static void inv3
    ( const float2_t ( & A )[ 3 ][ 3 ], const float2_t & d,
      float2_t ( & B )[ 3 ][ 3 ] )
    {
        const float2_t id = float2_t( 1 ) / d;
        B[ 0 ][ 0 ] =  ( A[ 1 ][ 1 ] * A[ 2 ][ 2 ]
                       - A[ 1 ][ 2 ] * A[ 2 ][ 1 ] ) * id;
        B[ 0 ][ 1 ] = -( A[ 0 ][ 1 ] * A[ 2 ][ 2 ]
                       - A[ 0 ][ 2 ] * A[ 2 ][ 1 ] ) * id;
        B[ 0 ][ 2 ] =  ( A[ 0 ][ 1 ] * A[ 1 ][ 2 ]
                       - A[ 0 ][ 2 ] * A[ 1 ][ 1 ] ) * id;
        B[ 1 ][ 0 ] = -( A[ 1 ][ 0 ] * A[ 2 ][ 2 ]
                       - A[ 1 ][ 2 ] * A[ 2 ][ 0 ] ) * id;
        B[ 1 ][ 1 ] =  ( A[ 0 ][ 0 ] * A[ 2 ][ 2 ]
                       - A[ 0 ][ 2 ] * A[ 2 ][ 0 ] ) * id;
        B[ 1 ][ 2 ] = -( A[ 0 ][ 0 ] * A[ 1 ][ 2 ]
                       - A[ 0 ][ 2 ] * A[ 1 ][ 0 ] ) * id;
        B[ 2 ][ 0 ] =  ( A[ 1 ][ 0 ] * A[ 2 ][ 1 ]
                       - A[ 1 ][ 1 ] * A[ 2 ][ 0 ] ) * id;
        B[ 2 ][ 1 ] = -( A[ 0 ][ 0 ] * A[ 2 ][ 1 ]
                       - A[ 0 ][ 1 ] * A[ 2 ][ 0 ] ) * id;
        B[ 2 ][ 2 ] =  ( A[ 0 ][ 0 ] * A[ 1 ][ 1 ]
                       - A[ 0 ][ 1 ] * A[ 1 ][ 0 ] ) * id;
        return;
    };
};

////////////////////////////////////////////////////////////
//  The weak form of ONE block, a policy on the geometry.
//  The
//  basis and the per-cell assembly are members;  the volume
//  assembly, the surface load and the volume load share the
//  same quadrature,  analytic Jacobian and basis functions.
//  ALL components are in the local ORTHONORMAL triad
//  ( e_r, e_theta, e_phi ),  not in x.

template< class geo_T >
struct assemble_t
{
    ////////// Data //////////
    geo_T        g;
    cplx_t       c;
    ////////// Functions //////////
    //  The basis at ONE quadrature point.
    __host__ __device__ void basis_at
    ( const idx_t & i, const float2_t ( & xi )[ 3 ],
      float2_t ( & x )[ 3 ], float2_t ( & J )[ 3 ][ 3 ], float2_t & det,
      float2_t ( & phF )[ 6 ][ 3 ], float2_t ( & phE )[ 12 ][ 3 ],
      float2_t ( & cuE )[ 12 ][ 3 ] ) const
    {
        g.map( i, xi, x, J, det );
        //  J = R diag( s ): the basis vectors are built IN
        //  THE
        //  TRIAD -- no Cartesian round trip,  no rotation.
        float2_t s[ 3 ];
        g.scale( i, xi, s );
        //  --- face ( 2-form ) basis: psi_f = e_a s_a val /
        //  det
        {
            int t( 0 );
            for( int a = 0; a < 3; ++ a )
            {
                for( int u = 0; u < 2; ++ u )
                {
                    const float2_t val
                        = u ? xi[ a ]
                            : ( float2_t( 1 ) - xi[ a ] );
                    for( int q = 0; q < 3; ++ q )
                    {
                        phF[ t ][ q ] = float2_t( 0 );
                    }
                    phF[ t ][ a ] = s[ a ] * ( val / det );
                    ++ t;
                }
            }
        }
        //  --- edge ( 1-form ) basis and its curl
        {
            int t( 0 );
            for( int a = 0; a < 3; ++ a )
            {
                const int b = utils::mod3( a + 1 );
                const int l = utils::mod3( a + 2 );
                for( int sb = 0; sb < 2; ++ sb )
                {
                    for( int sl = 0; sl < 2; ++ sl )
                    {
                        const float2_t fb
                            = sb ? xi[ b ] : ( float2_t( 1 ) - xi[ b ] );
                        const float2_t fl
                            = sl ? xi[ l ] : ( float2_t( 1 ) - xi[ l ] );
                        const float2_t dwb
                            = sb ? float2_t( 1 ) : float2_t( -1 );
                        const float2_t dwl
                            = sl ? float2_t( 1 ) : float2_t( -1 );
                        for( int q = 0; q < 3; ++ q )
                        {
                            phE[ t ][ q ] = float2_t( 0 );
                        }
                        phE[ t ][ a ] = fb * fl / s[ a ];
                        for( int q = 0; q < 3; ++ q )
                        {
                            cuE[ t ][ q ] = float2_t( 0 );
                        }
                        cuE[ t ][ b ] =  s[ b ] * dwl * fb / det;
                        cuE[ t ][ l ] = -s[ l ] * dwb * fl / det;
                        ++ t;
                    }
                }
            }
        }
        return;
    };

    //  One cell. eta may be a FIRST-ORDER TAYLOR expansion
    //  about
    //  the cell centre ( p_deta 3x6, p_xc the centre );
    //  both in
    //  the LOCAL TRIAD. p_deta == nullptr is the constant
    //  path.
    __host__ __device__ void cell
    ( const idx_t & i, const float2_t ( & eta )[ 6 ], cell_blk_t & blk,
      const float2_t * p_deta = nullptr,
      const float2_t * p_xc = nullptr ) const
    {
        float2_t m1 [ 12 ][ 12 ];
        float2_t kk [ 12 ][ 12 ];
        float2_t m2 [  6 ][  6 ];
        float2_t m12[ 12 ][  6 ];
        for( int e = 0; e < 12; ++ e )
        {
            for( int e2 = 0; e2 < 12; ++ e2 )
            {
                m1 [ e ][ e2 ] = float2_t( 0 );
                kk [ e ][ e2 ] = float2_t( 0 );
            }
            for( int f = 0; f < 6; ++ f )
            {
                m12[ e ][ f ] = float2_t( 0 );
            }
        }
        for( int f = 0; f < 6; ++ f )
        {
            for( int f2 = 0; f2 < 6; ++ f2 )
            {
                m2[ f ][ f2 ] = float2_t( 0 );
            }
        }
        float2_t det_c( 0 );
        for( int qa = 0; qa < 3; ++ qa )
        {
            for( int qb = 0; qb < 3; ++ qb )
            {
                for( int qc = 0; qc < 3; ++ qc )
                {
                    float2_t xi[ 3 ] = { gauss3_t::gq_x( qa ),
                                         gauss3_t::gq_x( qb ),
                                         gauss3_t::gq_x( qc ) };
                    float2_t x[ 3 ], J[ 3 ][ 3 ], det;
                    float2_t phF[ 6 ][ 3 ], phE[ 12 ][ 3 ], cuE[ 12 ][ 3 ];
                    basis_at( i, xi, x, J, det, phF, phE, cuE );
                    const float2_t wgt
                        = gauss3_t::gq_w( qa ) * gauss3_t::gq_w( qb )
                        * gauss3_t::gq_w( qc ) * det;
                    //  --- the tensor AT THIS QUADRATURE
                    //  POINT
                    float2_t eq[ 6 ];
                    for( int q = 0; q < 6; ++ q )
                    {
                        eq[ q ] = eta[ q ];
                    }
                    if( p_deta != nullptr )
                    {
                        const float2_t xc[ 3 ] = { float2_t( 0.5 ),
                                                   float2_t( 0.5 ),
                                                   float2_t( 0.5 ) };
                        float2_t sc[ 3 ];
                        g.scale( i, xc, sc );
                        for( int a = 0; a < 3; ++ a )
                        {
                            const float2_t d
                                = sc[ a ] * ( xi[ a ] - float2_t( 0.5 ) );
                            for( int q = 0; q < 6; ++ q )
                            {
                                eq[ q ] += p_deta[ a * 6 + q ] * d;
                            }
                        }
                    }
                    //  --- eta . curl,  once per local edge
                    float2_t ec[ 12 ][ 3 ];
                    for( int e = 0; e < 12; ++ e )
                    {
                        const float2_t v0 = cuE[ e ][ 0 ];
                        const float2_t v1 = cuE[ e ][ 1 ];
                        const float2_t v2 = cuE[ e ][ 2 ];
                        ec[ e ][ 0 ] = eq[ 0 ] * v0 + eq[ 3 ] * v1
                                     + eq[ 4 ] * v2;
                        ec[ e ][ 1 ] = eq[ 3 ] * v0 + eq[ 1 ] * v1
                                     + eq[ 5 ] * v2;
                        ec[ e ][ 2 ] = eq[ 4 ] * v0 + eq[ 5 ] * v1
                                     + eq[ 2 ] * v2;
                    }
                    //  --- accumulate
                    for( int e = 0; e < 12; ++ e )
                    {
                        for( int e2 = 0; e2 < 12; ++ e2 )
                        {
                            float2_t s1( 0 ), sk( 0 );
                            for( int q = 0; q < 3; ++ q )
                            {
                                s1 += phE[ e ][ q ] * phE[ e2 ][ q ];
                                sk += ec [ e ][ q ] * cuE[ e2 ][ q ];
                            }
                            m1[ e ][ e2 ] += wgt * s1;
                            kk[ e ][ e2 ] += wgt * sk;
                        }
                        //  M12 is NOT symmetric: one
                        //  accumulation
                        //  per ( e, f ) pair, outside the
                        //  e2 loop.
                        for( int f = 0; f < 6; ++ f )
                        {
                            float2_t sm( 0 );
                            for( int q = 0; q < 3; ++ q )
                            {
                                sm += phE[ e ][ q ] * phF[ f ][ q ];
                            }
                            m12[ e ][ f ] += wgt * sm;
                        }
                    }
                    for( int f = 0; f < 6; ++ f )
                    {
                        for( int f2 = 0; f2 < 6; ++ f2 )
                        {
                            float2_t s( 0 );
                            for( int q = 0; q < 3; ++ q )
                            {
                                s += phF[ f ][ q ] * phF[ f2 ][ q ];
                            }
                            m2[ f ][ f2 ] += wgt * s;
                        }
                    }
                    det_c += wgt;
                }
            }
        }
        //  --- store
        blk.detj = float_t( det_c );
        for( int e = 0; e < 12; ++ e )
        {
            for( int e2 = 0; e2 < 12; ++ e2 )
            {
                blk. m1[ e * 12 + e2 ] = float_t( m1[ e ][ e2 ] );
                blk.  k[ e * 12 + e2 ] = float_t( kk[ e ][ e2 ] );
            }
            for( int f = 0; f < 6; ++ f )
            {
                blk.m12[ e * 6 + f ] = float_t( m12[ e ][ f ] );
            }
        }
        for( int f = 0; f < 6; ++ f )
        {
            for( int f2 = 0; f2 < 6; ++ f2 )
            {
                blk.m2[ f * 6 + f2 ] = float_t( m2[ f ][ f2 ] );
            }
        }
        return;
    };
};

};  // namespace mhd_ee::ni::edge_mg
