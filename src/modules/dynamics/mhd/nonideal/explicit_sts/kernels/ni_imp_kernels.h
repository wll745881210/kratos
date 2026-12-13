//  ni_imp_kernels.h -- the __global__ layer of the
//  face-centred implicit
//  leg ( mode = 2 ). Thin kernels forward to the implicit_t
//  object.
#pragma once

#include "../../../../../../types.h"
#include "../../../../../../utilities/functions.h"
#include "../../../../../../utilities/mapping/reduction.h"

namespace mhd_ee::ni
{
using type::float_t;

template< class bdt_T, class imp_T, bool TO_X >
__global__ void ni_imp_cp_k( const bdt_T, const imp_T );
template< class bdt_T, class imp_T, class eta_T >
__global__ void ni_gs_k
( const bdt_T, const imp_T, const eta_T, const int );
template< class bdt_T, class imp_T, auto V >
__global__ void ni_imp_wrap_k( const bdt_T, const imp_T );
template< class bdt_T, class imp_T, class eta_T >
__global__ void ni_imp_res_k
( const bdt_T, const imp_T, const eta_T, float_t * );

////////////////////////////////////////////////////////////
//  The implicit-diffusion operator object


////////////////////////////////////////////////////////////
//  Thin kernels ( forward to the object )

template< class bdt_T, class imp_T, bool TO_X >
__global__ void ni_imp_cp_k
( const bdt_T b_d, const imp_T f_imp )
{
    const auto & geo  = b_d.geo;
    type::idx_t  i    = { 0, int( blockIdx.x ),
                               int( blockIdx.y ) };
    const int n_feff  = blockDim.x + ( blockIdx.z + 1 ==
                                       gridDim.z ? 1 : 0 );
    for( int j = threadIdx.x; j < n_feff; j += blockDim.x )
    {
        i[ 0 ] = blockDim.x * blockIdx.z + j;
        for( int a = 0; a < geo.n_dim; ++ a )
        {
            if( TO_X )  f_imp.cp_to_x ( b_d, i, a );
            else        f_imp.cp_to_bf( b_d, i, a );
        }
    }
    return;
};

template< class bdt_T, class imp_T, class eta_T >
__global__ void ni_gs_k
( const bdt_T b_d, const imp_T f_imp, const eta_T f_eta,
  const int stg )
{
    return f_imp.gs_sweep( b_d, stg, f_eta );
};

template< class bdt_T, class imp_T, auto V >
__global__ void ni_imp_wrap_k
( const bdt_T b_d, const imp_T f_imp )
{
    const auto & geo  = b_d.geo;
    auto       & v    = b_d.fld.*V;
    const auto & ng   = v.n_gh;
    const auto & nc   = v.n_cell;
    type::idx_t  i;
    //  Cover the full padded box ( including the ghost
    //  shell );  logical indices start at - n_gh.
    i[ 0 ] = blockDim.x * int( blockIdx.z )
             + int( threadIdx.x ) - ng[ 0 ];
    i[ 1 ] = int( blockIdx.x ) - ng[ 1 ];
    i[ 2 ] = int( blockIdx.y ) - ng[ 2 ];
    if( i[ 0 ] >= nc[ 0 ] - ng[ 0 ] )
        return;
    for( int a = 0; a < geo.n_dim; ++ a )
        f_imp.wrap_face( b_d, i, a, v );
    return;
};

template< class bdt_T, class imp_T, class eta_T >
__global__ void ni_imp_res_k
( const bdt_T b_d, const imp_T f_imp, const eta_T f_eta,
  float_t * out )
{
    __dyn_shared__( float_t, mx );
    float_t      acc  ( 0 );
    const auto & geo  = b_d.geo;
    type::idx_t  i    = { 0, int( blockIdx.x ),
                               int( blockIdx.y ) };
    const int n_feff  = blockDim.x + ( blockIdx.z + 1 ==
                                       gridDim.z ? 1 : 0 );
    for( int j = threadIdx.x; j < n_feff; j += blockDim.x )
    {
        i[ 0 ] = blockDim.x * blockIdx.z + j;
        for( int a = 0; a < geo.n_dim; ++ a )
            acc = utils::max
                ( acc, f_imp.residual( b_d, i, a, f_eta ) );
    }
    mx[ threadIdx.x ] = acc;
    __syncthreads(  );
    utils::block_reduce< float_t, __max1 >
        ( mx, blockDim.x );
    if( threadIdx.x == 0 )
        utils::atomic_max( out, mx[ 0 ] );
    return;
};


}  // namespace mhd_ee::ni
