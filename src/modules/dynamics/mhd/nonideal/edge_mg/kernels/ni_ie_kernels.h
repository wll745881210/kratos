//  ni_ie_kernels.h -- the __global__ layer of the
//  implicit-step kernels.
//  Only kernels live here ( the project rule: `__global__`
//  appears nowhere else ).
//  Each kernel takes its op as a by-value policy object, so
//  the policy type is a
//  compile-time argument and the kernel body never branches
//  on a runtime tag.
#pragma once

#include "../edge_mg_cplx.h"
#include "../edge_mg_data.h"
#include "../edge_mg_geo.h"
#include "../../../../../../utilities/mapping/reduction.h"

namespace mhd_ee::ni::edge_mg
{
using type::  float_t;
using type:: float2_t;

////////////////////////////////////////////////////////////
//  the geometry helpers the kernels below differentiate on.
//  They are host+device inline, and they live here so that
//  the
//  kernels do not depend on include order inside
//  edge_mg_grad.h.
////////////////////////////////////////////////////////////



//==========================================================
//  from edge_mg_eta_dev.h
//==========================================================

template< class op_T >
__global__ void eta_xc_k( const op_T op, const int n_cell )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int ic = flat; ic < n_cell; ic += stride )
    {
        op.apply( ic );
    }
    return;
};

template< class op_T >
__global__ void eta_lat_k( const op_T op, const int n_cell )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int ic = flat; ic < n_cell; ic += stride )
    {
        op.apply( ic );
    }
    return;
};

//==========================================================
//  from edge_mg_grad.h
//==========================================================

template< class op_T >
__global__ void eta_grad_k( const op_T op, const int n_cell )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int ic = flat; ic < n_cell; ic += stride )
    {
        op.apply( ic );
    }
    return;
};

//==========================================================
//  from edge_mg_rep_dev.h
//==========================================================

template< class op_T >
__global__ void rep_rhs_raw_k( const op_T op, const int n_cell )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int ic = flat; ic < n_cell; ic += stride )
    {
        op.apply( ic );
    }
    return;
};

template< class op_T >
__global__ void rep_cell_k( const op_T op, const int n )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int i = flat; i < n; i += stride )
    {
        op.apply( i );
    }
    return;
};

//==========================================================
//  from edge_mg_wb_dev.h
//==========================================================

//  The radial edges on a polar ring are the same physical
//  edge. Give
//  them one EMF, so the circulation of the skipped
//  zero-area theta face
//  vanishes. Groups are disjoint and each one is
//  serial/deterministic.

//  The same groups, written: every edge of group g takes
//  the
//  value val[ g ] ( the average of a ring over its blocks
//  ).
//  With a selection,  the groups it marks only.







//  The same sum without the mean:  the cells of ONE block
//  around the edge,  and their number.  The mean over the
//  cells of all the blocks is taken over the edge space
//  ( multiblock/global_solve.h ).

//  The EMF of an edge is the mean over the blocks of the
//  cells around it  ( the block's edge buffer of the global
//  mean,  by local edge );  a wall-tangent edge is zero
//  under bc_edge == 1.




template< class op_T >
__global__ void wb0_cell_k( const op_T op, const int n )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int i = flat; i < n; i += stride )
    {
        op.apply( i );
    }
    return;
};

template< class op_T >
__global__ void wb1_cell_k( const op_T op, const int n )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int i = flat; i < n; i += stride )
    {
        op.apply( i );
    }
    return;
};

template< class op_T >
__global__ void wb0_edge_k( const op_T op, const int n )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int i = flat; i < n; i += stride )
    {
        op.apply( i );
    }
    return;
};

template< class op_T >
__global__ void wb0_edge_part_k( const op_T op, const int n )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int i = flat; i < n; i += stride )
    {
        op.apply( i );
    }
    return;
};

template< class op_T >
__global__ void wb0_unpack_k( const op_T op, const int n )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int i = flat; i < n; i += stride )
    {
        op.apply( i );
    }
    return;
};

template< class op_T >
__global__ void wb1_pack_k( const op_T op, const int n )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int i = flat; i < n; i += stride )
    {
        op.apply( i );
    }
    return;
};

template< class op_T >
__global__ void wb0_face_k( const op_T op, const int n )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int i = flat; i < n; i += stride )
    {
        op.apply( i );
    }
    return;
};

template< class op_T >
__global__ void wb1_face_k( const op_T op, const int n )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int i = flat; i < n; i += stride )
    {
        op.apply( i );
    }
    return;
};

template< class op_T >
__global__ void ni_pole_emf_k( const op_T op, const int n )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int i = flat; i < n; i += stride )
    {
        op.apply( i );
    }
    return;
};

template< class op_T >
__global__ void ni_pole_set_k( const op_T op, const int n )
{
    const int flat   = int( blockIdx.x * blockDim.x + threadIdx.x );
    const int stride = int( blockDim.x * gridDim.x );
    for( int i = flat; i < n; i += stride )
    {
        op.apply( i );
    }
    return;
};

//  |div b| of the CT state,  one thread per cell along r.
//  Naive on purpose:  it reads the very face fluxes the
//  write-back will have to preserve,  so a stuck value here
//  means the view is mis-wired, not that the physics is
//  off.

template< class op_T >
__global__ void ee_div_k( const op_T op )
{
    idx_t i( 0, int( blockIdx.x ), int( blockIdx.y ) );
    for( int j = threadIdx.x; j < op.n0; j += blockDim.x )
    {
        i[ 0 ] = j;
        op.apply( i );
    }
    return;
};

}  // namespace mhd_ee::ni::edge_mg
