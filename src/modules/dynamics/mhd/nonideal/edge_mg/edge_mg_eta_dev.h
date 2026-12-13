#pragma once

#include <algorithm>
#include "../../../../../utilities/mapping/mapping.h"
#include <cstddef>
#include <tuple>

#include "../../../../../../src/device/device.h"
#include "../../../../../../src/mesh/geometry/geometry.h"
#include "../../../../../../src/mesh/types/dat_3d.h"
#include "../../../../../../src/types.h"
#include "edge_mg_grad.h"

//  the __global__ layer of this file lives in the kernels/
//  subdirectory here.
#include "kernels/ni_ie_kernels.h"

//  The eta lattice, packed on the device where eta already
//  is
//  ( no host repack ): the cell box is geo.n_ceff, axis 0
//  fast,
//  the read ghost-aware via dat_3d_t::at. A copy of
//  float_t, so
//  bit-identical to the host. The sub-cell stretch builds
//  the
//  cell centres on the device too.

namespace mhd_ee::ni::edge_mg
{

using type::  idx_t;
using type::float_t;

////////////////////////////////////////////////////////////
//  op:  eta ( ghost-aware ) -> the per-cell lattice
////////////////////////////////////////////////////////////

struct eta_lat_t
{
    mesh::dat_3d_t< float_t > eta;
    idx_t                     n_ceff;
    float2_t *                p_lat  { nullptr };
    int                       n_cell { 0 };

    __device__ void apply( const int & ic ) const
    {
        //  the cell box,  axis 0 fastest -- the same flat
        //  index the assembly uses
        int q0, r0, q1, r1;
        utils::divmod( q0, r0, ic, int( n_ceff[ 0 ] ) );
        utils::divmod( q1, r1, q0, int( n_ceff[ 1 ] ) );
        const idx_t i( r0, r1, q1 );
        //  ghost-aware read: at( ) adds n_gh and walks the
        //  padded box,  so the ghost ring is never touched
        //  from inside the cell box
        const float_t * et = eta.at( i );
        const std::size_t o = std::size_t( ic ) * 6;
        for( int q = 0; q < 6; ++ q )
        {
            p_lat[ o + std::size_t( q ) ] = float2_t( et[ q ] );
        }
        return;
    };

    __host__ std::tuple< dim3, dim3, int >
    resource( const int & n_th_lim ) const;

    //  One launch and one barrier: pack eta where eta
    //  already is.
    __host__ static void launch
    ( device::base_t & dev, const mesh::geo_t & geo,
      const mesh::dat_3d_t< float_t > & eta,
      float2_t * p_lat, const int & n_th_lim );
};


////////////////////////////////////////////////////////////
//  The eta lattice,  packed on the device:  one kernel,  no
//  per-cell host traffic inside the implicit step.
//
//  The sync is here so the lattice is complete when the
//  caller returns;  a caller that keeps its own barrier can
//  drop it.
////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////
//  THE SUB-CELL STRETCH ( optional ).
//
//  `par.subcell` needs one more per-cell lattice:  the CELL
//  CENTRE x_c  ( 3 float2_t a cell ),  fed to
//  eta( x ) = eta_c + grad . ( x - x_c ). Building it on
//  the
//  host costs nc transcendentals -- sin, cos and an arccos
//  -- plus an upload.
//
//  `eta_centre` is  __host__ __device__  ( it and its three
//  helpers live in edge_mg_grad.h ), so the loop moves to
//  the
//  device as it stands.  What does NOT move bit-exactly is
//  sin/cos/acos themselves: the CUDA and the libm versions
//  round differently,  so this one is compared with a
//  tolerance,  NOT with rel == 0 -- and the arccos at the
//  theta midpoint is ill-conditioned near the pole, so both
//  the max absolute and the norm-wise relative error are
//  reported.
////////////////////////////////////////////////////////////

struct eta_xc_t
{
    geo_sph_t  g;
    idx_t      n_ceff;
    float2_t * p_xc   { nullptr };
    int        n_cell { 0 };

    __device__ void apply( const int & ic ) const
    {
        int q0, r0, q1, r1;
        utils::divmod( q0, r0, ic, int( n_ceff[ 0 ] ) );
        utils::divmod( q1, r1, q0, int( n_ceff[ 1 ] ) );
        const idx_t i( r0, r1, q1 );
        float2_t xx[ 3 ];
        g.centre_x( i, xx );
        const std::size_t o = std::size_t( ic ) * 3;
        for( int q = 0; q < 3; ++ q )
        {
            p_xc[ o + std::size_t( q ) ] = xx[ q ];
        }
        return;
    };

    __host__ std::tuple< dim3, dim3, int >
    resource( const int & n_th_lim ) const;

    //  One launch and one barrier: the cell centres on the
    //  device.
    __host__ static void launch
    ( device::base_t & dev, const geo_sph_t & g,
      const idx_t & n_ceff, float2_t * p_xc, const int & n_th_lim );
};


};  // namespace edge_mg
