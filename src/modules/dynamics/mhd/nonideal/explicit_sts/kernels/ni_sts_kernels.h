//  ni_sts_kernels.h -- the __global__ layer of the explicit
//  / STS leg.
//  Only thin kernels live here: each forwards to a ni_t
//  device sweep.
#pragma once

#include "../../../../../../types.h"

namespace mhd_ee::ni
{

template< class bdt_T, class itg_T >
__global__ void ni_cur_k
( const bdt_T b_d, const itg_T f_itg,
  const int bc_e )
{
    return f_itg.cur_sweep( b_d, bc_e );
};

template< class bdt_T, class itg_T >
__global__ void ni_eta_fill_k
    ( const bdt_T b_d, const itg_T f_itg )
{
    return f_itg.eta_fill_sweep( b_d );
};

template< class bdt_T, class itg_T, bool ACC = true >
__global__ void ni_emf_k
( const bdt_T b_d, const itg_T f_itg, const int bc_e,
  const type::float_t chyp, const type::float_t upw )
{
    return f_itg.template emf_sweep< bdt_T, ACC >
        ( b_d, bc_e, chyp, upw );
};

template< class bdt_T, class itg_T >
__global__ void ni_hydro_k
    ( const bdt_T b_d, const itg_T f_itg )
{
    return f_itg.hydro_sweep( b_d );
};

template< class bdt_T, class itg_T >
__global__ void ni_rkc_comb_k
( const bdt_T b_d, const itg_T f_itg,
  const type::float_t mu1,
  const type::float_t nu )
{
    return f_itg.rkc_comb_sweep( b_d, mu1, nu );
};

template< class bdt_T, class itg_T >
__global__ void ni_rkc_roll_k
    ( const bdt_T b_d, const itg_T f_itg )
{
    return f_itg.rkc_roll_sweep( b_d );
};

template< class bdt_T, class itg_T >
__global__ void ni_ene_k
( const bdt_T b_d, const itg_T f_itg, const int step,
  const bool rst_heat )
{
    return f_itg.ene_sweep( b_d, step, rst_heat );
};

template< class bdt_T, class itg_T >
__global__ void ni_dtlim_k
( const bdt_T b_d, const itg_T f_itg,
  type::float_t * p_dt_dif )
{
    return f_itg.dtlim_sweep( b_d, p_dt_dif );
};

}  // namespace mhd_ee::ni
