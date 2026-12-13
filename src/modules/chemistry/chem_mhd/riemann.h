#pragma once

#include "../../dynamics/mhd/riemann/hlld.h"
#include "../../../utilities/phys/constants.h"
#include "../chem_hydro/base_gen.h"

namespace chemistry::mhd
{
//////////////////////////////////////////////////////////
// Riemann solver with chemistry (MHD)

template< typename T >
using rie_mh_t = dynamics::mhd::riemann::hlld_t< T >;

// HLLD core for the hydro-magnetic fields, plus passive
// upwind advection of the species.
//
// The species fluxes are NORMALIZED so that their mass content
// sums to the mass flux EXACTLY,
//     sum_n flx_n * mcgs_n  =  m_A * flx[ rho ].
// Without the normalization the reconstructed w can make the
// species - carried mass differ from the mass flux.
template< class derived_T = crtp::dummy_t >
struct rie_t : crtp::helper_t< rie_t, derived_T, rie_mh_t >
{
    ////////// Types //////////
    __crtp_def_self__( rie_t, derived_T );
    using super_t
        = crtp::helper_t< rie_t, derived_T, rie_mh_t >;

    ////////// Device-side interface //////////
    template< class f_T, class eos_T, class dat_T >
    __device__ void eval
    ( f_T * flx, f_T * wli, f_T * wri, const eos_T & f_eos,
      const dat_T & d ) const
    {
        super_t::eval  ( flx, wli, wri,  f_eos, d );
        const f_T * w ( flx[ idx::rho ] > 0 ? wli : wri );
        f_T  norm( 0 );
        for( int n = 0; n < f_eos.n_sps; ++ n )
            norm += w[ n + f_eos.n_hva ] * f_eos.mcgs( n );
        if( norm <= 0 || __isinf( norm )
                      || __isnan( norm ) )
            norm = 0;
        else
            norm = flx[ idx::rho ] / norm * phys::cgs::ma;
        for( int n = 0; n < f_eos.n_sps; ++ n )
            flx[ n + f_eos.n_hva ] = norm * w[ n + f_eos.n_hva ];
    };
};

// Two-wave HLLE alternative for positivity / robustness
// comparisons.  The default chemistry HLLD path is unchanged.
template< class derived_T = crtp::dummy_t >
struct rie_hlle_t : crtp::helper_t
    < rie_hlle_t, derived_T, rie_mh_t >
{
    __crtp_def_self__( rie_hlle_t, derived_T );
    using super_t
        = crtp::helper_t< rie_hlle_t, derived_T, rie_mh_t >;

    template< class f_T, class eos_T, class dat_T >
    __device__ void eval
    ( f_T * flx, f_T * wli, f_T * wri, const eos_T & f_eos,
      const dat_T & d ) const
    {
        constexpr int n_wave = 8;
        const f_T bx = wli[ idx::bcc ];
        f_T ul[ n_wave ], ur[ n_wave ];
        f_T fl[ n_wave ], fr[ n_wave ];
        const auto prepare = [ & ]
        ( f_T * u, f_T * flux, f_T * w, f_T & cf )
        {
            f_T pm = bx * bx / 2, cs;
            for( int a = 1; a <= 2; ++ a )
            {
                const int n = idx::bcc + a;
                pm += w[ n ] * w[ n ] / 2;
                u[ n ] = w[ n ];
            }
            const f_T gam1 = f_T( 1 )
                / f_eos.et_cs( u[ idx::ene ], cs, w );
            for( int n = idx::mom; n < idx::mom + 3; ++ n )
                u[ n ] = w[ idx::rho ] * w[ n ];
            u[ idx::rho ] = w[ idx::rho ];
            u[ idx::ene ] += pm;
            u[ idx::bcc ] = bx;
            f_T b2[ 3 ] = { bx * bx,
                w[ idx::bcc + 1 ] * w[ idx::bcc + 1 ],
                w[ idx::bcc + 2 ] * w[ idx::bcc + 2 ] };
            cf = f_eos.c_fms( w, b2, gam1 + 1, 0 );
            this->f_flux( flux, u, w, w[ idx::ene ] + pm, bx );
        };
        f_T cfl, cfr;
        prepare( ul, fl, wli, cfl );
        prepare( ur, fr, wri, cfr );
        fl[ idx::bcc ] = 0;
        fr[ idx::bcc ] = 0;
        const f_T sl = utils::min
            ( wli[ idx::mom ] - cfl,
              wri[ idx::mom ] - cfr );
        const f_T sr = utils::max
            ( wli[ idx::mom ] + cfl,
              wri[ idx::mom ] + cfr );
        flx[ idx::bcc ] = 0;
        if( sl >= 0 || sr <= 0 )
        {
            const f_T * f = sl >= 0 ? fl : fr;
            for( int n = 0; n < n_wave; ++ n )
                flx[ n ] = f[ n ];
        }
        else
        {
            for( int n = 0; n < n_wave; ++ n )
                flx[ n ] = ( sr * fl[ n ] - sl * fr[ n ]
                    + sl * sr * ( ur[ n ] - ul[ n ] ) )
                    / ( sr - sl );
        }
        const f_T * w = flx[ idx::rho ] > 0 ? wli : wri;
        f_T norm( 0 );
        for( int n = 0; n < f_eos.n_sps; ++ n )
            norm += w[ n + f_eos.n_hva ] * f_eos.mcgs( n );
        if( norm <= 0 || __isinf( norm ) || __isnan( norm ) )
            norm = 0;
        else
            norm = flx[ idx::rho ] / norm * phys::cgs::ma;
        for( int n = 0; n < f_eos.n_sps; ++ n )
            flx[ n + f_eos.n_hva ]
                = norm * w[ n + f_eos.n_hva ];
    };
};
};                         // namespace chemistry::mhd
