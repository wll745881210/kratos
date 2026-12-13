#pragma once

#include "../../../../../../src/types.h"
#include "../../../../../../src/utilities/functions.h"

//  The eta tensor of one cell: eta = ( eo + ea ) I - ea b
//  b,
//  b = B / |B| ( Ohmic + ambipolar, the symmetric part;
//  Hall is
//  antisymmetric and stays on the explicit leg ). |B| = 0
//  gives
//  b = 0, eta = eo I ( finite, SPD ). Voigt order, local
//  spherical triad. One algebra shared by the fill kernel
//  and the
//  gate.

namespace mhd_ee::ni
{
using type::float_t;

struct eta_tensor_t
{
    template< class f2_T >
    __host__ __device__ static void fill
    ( const f2_T & eo, const f2_T & ea, f2_T ( & bh )[ 3 ],
      f2_T ( & et )[ 6 ] )
    {
        f2_T b2( 0 );
        for( int a = 0; a < 3; ++ a )
        {
            b2 += bh[ a ] * bh[ a ];
        }
        f2_T ea_iso( 0 );
        if( b2 > f2_T( 0 ) )
        {
            ea_iso = ea;
            //  __sqrt1 is a DEVICE intrinsic; sqrt() is the
            //  same round-to-nearest instruction on the
            //  host,
            //  so the device bits do not change.
#if defined( __CUDA_ARCH__ )
            const f2_T sn = __sqrt1( b2 );
#else
            const f2_T sn = sqrt( b2 );
#endif
            for( int a = 0; a < 3; ++ a )
            {
                bh[ a ] /= sn;
            }
        }
        const f2_T dg( eo + ea_iso );
        et[ 0 ] = dg - ea_iso * bh[ 0 ] * bh[ 0 ];
        et[ 1 ] = dg - ea_iso * bh[ 1 ] * bh[ 1 ];
        et[ 2 ] = dg - ea_iso * bh[ 2 ] * bh[ 2 ];
        et[ 3 ] =    - ea_iso * bh[ 0 ] * bh[ 1 ];
        et[ 4 ] =    - ea_iso * bh[ 0 ] * bh[ 2 ];
        et[ 5 ] =    - ea_iso * bh[ 1 ] * bh[ 2 ];
        return;
    };
};

};  // namespace mhd_ee::ni
