#include "pole_rebin.h"

namespace dynamics::mhd::integrator
{

__host__ mhd_rebin_t::mhd_rebin_t(  )
{
    rebin_bf = 1;
    n_taper_ = 3;
    return;
};

__host__ void mhd_rebin_t::read( const input & args )
{
    mesh::rebin_t::read( args );
    rebin_bf = args.get< int >
             ( "mesh", "pole_rebin_bf", rebin_bf );
    n_taper_ = args.get< int >
             ( "mesh", "pole_rebin_ntaper", n_taper_ );
    if( n_taper_ < 1 )
        n_taper_ = 1;
    return;
};

};                          // namespace dynamics::mhd::integrator
