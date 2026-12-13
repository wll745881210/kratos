#include "edge_mg_geo.h"

#include <vector>

////////////////////////////////////////////////////////////
//  The host half of the geometry policy switch.
//
//  `pole_flags` is the ONE place that decides whether the
//  theta axis reaches a pole; `geo_*_from` validate an
//  arbitrary `mesh::geo_t` and fill the Cartesian or the
//  spherical policy object.  The policy objects themselves
//  and their `map` / `node_x` stay in the header:  they are
//  `__host__ __device__`,  and the kernels need them.

namespace mhd_ee::ni::edge_mg
{

__host__ bool geo_sph_t::from
( const geo_t & geo, const geo_t & geo_d, geo_sph_t & g )
{
    //  the TYPE check first: without it a cartesian block
    //  is
    //  happily read as a spherical one ( the uniform-grid
    //  test
    //  passes ), and the "wrong" answer looks like a device
    //  bug rather than a dispatch bug.
    if( geo.geo_type != geo_t::spherical )
    {
        return false;
    }
    //  a stretched phi axis does not exist in this module
    if( ! geo.is_uniform[ 2 ] )
    {
        return false;
    }
    g.n_gh = geo.n_gh;
    //  ---- r:  the analytic path stays bit-identical,  the
    //  stretched one carries the block's face table.  The
    //  device copy is required for the kernels; the host
    //  copy
    //  for the face areas and the write-back tables.
    if( geo.is_uniform[ 0 ] )
    {
        g.r0 = geo.x_fc( 0, 0 );
        g.dr = geo.dx_f( 0, idx_t( 0 ) );
    }
    else
    {
        if( geo.xf[ 0 ] == nullptr || geo.xv[ 0 ] == nullptr )
        {
            return false;
        }
        g.xfh[ 0 ] = geo  .xf[ 0 ];
        g.xfd[ 0 ] = geo_d.xf[ 0 ];   //  null on the host-only path
        g.xvh[ 0 ] = geo  .xv[ 0 ];
        g.xvd[ 0 ] = geo_d.xv[ 0 ];
        g.tab_r    = true;
    }
    //  ---- theta
    if( geo.is_uniform[ 1 ] )
    {
        g.th0 = geo.x_fc( 1, 0 );
        g.dth = geo.dx_f( 1, idx_t( 0 ) );
    }
    else
    {
        if( geo.xf[ 1 ] == nullptr || geo.xv[ 1 ] == nullptr )
        {
            return false;
        }
        g.xfh[ 1 ] = geo  .xf[ 1 ];
        g.xfd[ 1 ] = geo_d.xf[ 1 ];   //  null on the host-only path
        g.xvh[ 1 ] = geo  .xv[ 1 ];
        g.xvd[ 1 ] = geo_d.xv[ 1 ];
        g.tab_th   = true;
    }
    g.ph0 = geo.x_fc( 2, 0 );
    g.dph = geo.dx_f( 2, idx_t( 0 ) );
    //  ---- the poles, decided WITH A TOLERANCE, by the ONE
    //  test above
    //  ( pole_flags -- so the policy and every cplx_t of
    //  this block agree ).
    pole_flags( geo, geo.n_ceff, g.pole_lo, g.pole_hi );
    return true;
};

//  Host-only build:  the write-back tables never reach a
//  kernel,  so the device table is left null ( a device use
//  of this object would crash instead of silently reading a
//  host pointer ).
__host__ bool geo_sph_t::from
( const geo_t & geo, geo_sph_t & g )
{
    geo_t none;
    none.n_gh = geo.n_gh;
    return from( geo, none, g );
};

__host__ bool geo_cart_t::from
( const geo_t & geo, geo_cart_t & g )
{
    for( int a = 0; a < 3; ++ a )
    {
        if( ! geo.is_uniform[ a ] )
        {
            return false;
        }
        g.x0[ a ] = geo.x_fc( a, 0 );
        g.dx[ a ] = geo.dx_f( a, idx_t( 0 ) );
    }
    return true;
};
__host__ void geo_sph_t::pole_flags
( const mesh::geo_t & geo, const idx_t & n_ceff, bool & lo, bool & hi )
{
    lo = false;
    hi = false;
    if( geo.geo_type != geo_t::spherical )
    {
        return;
    }
    const float2_t th0 = geo.x_fc( 1, 0 );
    //  the high wall from the FACE coordinate itself,  not
    //  from  th0 + n * dth  ( that is only the uniform
    //  formula and reads a stretched theta wrong ).
    const float2_t th1 = geo.x_fc( 1, int( n_ceff[ 1 ] ) );
    lo = is_axis( th0 );
    hi = is_axis( th1 );
    return;
};
__host__ bool geo_sph_t::is_axis( const float2_t & th )
{
    //  Match meshgen::sph_t::surface and the ideal CT
    //  edge-length snap.
    //  In particular, float pi has |sin(theta)| = 8.74e-8:
    //  the old
    //  1e-8 test left the south pole as an FE degree of
    //  freedom while
    //  CT had already assigned its face zero area.
    return std::fabs( std::sin( th ) ) < float2_t( 1.e-6 );
};

__host__ void geo_cart_t::triad
( const idx_t &, float_t ( & T )[ 9 ] ) const
{
    T[ 0 ] = 1; T[ 1 ] = 0; T[ 2 ] = 0;
    T[ 3 ] = 0; T[ 4 ] = 1; T[ 5 ] = 0;
    T[ 6 ] = 0; T[ 7 ] = 0; T[ 8 ] = 1;
    return;
};

__host__ void geo_sph_t::triad
( const idx_t & i, float_t ( & T )[ 9 ] ) const
{
    const float_t th = float_t( theta_centre( int( i[ 1 ] ) ) );
    const float_t ph = float_t( phi_centre( int( i[ 2 ] ) ) );
    const float_t st = sin( th ), ct = cos( th );
    const float_t sp = sin( ph ), cp = cos( ph );
    T[ 0 ] = st * cp; T[ 1 ] = st * sp; T[ 2 ] = ct;
    T[ 3 ] = ct * cp; T[ 4 ] = ct * sp; T[ 5 ] = - st;
    T[ 6 ] = - sp;    T[ 7 ] = cp;      T[ 8 ] = 0;
    return;
};

};    // namespace mhd_ee::ni::edge_mg
