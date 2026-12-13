#pragma once

#include "../../../../../../src/types.h"
#include "../../../../../../src/mesh/geometry/geometry.h"
#include "../../../../../../src/utilities/functions.h"

////////////////////////////////////////////////////////////
//  Geometry policies for the assembly.
//
//  A policy answers ONE question,  in the exact form the
//  weak form needs:
//
//      at cell i and local coordinate xi in [0,1]^3,
//      give  x,  J = [ dx/dxi_0 | dx/dxi_1 | dx/dxi_2 ]
//      ( ALREADY multiplied by the cell's spans )  and
//      det J.
//
//  The Jacobian must be ANALYTIC,  never a trilinear map of
//  the eight corners:  on a sphere that map is a chord in
//  every curved direction,  which is singular exactly where
//  the sphere is special -- det J = 0 at n_phi = 1, and the
//  boundary load is far too large at small n_phi.
//
//  Policies are plain POD structs and are passed to the
//  kernels BY VALUE,  so no device-side pointer chasing and
//  no virtual dispatch.
//
//  Only the cartesian policy is implemented here.  The
//  spherical one ( mu = cos(theta) parameterisation ) needs
//  only its own `map` / `node_x`,  because the assembly
//  kernel is templated on the policy.

namespace mhd_ee::ni::edge_mg
{

using type::   idx_t;
using type:: float_t;
using type::float2_t;
using mesh::   geo_t;

////////////////////////////////////////////////////////////
//  THE POLE TEST -- and the only place it is written down.
//
//  Never test theta == 0: a mesh that starts at 1e-14, or a
//  theta
//  grid built from a mu grid, gives sin(theta) ~ 1e-16
//  rather than 0,
//  and then the phi edges on that ring have a length that
//  is small but
//  NOT zero -- the matrix is singular in exact arithmetic
//  and merely
//  awful in floating point. The criterion is relative to
//  the ring's
//  own circumference: sin(theta) < tol means "this ring is
//  the axis".  tol = 1e-6 matches the zero-area snap in
//  meshgen::sph_t::surface and the ideal CT edge lengths;
//  using a smaller tolerance here would make the south-pole
//  float-pi face live in FE but degenerate in CT.
//
//  TWO consumers,  and they must never disagree:
//  geo_sph_from writes the flags into the policy, and every
//  cplx_t of a block takes them from pole_flags ( below ).
//  A
//  complex built WITHOUT them keeps the zero-length phi
//  edges
//  on the axis as ordinary degrees of freedom,  so
//  `M1 + dt K` is near singular there and the CG silently
//  returns without converging.

//////////////////////////////////////////////////////////
//  Cartesian ( uniform or stretched along each axis ).
//
//  Built on the host from the block's geo_t: the coordinate
//  table gives the cell faces, so a stretched grid needs no
//  extra data -- x_fc is reproduced from x0 + i * dx only
//  when the axis is uniform,  which setup() checks.

struct geo_cart_t
{
    ////////// Data //////////
    float2_t  x0[ 3 ];      // coordinate of the first cell face
    float2_t  dx[ 3 ];      // cell size ( of THIS block )

    ////////// Functions //////////
    __host__ __device__ void map
    ( const idx_t & i, const float2_t ( & xi )[ 3 ],
      float2_t ( & x )[ 3 ], float2_t ( & J )[ 3 ][ 3 ],
      float2_t & det ) const
    {
        for( int a = 0; a < 3; ++ a )
        {
            x[ a ]      = x0[ a ] + ( float2_t( i[ a ] ) + xi[ a ] )
                        * dx[ a ];
            for( int q = 0; q < 3; ++ q )
            {
                J[ a ][ q ] = ( a == q ) ? dx[ a ] : float2_t( 0 );
            }
        }
        det = dx[ 0 ] * dx[ 1 ] * dx[ 2 ];
        return;
    };

    //  The metric:  the arc length per unit xi along the
    //  three directions.  The assembly works in the local
    //  orthonormal triad,  so these three numbers ( not the
    //  Jacobian ) are what it needs.
    __host__ __device__ void scale
    ( const idx_t &, const float2_t ( & )[ 3 ],
      float2_t ( & s )[ 3 ] ) const
    {
        s[ 0 ] = dx[ 0 ];
        s[ 1 ] = dx[ 1 ];
        s[ 2 ] = dx[ 2 ];
        return;
    };

    //  A NODE ( unwrapped ) to a point: edge vectors are
    //  built from it, and on a periodic axis the node index
    //  n_a is a real, distinct coordinate, so two nodes one
    //  period apart are NOT the same point.
    __host__ __device__ void node_x
    ( const idx_t & nd, float2_t ( & x )[ 3 ] ) const
    {
        for( int a = 0; a < 3; ++ a )
        {
            x[ a ] = x0[ a ] + float2_t( nd[ a ] ) * dx[ a ];
        }
        return;
    };

    //  The cell-centre local triad in the block frame:  the
    //  identity for a Cartesian block.
    __host__ void triad
    ( const idx_t & i, float_t ( & T )[ 9 ] ) const;

    //  Build the policy of one block from its geo_t; false
    //  when
    //  the block is not a uniform Cartesian box.
    __host__ static bool from( const geo_t & geo, geo_cart_t & g );
};

////////////////////////////////////////////////////////////
//  Spherical ( r, theta, phi ) with the theta direction
//  parametrised uniformly in  mu = cos( theta ),  NOT in
//  theta.
//
//  This single choice is what makes the pole converge:
//  with a theta parametrisation the
//  polar cell's energy integrand is (d_theta w)^2 / sin
//  theta
//  with  d_theta w  constant,  i.e. ~ 1/theta -- a log
//  divergence, rate 1.00. In mu the poloidal flux function
//  psi = r sin(theta) A_phi  is a polynomial near the axis,
//  and  d(theta)/d(xi) = dmu / sin(theta)  cancels the
//  sin(theta) of the volume element:
//
//  det J = dr * dmu * dphi * r^2 ( finite at the pole )
//
//  and no basis function carries a 1/sin(theta).
//
//  A rate near 1.0 on the global mesh is the signature of a
//  theta-uniform policy running instead of this one.

struct geo_sph_t
{
    //  set by geo_sph_from with a tolerance on sin(theta);
    //  see there.
    bool pole_lo { false };
    bool pole_hi { false };

    ////////// Data //////////
    float2_t   r0,  dr;      // r = r0 + i0 * dr   (+ xi0)
    float2_t  th0, dth;      // theta at the cell faces
    float2_t  ph0, dph;      // phi at the cell faces ( dph = 2 pi
                             // when the phi axis is thin )
    //  Stretched ( non-uniform ) r / theta:  the face
    //  coordinates live in the block's geo tables.  One POD
    //  is passed both to the host ( face areas, the write-
    //  back tables ) and to the kernels, so it carries both
    //  the host and the device table; each compilation pass
    //  dereferences only the one it can.  `stretch` false
    //  keeps the uniform path bit-identical ( no table read
    //  ).
    const float_t * xfh[ 2 ] { nullptr, nullptr };
    const float_t * xfd[ 2 ] { nullptr, nullptr };
    //  The cell centres are the MESH's own numbers, not a
    //  second
    //  convention: a stretched block stores them in `xv` (
    //  the
    //  r^3 centroid radially, the sin-weighted theta centre
    //  angularly ), and re-deriving them from the two faces
    //  would differ at O(h^2). Only the tab path reads
    //  them.
    const float_t * xvh[ 2 ] { nullptr, nullptr };
    const float_t * xvd[ 2 ] { nullptr, nullptr };
    int               n_gh { 0 };
    bool            tab_r { false };
    bool           tab_th { false };

    ////////// Functions //////////
    __host__ __device__ float2_t xf_tab
    ( const int & a, const int & i ) const
    {
#ifdef __CUDA_ARCH__
        return xfd[ a ][ i + n_gh ];
#else
        return xfh[ a ][ i + n_gh ];
#endif
    };

    __host__ __device__ float2_t xv_tab
    ( const int & a, const int & i ) const
    {
#ifdef __CUDA_ARCH__
        return xvd[ a ][ i + n_gh ];
#else
        return xvh[ a ][ i + n_gh ];
#endif
    };

    //  The NODE ( face ) coordinates and the spacing of the
    //  cell
    //  that starts there.  The uniform path is the analytic
    //  expression; a stretched axis reads its own face
    //  table.
    __host__ __device__ float2_t r_node( const int & i ) const
    {
        return tab_r ? xf_tab( 0, i ) : r0 + float2_t( i ) * dr;
    };
    __host__ __device__ float2_t th_node( const int & j ) const
    {
        return tab_th ? xf_tab( 1, j ) : th0 + float2_t( j ) * dth;
    };
    __host__ __device__ float2_t dr_cell( const int & i ) const
    {
        return tab_r ? xf_tab( 0, i + 1 ) - xf_tab( 0, i ) : dr;
    };
    __host__ __device__ float2_t dth_cell( const int & j ) const
    {
        return tab_th ? xf_tab( 1, j + 1 ) - xf_tab( 1, j ) : dth;
    };

    //  The cell centres. Uniform: the analytic expressions
    //  the kernels always used ( bit-identical ).
    //  Stretched:
    //  the mesh's own `xv` entry,  so the point where the
    //  tensor is sampled is the point the mesh calls a
    //  centre.
    __host__ __device__ float2_t r_centre( const int & i ) const
    {
        return tab_r
             ? xv_tab( 0, i )
             : r0 + ( float2_t( i ) + float2_t( 0.5 ) ) * dr;
    };

    __host__ __device__ float2_t theta_centre
    ( const int & j ) const
    {
        if( tab_th )
        {
            return xv_tab( 1, j );
        }
        const float2_t ta = th0 + float2_t( j ) * dth;
        const float2_t ma = cos( ta );
        const float2_t mb = cos( ta + dth );
        return acos( float2_t( 0.5 ) * ( ma + mb ) );
    };

    __host__ __device__ float2_t phi_centre( const int & k ) const
    {
        return ph0 + ( float2_t( k ) + float2_t( 0.5 ) ) * dph;
    };

    //  One quadrature point:  the coordinates and the three
    //  metric factors. `map` and `scale` share this, so the
    //  triad the assembly uses and the Jacobian it
    //  differentiates
    //  are always the same point.
    struct pt_t
    {
        float2_t r, drdxi, th, st, ct, dtdxi, ph, sp, cp;
        float2_t ma, mb;   //  cos of the two theta faces
    };

    __host__ __device__ void point
    ( const idx_t & i, const float2_t ( & xi )[ 3 ], pt_t & p ) const
    {
        float2_t r, drdxi, ma, mb;
        if( tab_r )
        {
            const float2_t ra = xf_tab( 0, i[ 0 ] );
            const float2_t rb = xf_tab( 0, i[ 0 ] + 1 );
            r     = ra + xi[ 0 ] * ( rb - ra );
            drdxi = rb - ra;
        }
        else
        {
            r     = r0 + ( float2_t( i[ 0 ] ) + xi[ 0 ] ) * dr;
            drdxi = dr;
        }
        if( tab_th )
        {
            ma = cos( xf_tab( 1, i[ 1 ] ) );
            mb = cos( xf_tab( 1, i[ 1 ] + 1 ) );
        }
        else
        {
            const float2_t ta = th0
                + float2_t( i[ 1 ] ) * dth;
            ma = cos( ta );
            mb = cos( ta + dth );
        }
        const float2_t mu = ma + xi[ 1 ] * ( mb - ma );
        //  theta from mu,  numerically stable near mu = 1:
        //  arccos( 1 - eps ) loses ~ sqrt( eps_machine/eps
        //  )
        const float2_t th = float2_t( 2 )
            * asin( sqrt( __max1( float2_t( 0.5 )
                                * ( float2_t( 1 ) - mu ),
                                float2_t( 0 ) ) ) );
        const float2_t st = sin( th );
        const float2_t ct = cos( th );
        const float2_t dtdxi = -( mb - ma )
                             / __max1( st, float2_t( 1.e-30 ) );
        const float2_t ph = ph0
            + ( float2_t( i[ 2 ] ) + xi[ 2 ] ) * dph;
        const float2_t sp = sin( ph );
        const float2_t cp = cos( ph );
        p.r = r;      p.drdxi = drdxi;
        p.th = th;    p.st = st;    p.ct = ct;    p.dtdxi = dtdxi;
        p.ph = ph;    p.sp = sp;    p.cp = cp;
        p.ma = ma;    p.mb = mb;
        return;
    };

    __host__ __device__ void map
    ( const idx_t & i, const float2_t ( & xi )[ 3 ],
      float2_t ( & x )[ 3 ], float2_t ( & J )[ 3 ][ 3 ],
      float2_t & det ) const
    {
        pt_t p;
        point( i, xi, p );
        const float2_t & r     = p.r;
        const float2_t & drdxi = p.drdxi;
        const float2_t & st    = p.st;
        const float2_t & ct    = p.ct;
        const float2_t & dtdxi = p.dtdxi;
        const float2_t & sp    = p.sp;
        const float2_t & cp    = p.cp;
        x[ 0 ] = r * st * cp;
        x[ 1 ] = r * st * sp;
        x[ 2 ] = r * ct;
        //  J = [ dx/dxi_0 | dx/dxi_1 | dx/dxi_2 ]
        J[ 0 ][ 0 ] = drdxi * st * cp;
        J[ 1 ][ 0 ] = drdxi * st * sp;
        J[ 2 ][ 0 ] = drdxi * ct;
        J[ 0 ][ 1 ] =  r * ct * cp * dtdxi;
        J[ 1 ][ 1 ] =  r * ct * sp * dtdxi;
        J[ 2 ][ 1 ] = -r * st      * dtdxi;
        J[ 0 ][ 2 ] = -r * st * sp * dph;
        J[ 1 ][ 2 ] =  r * st * cp * dph;
        J[ 2 ][ 2 ] =  float2_t( 0 );
        //  orthogonal columns,  right-handed for dtdxi > 0
        det = fabs( drdxi * dtdxi * r * r * st * dph );
        return;
    };

    //  The metric of the local orthonormal triad:
    //      s_r = dr/dxi_0,  s_th = r dtheta/dxi_1,
    //      s_ph = r sin(theta) dphi/dxi_2 .
    //  J = R diag( s ) with R = [ e_r | e_th | e_ph ] for
    //  this
    //  map, so these are all a vector in the triad needs
    //  and
    //  the operator never forms R.
    __host__ __device__ void scale
    ( const idx_t & i, const float2_t ( & xi )[ 3 ],
      float2_t ( & s )[ 3 ] ) const
    {
        pt_t p;
        point( i, xi, p );
        s[ 0 ] = p.drdxi;
        //  the same association as the original metric
        //  ( r * ( ma - mb ) / st ),  so the uniform path
        //  is bit-identical,  not merely equivalent
        s[ 1 ] = p.r * ( p.ma - p.mb )
               / __max1( p.st, float2_t( 1.e-30 ) );
        s[ 2 ] = p.r * p.st * dph;
        return;
    };

    __host__ __device__ void node_x
    ( const idx_t & nd, float2_t ( & x )[ 3 ] ) const
    {
        const float2_t r  = r_node( nd[ 0 ] );
        const float2_t th = th_node( nd[ 1 ] );
        const float2_t ph = ph0 + float2_t( nd[ 2 ] ) * dph;
        x[ 0 ] = r * sin( th ) * cos( ph );
        x[ 1 ] = r * sin( th ) * sin( ph );
        x[ 2 ] = r * cos( th );
        return;
    };

    //  The cell-centre orthonormal triad ( e_r, e_theta,
    //  e_phi )
    //  in the block frame:  T[ a*3 + c ] = ( e_a )_c.
    __host__ void triad
    ( const idx_t & i, float_t ( & T )[ 9 ] ) const;

    //  Build the policy of one block from its geo_t ( and
    //  the
    //  device copy geo_d for a stretched grid ). The
    //  host-only
    //  overload leaves the device table null.
    __host__ static bool from
    ( const geo_t & geo, const geo_t & geo_d, geo_sph_t & g );
    __host__ static bool from( const geo_t & geo, geo_sph_t & g );
    //  The pole flags of ONE BLOCK, from its geometry
    //  alone.
    __host__ static void pole_flags
    ( const mesh::geo_t & geo, const idx_t & n_ceff,
      bool & lo, bool & hi );
    //  The pole test: sin(theta) below tolerance means the
    //  axis.
    __host__ static bool is_axis( const float2_t & th );

    //  The Cartesian centre of one cell: the point a
    //  positional
    //  provider samples at, and the Taylor expansion
    //  centre.
    __host__ __device__ void centre_x
    ( const idx_t & i, float2_t ( & x )[ 3 ] ) const
    {
        const float2_t r  = r_centre( i[ 0 ] );
        const float2_t th = theta_centre( i[ 1 ] );
        const float2_t ph = phi_centre( i[ 2 ] );
        const float2_t st = sin( th );
        const float2_t ct = cos( th );
        x[ 0 ] = r * st * cos( ph );
        x[ 1 ] = r * st * sin( ph );
        x[ 2 ] = r * ct;
        return;
    };
};

};  // namespace edge_mg
