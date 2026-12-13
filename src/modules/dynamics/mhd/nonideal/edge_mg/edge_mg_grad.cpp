#include "edge_mg_grad.h"

#include <algorithm>
#include <vector>

////////////////////////////////////////////////////////////
//  The host half of the sub-cell eta gradient, and the
//  device
//  launch. The stencil and the device apply stay in the
//  header
//  ( a kernel needs them per type ).

namespace mhd_ee::ni::edge_mg
{

__host__ float_t eta_grad_t::_d1_line
( const std::vector< float_t > & cc, const std::vector< float_t > & v,
  const int & i ) const
{
    const int n = int( cc.size(  ) );
    float_t c[ 3 ];
    int   id[ 3 ];
    stencil( i, n,
             int( i ) > 1 ? cc[ i - 2 ] : cc[ i ],
             int( i ) > 0 ? cc[ i - 1 ] : cc[ i ], cc[ i ],
             int( i ) + 1 < n ? cc[ i + 1 ] : cc[ i ],
             int( i ) + 2 < n ? cc[ i + 2 ] : cc[ i ], id, c );
    return c[ 0 ] * v[ id[ 0 ] ] + c[ 1 ] * v[ id[ 1 ] ]
         + c[ 2 ] * v[ id[ 2 ] ];
};

__host__ void eta_grad_t::lat
( const std::vector< float_t > & lat, std::vector< float_t > & gr ) const
{
    const int nr  = int( c.n[ 0 ] );
    const int nt  = int( c.n[ 1 ] );
    const int nph = int( c.n[ 2 ] );
    gr.assign( std::size_t( c.n_cell ) * 18, 0. );
    std::vector< float_t > cr, ct, v;
    cr.resize( std::size_t( nr ) );
    ct.resize( std::size_t( nt ) );
    v .resize( std::size_t( ( nt > nr ) ? nt : nr ) );
    for( int i = 0; i < nr; ++ i )
    {
        cr[ i ] = float_t( g.r_centre( i ) );
    }
    for( int j = 0; j < nt; ++ j )
    {
        ct[ j ] = float_t( g.theta_centre( j ) );
    }
    //  ---- d/dr and d/dtheta: gather each line, then the
    //  stencil
    for( int k2 = 0; k2 < nph; ++ k2 )
    {
        for( int j = 0; j < nt; ++ j )
        {
            for( int i = 0; i < nr; ++ i )
            {
                const std::size_t ic = ( std::size_t( k2 ) * nt + j )
                                     * nr + i;
                for( int q = 0; q < 6; ++ q )
                {
                    for( int u = 0; u < nr; ++ u )
                    {
                        v[ u ] = lat[ ( ( std::size_t( k2 ) * nt + j )
                                      * nr + u ) * 6 + q ];
                    }
                    gr[ ic * 18 + q ] = _d1_line( cr, v, i );
                    for( int u = 0; u < nt; ++ u )
                    {
                        v[ u ] = lat[ ( ( std::size_t( k2 ) * nt + u )
                                      * nr + i ) * 6 + q ];
                    }
                    gr[ ic * 18 + 6 + q ] = _d1_line( ct, v, j );
                }
            }
        }
    }
    //  ---- d/dphi: uniform and PERIODIC, centred, no wall
    for( int j = 0; j < nt; ++ j )
    {
        for( int i = 0; i < nr; ++ i )
        {
            for( int k2 = 0; k2 < nph; ++ k2 )
            {
                const std::size_t ic = ( std::size_t( k2 ) * nt + j )
                                     * nr + i;
                const int km = ( k2 == 0 ? nph - 1 : k2 - 1 );
                const int kp = ( k2 + 1 == nph ? 0 : k2 + 1 );
                for( int q = 0; q < 6; ++ q )
                {
                    const std::size_t jm = ( std::size_t( km ) * nt + j )
                                         * nr + i;
                    const std::size_t jp = ( std::size_t( kp ) * nt + j )
                                         * nr + i;
                    gr[ ic * 18 + 12 + q ]
                        = ( lat[ jp * 6 + q ] - lat[ jm * 6 + q ] )
                        / ( 2. * float_t( g.dph ) );
                }
            }
        }
    }
    //  ---- divide by the triad arc lengths at the cell
    //  centre
    for( int k2 = 0; k2 < nph; ++ k2 )
    {
        for( int j = 0; j < nt; ++ j )
        {
            const float_t st = std::sin( float_t( g.theta_centre( j ) ) );
            for( int i = 0; i < nr; ++ i )
            {
                const float_t r  = float_t( g.r_centre( i ) );
                const float_t cs[ 3 ] = { 1., r, r * st };
                const std::size_t ic = ( std::size_t( k2 ) * nt + j )
                                     * nr + i;
                float_t g0[ 18 ];
                for( int t = 0; t < 18; ++ t )
                {
                    g0[ t ] = gr[ ic * 18 + t ];
                }
                for( int a = 0; a < 3; ++ a )
                {
                    for( int q = 0; q < 6; ++ q )
                    {
                        gr[ ic * 18 + a * 6 + q ]
                            = g0[ a * 6 + q ] / cs[ a ];
                    }
                }
            }
        }
    }
    return;
};

__host__ void eta_grad_t::launch
( device::base_t & dev, const geo_sph_t & g, const cplx_t & c,
  const float2_t * p_lat, float2_t * p_gr, const int & n_th_lim )
{
    eta_grad_t op;
    op.g     = g;
    op.c     = c;
    op.p_lat = p_lat;
    op.p_gr  = p_gr;
    const int nc = c.n_cell;
    const int t = std::min( n_th_lim, nc > 0 ? nc : 1 );
    dev.launch( eta_grad_k< eta_grad_t >,
                dim3( ( nc + t - 1 ) / t ), dim3( t ), 0, nullptr,
                op, nc );
    dev.sync_all_streams(  );
    return;
};

};    // namespace mhd_ee::ni::edge_mg
