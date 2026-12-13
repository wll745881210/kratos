#include "edge_mg_hier.h"
#include "../../../../../utilities/mapping/mapping.h"

#include <vector>

////////////////////////////////////////////////////////////
//  The host builder of the level hierarchy.
//
//  `build` derives the per-level complex,  the transfer
//  stencils and the per-dof cell counts ONCE per setup; the
//  device then runs from those tables and never rebuilds
//  them.  The `hier_t` layout and its data stay in the
//  header.

namespace mhd_ee::ni::edge_mg
{

__host__ void hier_t::build
( const idx_t & n0, const bool ( & per )[ 3 ],
  const int ( & cdir )[ 3 ], const int & n_lvl_max,
  const bool & pole_lo, const bool & pole_hi,
  const int ( * wall )[ 2 ] )
{
    L.clear(  );
    {
        mg_lvl_t lv;
        lv.n_ceff = n0;
        lv.c.setup( n0, per, pole_lo, pole_hi, wall );
        lv.dof.make( lv.c, site_major != 0, bc_edge );
        lv.dof_f.make_face( lv.c );
        L.push_back( lv );
    }
    while( int( L.size(  ) ) < n_lvl_max
        && can_coarsen( L.back(  ).n_ceff, cdir ) )
    {
        mg_lvl_t lv;
        lv.n_ceff = coarsen( L.back(  ).n_ceff, cdir );
        if( lv.n_ceff == L.back(  ).n_ceff )
        {
            break;
        }
        lv.c.setup( lv.n_ceff, per, pole_lo, pole_hi,
                    wall );
        lv.dof.make( lv.c, site_major != 0, bc_edge );
        lv.dof_f.make_face( lv.c );
        L.push_back( lv );
    }
    for( int l = 0; l + 1 < int( L.size(  ) ); ++ l )
    {
        L[ l ].P = L[ l ].build_P( L[ l + 1 ], cdir );
    }
};

__host__ int hier_t::can_coarsen
( const idx_t & n, const int ( & cdir )[ 3 ] )
{
    for( int q = 0; q < 3; ++ q )
    {
        if( cdir[ q ] != 0 && int( n[ q ] ) > 1 && int( n[ q ] ) < 3 )
        {
            return 0;
        }
    }
    return 1;
};

__host__ idx_t hier_t::coarsen
( const idx_t & n, const int ( & cdir )[ 3 ] )
{
    idx_t r( n );
    for( int q = 0; q < 3; ++ q )
    {
        if( cdir[ q ] != 0 && int( n[ q ] ) > 1 )
        {
            r[ q ] = std::max( 2, int( n[ q ] ) / 2 );
        }
    }
    return r;
};

__host__ csr_t mg_lvl_t::build_P
( const mg_lvl_t & coarse, const int ( & cdir )[ 3 ] ) const
{
    const int NNc[ 3 ] = { int( coarse.c.NN[ 0 ] ),
                           int( coarse.c.NN[ 1 ] ),
                           int( coarse.c.NN[ 2 ] ) };
    bool coarse_ax[ 3 ];
    for( int q = 0; q < 3; ++ q )
    {
        coarse_ax[ q ] = ( cdir[ q ] != 0 )
                   && ( int( coarse.c.NN[ q ] ) != int( c.NN[ q ] ) );
    }
    std::vector< int > rows, cols;
    std::vector< float_t > vals;
    for( int ef = 0; ef < c.n_edge; ++ ef )
    {
        if( ! dof.keep[ ef ] )
        {
            continue;
        }
        int a( 0 );
        idx_t base( 0 );
        c.edge_key( ef, a, base );
        int    oi[ 3 ][ 2 ];
        float_t ow[ 3 ][ 2 ];
        int    on[ 3 ];
        for( int q = 0; q < 3; ++ q )
        {
            const int i = base[ q ];
            if( ! coarse_ax[ q ] )
            {
                //  An axis the coarsening does not touch is
                //  the identity in
                //  index and weight -- including the edge's
                //  own axis.
                int dq;
                utils::divmod( dq, oi[ q ][ 0 ], i, NNc[ q ] );
                ow[ q ][ 0 ] = 1.;
                on[ q ] = 1;
            }
            else if( q == a )
            {
                int dq;
                utils::divmod( dq, oi[ q ][ 0 ], i / 2, NNc[ q ] );
                ow[ q ][ 0 ] = 1.;
                on[ q ] = 1;
            }
            else if( ( ( i & 1 ) ) == 0 )
            {
                int dq;
                utils::divmod( dq, oi[ q ][ 0 ], i / 2, NNc[ q ] );
                ow[ q ][ 0 ] = 1.;
                on[ q ] = 1;
            }
            else
            {
                int dq;
                utils::divmod( dq, oi[ q ][ 0 ], i / 2, NNc[ q ] );
                utils::divmod( dq, oi[ q ][ 1 ], i / 2 + 1, NNc[ q ] );
                ow[ q ][ 0 ] = 0.5;
                ow[ q ][ 1 ] = 0.5;
                on[ q ] = 2;
            }
        }
        const float_t fac = coarse_ax[ a ] ? 0.5 : 1.;
        for( int c0 = 0; c0 < on[ 0 ]; ++ c0 )
        {
            for( int c1 = 0; c1 < on[ 1 ]; ++ c1 )
            {
                for( int c2 = 0; c2 < on[ 2 ]; ++ c2 )
                {
                    idx_t nd( oi[ 0 ][ c0 ], oi[ 1 ][ c1 ],
                              oi[ 2 ][ c2 ] );
                    const int ec = coarse.c.edge( a, nd );
                    if( ec < 0 || ec >= coarse.c.n_edge
                        || ! coarse.dof.keep[ ec ] )
                    {
                        continue;
                    }
                    rows.push_back( dof.comp[ ef ] );
                    cols.push_back( coarse.dof.comp[ ec ] );
                    vals.push_back( fac * ow[ 0 ][ c0 ]
                                        * ow[ 1 ][ c1 ]
                                        * ow[ 2 ][ c2 ] );
                }
            }
        }
    }
    csr_t P;
    //  The column count is the COARSE COMPACT size,  given
    //  explicitly:  it is not the coarse edge count.
    P.build( dof.n_compact, coarse.dof.n_compact, rows, cols, vals );
    return P;
};

};    // namespace mhd_ee::ni::edge_mg
