#pragma once

//  The mode-0 host table build,  a template on the geometry
//  policy ( body > 120 lines: STYLE_GUIDE 6.3.3 ). Included
//  at
//  the end of edge_mg_wb_dev.h,  inside its namespace.

namespace mhd_ee::ni::edge_mg
{

template< class geo_T >
__host__ void wb0_dev_t::build
( const geo_T & g, const cplx_t & c, const float_t * far_host,
  const dat_3d_t< float_t > & a, const dat_3d_t< float2_t > & bf )
{
    if( far_host == nullptr )
    {
        throw std::runtime_error
            ( "wb0_build:  far_host is null." );
    }
    if( bf.n_int != 3 )
    {
        throw std::runtime_error
            ( "wb0_build:  bf must hold three components a node." );
    }
    //  the edge unknowns live in the THREE component
    //  slots of a node (`a.at( nd )[ a_ ]`,  the production
    //  `a_edge` is initialised with n_int = 3 ),  so the
    //  edge slot below is `a.idx( nd ) + a_` -- and `idx`
    //  already carries the component stride
    if( a.n_int != 3 )
    {
        throw std::runtime_error
            ( "wb0_build:  the edge array must hold three"
              " components a node." );
    }
    const int nc = int( c.n_cell );
    const int nf = int( c.n_face );
    const int ne = int( c.n_edge );
    if( nc <= 0 || nf <= 0 || ne <= 0 )
    {
        throw std::runtime_error
            ( "wb0_build:  an empty complex." );
    }
    n         = c.n;
    n_cell    = nc;
    n_face    = nf;
    n_edge    = ne;
    a_n_ctot  = int( a.n_ctot );
    bf_n_ctot = int( bf.n_ctot );
    n_deg     = 0;
    //  ---- the per-cell face list and the per-cell areas
    cf.assign( std::size_t( nc ) * 6, 0 );
    ar6.assign( std::size_t( nc ) * 6, float_t( 0 ) );
    int n_forced( 0 );
    for( int ic = 0; ic < nc; ++ ic )
    {
        const idx_t i( c.cell_idx( ic ) );
        int gf[ 6 ];
        c.cell_faces( i, gf );
        for( int s = 0; s < 6; ++ s )
        {
            cf[ std::size_t( ic ) * 6 + s ] = gf[ s ];
            float_t ar = far_host[ std::size_t( ic ) * 6 + s ];
            if( c.degenerate_f( gf[ s ] ) )
            {
                if( ar != float_t( 0 ) )
                {
                    ++ n_forced;
                }
                ar = float_t( 0 );
            }
            ar6[ std::size_t( ic ) * 6 + s ] = ar;
        }
    }
    //  ---- the cell-centre triad ( eta J lives in the
    //  local
    //  triad,  the edge vector is Cartesian )
    triad.assign( std::size_t( nc ) * 9, float_t( 0 ) );
    for( int ic = 0; ic < nc; ++ ic )
    {
        float_t T[ 9 ];
        g.triad( c.cell_idx( ic ), T );
        for( int q = 0; q < 9; ++ q )
        {
            triad[ std::size_t( ic ) * 9 + q ] = T[ q ];
        }
    }
    //  ---- the per-face d1 rows ( topology: cache it, the
    //  host `d1_row` is not device code )
    fed.assign( std::size_t( nf ) * 4, - 1 );
    fsg.assign( std::size_t( nf ) * 4, 0 );
    fnz.assign( std::size_t( nf ), 0 );
    fdg.assign( std::size_t( nf ), 0 );
    for( int f = 0; f < nf; ++ f )
    {
        if( c.degenerate_f( f ) )
        {
            fdg[ std::size_t( f ) ] = 1;
            ++ n_deg;
        }
        int ed[ 4 ], sg[ 4 ], nz( 0 );
        c.d1_row( f, ed, sg, nz );
        if( nz < 1 || nz > 4 )
        {
            throw std::runtime_error
                ( "wb0_build:  a d1 row must have 1..4 entries." );
        }
        fnz[ std::size_t( f ) ] = ( signed char ) nz;
        for( int u = 0; u < nz; ++ u )
        {
            if( ed[ u ] < 0 || ed[ u ] >= ne )
            {
                throw std::runtime_error
                    ( "wb0_build:  a d1 row points outside"
                      " the edge array." );
            }
            fed[ std::size_t( f ) * 4 + u ] = ed[ u ];
            fsg[ std::size_t( f ) * 4 + u ]
                = ( signed char ) ( sg[ u ] >= 0 ? 1 : - 1 );
        }
    }
    //  ---- the CSR cell list of every edge,  ascending in
    //  the cell index ( the host's accumulation order )
    ge.assign( std::size_t( nc ) * 12, - 1 );
    std::vector< int > cnt( std::size_t( ne ) + 1, 0 );
    for( int ic = 0; ic < nc; ++ ic )
    {
        int ge_l[ 12 ];
        c.cell_edges( c.cell_idx( ic ), ge_l );
        for( int q = 0; q < 12; ++ q )
        {
            if( ge_l[ q ] < 0 || ge_l[ q ] >= ne )
            {
                throw std::runtime_error
                    ( "wb0_build:  a cell edge is outside"
                      " the edge array." );
            }
            ge[ std::size_t( ic ) * 12 + q ] = ge_l[ q ];
            ++ cnt[ std::size_t( ge_l[ q ] ) ];
        }
    }
    eptr.assign( std::size_t( ne ) + 1, 0 );
    for( int e = 0; e < ne; ++ e )
    {
        eptr[ std::size_t( e ) + 1 ]
            = eptr[ std::size_t( e ) ] + cnt[ std::size_t( e ) ];
    }
    n_ctr = eptr[ std::size_t( ne ) ];
    ecell.assign( std::size_t( n_ctr ), - 1 );
    std::vector< int > cur( eptr.begin(  ),
                            eptr.end(  ) - 1 );
    n_cnt0 = 0;
    for( int e = 0; e < ne; ++ e )
    {
        if( cnt[ std::size_t( e ) ] == 0 )
        {
            ++ n_cnt0;
        }
    }
    for( int ic = 0; ic < nc; ++ ic )
    {
        int ge_l[ 12 ];
        c.cell_edges( c.cell_idx( ic ), ge_l );
        for( int q = 0; q < 12; ++ q )
        {
            const int e = ge_l[ q ];
            ecell[ std::size_t( cur[ std::size_t( e ) ] ) ] = ic;
            ++ cur[ std::size_t( e ) ];
        }
    }
    //  ---- the edge vector and the a-array slot,  per edge
    edl.assign( std::size_t( ne ) * 3, float_t( 0 ) );
    aslot.assign( std::size_t( ne ), - 1 );
    ewall.assign( std::size_t( ne ), 0 );
    n_wall = 0;
    for( int e = 0; e < ne; ++ e )
    {
        int    a_( 0 );
        idx_t  nd( 0 );
        c.edge_key( e, a_, nd );
        //  the edge vector: node_x( nd + e_a ) - node_x( nd
        //  ),
        //  the same expression `_dl` uses
        idx_t hd( nd );
        hd[ a_ ] += 1;
        float2_t p0[ 3 ], p1[ 3 ];
        g.node_x( nd, p0 );
        g.node_x( hd, p1 );
        for( int q = 0; q < 3; ++ q )
        {
            edl[ std::size_t( e ) * 3 + q ]
                = float_t( p1[ q ] - p0[ q ] );
        }
        //  the slot of the edge's unknown in the `a` array:
        //  production scatters x_raw[ e ] into
        //  a.at( nd )[ a_ ],  so read it back from there
        const int j = int( a.idx( nd ) );
        if( j < 0 || j + a_ >= int( a.n_ctot ) )
        {
            throw std::runtime_error
                ( "wb0_build:  an edge slot is outside the"
                  " edge array -- is `a` the same lattice?" );
        }
        aslot[ std::size_t( e ) ] = j + a_;
        //  the `bc_edge == 1` wall-tangent mask, the host's
        //  own rule:  an edge that touches a physical wall
        //  ( wall_tangent_e ) in a direction other than its
        //  own is zeroed;  a block interface is not a wall
        if( c.wall_tangent_e( e ) )
        {
            ewall[ std::size_t( e ) ] = 1;
            ++ n_wall;
        }
    }
    //  ---- polar radial-EMF groups. A group is one phi
    //  ring at
    //  one radial edge and one pole, over every radial edge
    //  the
    //  complex has on the ring: all of them when the block
    //  is
    //  periodic in phi, and the one on its upper phi face
    //  as well
    //  when it is not ( the same position of the ring as
    //  the
    //  lower face of the block beyond it ). So the mean
    //  over the
    //  group is the mean over the block's arc, and a ring
    //  cut
    //  by block faces is averaged over its arcs by the step
    //  over
    //  the blocks. Different groups own disjoint edges, so
    //  the
    //  device average needs no atomics.
    pole_ptr.assign( 1, 0 );
    pole_edge.clear(  );
    pole_side.clear(  );
    pole_node.clear(  );
    for( int side = 0; side < 2; ++ side )
    {
        if( c.pole[ side ] == 0 )
        {
            continue;
        }
        const int j = side == 0 ? 0 : int( c.n[ 1 ] );
        for( int i = 0; i < int( c.n[ 0 ] ); ++ i )
        {
            for( int k = 0; k < int( c.NN[ 2 ] ); ++ k )
            {
                const int e = c.edge( 0, idx_t( i, j, k ) );
                pole_edge.push_back( e );
            }
            pole_ptr.push_back( int( pole_edge.size(  ) ) );
            pole_side.push_back( side );
            pole_node.push_back( i );
        }
    }
    n_pole_grp = int( pole_ptr.size(  ) ) - 1;
    //  ---- the CSR must be ascending in the cell index
    for( int e = 0; e < ne; ++ e )
    {
        for( int q = eptr[ std::size_t( e ) ] + 1;
             q < eptr[ std::size_t( e ) + 1 ]; ++ q )
        {
            if( ecell[ std::size_t( q ) ]
                < ecell[ std::size_t( q ) - 1 ] )
            {
                throw std::runtime_error
                    ( "wb0_build:  the CSR is not ascending --"
                      " the device sum would not be the host's." );
            }
        }
    }
    return;
};

};  // namespace mhd_ee::ni::edge_mg
