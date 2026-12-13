#include "edge_mg_op.h"
#include "../../../../../utilities/mapping/mapping.h"

#include <cstddef>
#include <stdexcept>
#include <vector>

////////////////////////////////////////////////////////////
//  The host construction of the assembled operator stack.
//  The
//  interface and data stay in the header.

namespace mhd_ee::ni::edge_mg
{

__host__ void op_lvl_t::form_a( const float_t & dt )
{
    if( M1.n != K.n || M1.ptr.size(  ) != K.ptr.size(  )
        || M1.idx != K.idx )
    {
        throw std::runtime_error
        ( "op_lvl_t::form_a:  the M1 and K patterns differ -- they are"
          " built by one assembly pass and must not." );
    }
    A.n = M1.n;
    A.ncol = M1.ncol;
    A.ptr = M1.ptr;
    A.idx = M1.idx;
    A.val.resize( M1.val.size(  ) );
    for( std::size_t i = 0; i < M1.val.size(  ); ++ i )
    {
        A.val[ i ] = M1.val[ i ] + dt * K.val[ i ];
    }
    return;
};

__host__ void op_lvl_t::assemble
( const cplx_t & c, const cell_blk_t * p_blk,
  const std::vector< int > & keep, const std::vector< int > & comp,
  const int & n_compact, const drop_t & mode, const float_t & dt )
{
    const int ne = c.n_edge;
    const bool cm = ( mode == drop_t::compact );
    const bool raw = ( mode == drop_t::raw );
    std::vector< int >    re, ce;
    std::vector< float_t > v1, v2, va;
    const std::size_t cap
        = std::size_t( c.n_cell ) * 24 + std::size_t( ne );
    re.reserve( cap );
    ce.reserve( cap );
    v1.reserve( cap ); v2.reserve( cap ); va.reserve( cap );
    int ge[ 12 ];
    for( int ic = 0; ic < c.n_cell; ++ ic )
    {
        int q0, r0, q1, r1;
        utils::divmod( q0, r0, ic, int( c.n[ 0 ] ) );
        utils::divmod( q1, r1, q0, int( c.n[ 1 ] ) );
        const idx_t i( r0, r1, q1 );
        c.cell_edges( i, ge );
        for( int e = 0; e < 12; ++ e )
        {
            const int ge_ = ge[ e ];
            if( ! raw && keep[ ge_ ] == 0 )
            {
                continue;
            }
            const int row = cm ? comp[ ge_ ] : ge_;
            for( int e2 = 0; e2 < 12; ++ e2 )
            {
                const int ge2 = ge[ e2 ];
                if( ! raw && keep[ ge2 ] == 0 )
                {
                    continue;
                }
                const float_t a1 = float_t( p_blk[ ic ].m1[
                    e * 12 + e2 ] );
                const float_t a2 = float_t( p_blk[ ic ].k[
                    e * 12 + e2 ] );
                if( a1 == 0. && a2 == 0. )
                {
                    continue;
                }
                re.push_back( row );
                ce.push_back( cm ? comp[ ge2 ] : ge2 );
                v1.push_back( a1 );
                v2.push_back( a2 );
                va.push_back( a1 + dt * a2 );
            }
        }
    }
    //  the identity policy: the dropped rows are entries of
    //  the
    //  matrix ( and the caller must zero their right-hand
    //  side ).
    if( mode == drop_t::identity )
    {
        for( int e = 0; e < ne; ++ e )
        {
            if( keep[ e ] != 0 )
            {
                continue;
            }
            re.push_back( e );
            ce.push_back( e );
            v1.push_back( 1. );
            v2.push_back( 1. );
            va.push_back( 1. + dt );
        }
    }
    const int n = cm ? n_compact : ne;
    M1.build( n, re, ce, v1 );
    K .build( n, re, ce, v2 );
    A .build( n, re, ce, va );
    return;
};

__host__ void op_lvl_t::build
( const hier_t & h, const cell_blk_t * p_blk, const float_t & dt,
  std::vector< op_lvl_t > & op )
{
    op.clear(  );
    op.resize( h.L.size(  ) );
    op[ 0 ].assemble( h.L[ 0 ].c, p_blk, h.L[ 0 ].dof.keep, h.L[ 0 ].dof.comp,
                      h.L[ 0 ].dof.n_compact, drop_t::compact, dt );
    for( int l = 0; l + 1 < int( h.L.size(  ) ); ++ l )
    {
        const int nc = h.L[ size_t( l + 1 ) ].dof.n_compact;
        op[ size_t( l + 1 ) ].M1
            = op[ size_t( l ) ].M1.galerkin( h.L[ size_t( l ) ].P, nc );
        op[ size_t( l + 1 ) ].K
            = op[ size_t( l ) ].K.galerkin( h.L[ size_t( l ) ].P, nc );
        op[ size_t( l + 1 ) ].form_a( dt );
        if( l == 0 )
        {
            //  Level 0's A already has dt in; re-form it
            //  the same way so
            //  all levels share one code path.
            op[ 0 ].form_a( dt );
        }
    }
    return;
};

};    // namespace mhd_ee::ni::edge_mg
