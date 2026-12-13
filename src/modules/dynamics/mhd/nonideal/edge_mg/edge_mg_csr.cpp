#include "edge_mg_csr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

////////////////////////////////////////////////////////////
//  The host half of the CSR linear algebra.  The interface
//  and data stay in the header; every host body lives here.

namespace mhd_ee::ni::edge_mg
{

__host__ void csr_t::build( const int & n_,
    std::vector< int    > & rows,
    std::vector< int    > & cols,
    std::vector< float_t > & vals )
{
    n = n_;
    const std::size_t m = rows.size(  );
    std::vector< std::size_t > ord( m );
    for( std::size_t i = 0; i < m; ++ i )
    {
        ord[ i ] = i;
    }
    std::sort( ord.begin(  ), ord.end(  ),
               [ & ]( const std::size_t & a, const std::size_t & b )
               {
                   if( rows[ a ] != rows[ b ] )
                   {
                       return rows[ a ] < rows[ b ];
                   }
                   return cols[ a ] < cols[ b ];
               } );
    idx.clear(  );
    val.clear(  );
    ptr.assign( n + 1, 0 );
    std::vector< int > row_of;
    row_of.reserve( m );
    int r_prev( -1 ), c_prev( -1 );
    for( std::size_t q = 0; q < m; ++ q )
    {
        const std::size_t i = ord[ q ];
        if( rows[ i ] == r_prev && cols[ i ] == c_prev )
        {
            val.back(  ) += vals[ i ];
            continue;
        }
        idx.push_back( cols[ i ] );
        val.push_back( vals[ i ] );
        row_of.push_back( rows[ i ] );
        r_prev = rows[ i ];
        c_prev = cols[ i ];
    }
    //  row pointers from the ( non-decreasing ) row_of
    std::size_t k( 0 );
    for( int r = 0; r < n; ++ r )
    {
        while( k < row_of.size(  ) && row_of[ k ] < r )
        {
            ++ k;
        }
        ptr[ r ] = int( k );
    }
    ptr[ n ] = int( idx.size(  ) );
    ncol = 0;
    for( std::size_t q = 0; q < idx.size(  ); ++ q )
    {
        if( idx[ q ] + 1 > ncol )
        {
            ncol = idx[ q ] + 1;
        }
    }
    return;
};

__host__ void csr_t::build( const int & n_, const int & ncol_,
    std::vector< int > & rows,
    std::vector< int > & cols,
    std::vector< float_t > & vals )
{
    build( n_, rows, cols, vals );
    if( ncol_ > ncol )
    {
        ncol = ncol_;
    }
    return;
};

__host__ void csr_t::mul( const std::vector< float_t > & x,
    std::vector< float_t > & y ) const
{
    y.assign( n, 0. );
    for( int r = 0; r < n; ++ r )
    {
        float_t s( 0 );
        for( int q = ptr[ r ]; q < ptr[ r + 1 ]; ++ q )
        {
            s += val[ q ] * x[ idx[ q ] ];
        }
        y[ r ] = s;
    }
    return;
};

__host__ void csr_t::mul_t( const std::vector< float_t > & x,
    std::vector< float_t > & y ) const
{
    y.assign( ncol > 0 ? ncol : n, 0. );
    for( int r = 0; r < n; ++ r )
    {
        const float_t xr = x[ r ];
        if( xr == 0. )
        {
            continue;
        }
        for( int q = ptr[ r ]; q < ptr[ r + 1 ]; ++ q )
        {
            y[ idx[ q ] ] += val[ q ] * xr;
        }
    }
    return;
};

__host__ std::vector< float_t > csr_t::diag(  ) const
{
    std::vector< float_t > d( n, 0. );
    for( int r = 0; r < n; ++ r )
    {
        for( int q = ptr[ r ]; q < ptr[ r + 1 ]; ++ q )
        {
            if( idx[ q ] == r )
            {
                d[ r ] = val[ q ];
            }
        }
    }
    return d;
};

__host__ float_t csr_t::_dot( const std::vector< float_t > & a,
    const std::vector< float_t > & b )
{
    float_t s( 0 );
    for( std::size_t i = 0; i < a.size(  ); ++ i )
    {
        s += a[ i ] * b[ i ];
    }
    return s;
};

__host__ float_t csr_t::cg( const std::vector< float_t > & b,
    std::vector< float_t > & x, const float_t & tol,
    const int & it_max, int & it ) const
{
    const int nn = n;
    if( int( x.size(  ) ) != nn )
    {
        x.assign( nn, 0. );
    }
    const std::vector< float_t > d = diag(  );
    std::vector< float_t > r( nn ), z( nn ), p( nn ), Ap( nn );
    mul( x, Ap );
    for( int i = 0; i < nn; ++ i )
    {
        r[ i ] = b[ i ] - Ap[ i ];
    }
    const float_t b2 = _dot( b, b );
    const float_t b2s = b2 > 0 ? b2 : 1.;
    float_t rz( 0 );
    for( int i = 0; i < nn; ++ i )
    {
        const float_t di = d[ i ] != 0. ? d[ i ] : 1.;
        z[ i ] = r[ i ] / di;
        p[ i ] = z[ i ];
        rz += r[ i ] * z[ i ];
    }
    it = 0;
    float_t res( std::sqrt( _dot( r, r ) / b2s ) );
    while( res > tol && it < it_max )
    {
        mul( p, Ap );
        const float_t pAp = _dot( p, Ap );
        if( pAp <= 0. )
        {
            break;
        }
        const float_t al = rz / pAp;
        for( int i = 0; i < nn; ++ i )
        {
            x[ i ] += al * p[ i ];
            r[ i ] -= al * Ap[ i ];
        }
        float_t rz_new( 0 );
        for( int i = 0; i < nn; ++ i )
        {
            const float_t di = d[ i ] != 0. ? d[ i ] : 1.;
            z[ i ] = r[ i ] / di;
            rz_new += r[ i ] * z[ i ];
        }
        const float_t be = rz_new / rz;
        rz = rz_new;
        for( int i = 0; i < nn; ++ i )
        {
            p[ i ] = z[ i ] + be * p[ i ];
        }
        ++ it;
        res = std::sqrt( _dot( r, r ) / b2s );
    }
    return res;
};

__host__ csr_t csr_t::galerkin( const csr_t & P, const int & nc ) const
{
    //  LEFT-LOOKING, ROW BY ROW: A_c = P^T A P, one coarse
    //  row
    //  at a time, accumulated into a dense workspace and
    //  emitted
    //  already sorted. The pattern is STRUCTURAL: entries
    //  whose
    //  value happens to be zero are emitted too, so P^T M1
    //  P and
    //  P^T K P share a pattern and combine element-wise per
    //  dt.
    int nc_l = nc;
    const int nf = P.n;
    int nc_p = P.ncol > 0 ? P.ncol : nc_l;
    for( std::size_t q = 0; q < P.idx.size(  ); ++ q )
    {
        if( P.idx[ q ] + 1 > nc_p )
        {
            std::printf( "  [mg] WARNING: transfer column %d exceeds the"
                         " declared ncol %d -- enlarging the workspace\n",
                         P.idx[ q ], nc_p );
            nc_p = P.idx[ q ] + 1;
        }
    }
    if( nc_p > nc_l )
    {
        nc_l = nc_p;
    }
    std::vector< int > cstart( nc_p + 1, 0 );
    for( std::size_t q = 0; q < P.idx.size(  ); ++ q )
    {
        ++ cstart[ P.idx[ q ] + 1 ];
    }
    for( int c = 0; c < nc_p; ++ c )
    {
        cstart[ c + 1 ] += cstart[ c ];
    }
    std::vector< int    >  prow( P.idx.size(  ) );
    std::vector< float_t >  pval( P.val.size(  ) );
    {
        std::vector< int > cur( cstart.begin(  ), cstart.end(  ) - 1 );
        for( int f = 0; f < nf; ++ f )
        {
            for( int q = P.ptr[ f ]; q < P.ptr[ f + 1 ]; ++ q )
            {
                const int c = P.idx[ q ];
                const int t = cur[ c ] ++;
                prow[ t ] = f;
                pval[ t ] = P.val[ q ];
            }
        }
    }
    csr_t out;
    out.n    = nc_l;
    out.ncol = nc_l;
    out.ptr.assign( nc_l + 1, 0 );
    std::vector< float_t > w( nc_p, 0. );
    std::vector< int > touched;
    touched.reserve( 64 );
    for( int c1 = 0; c1 < nc_l; ++ c1 )
    {
        touched.clear(  );
        for( int u = cstart[ c1 ];
             u < cstart[ c1 + 1 ] && c1 < nc_p; ++ u )
        {
            const int    f1 = prow[ u ];
            const float_t p1 = pval[ u ];
            for( int qa = ptr[ f1 ]; qa < ptr[ f1 + 1 ]; ++ qa )
            {
                const int    f2 = idx[ qa ];
                const float_t a12 = val[ qa ] * p1;
                for( int qb = P.ptr[ f2 ]; qb < P.ptr[ f2 + 1 ]; ++ qb )
                {
                    const int c2 = P.idx[ qb ];
                    if( w[ c2 ] == 0. )
                    {
                        touched.push_back( c2 );
                    }
                    w[ c2 ] += a12 * P.val[ qb ];
                }
            }
        }
        std::sort( touched.begin(  ), touched.end(  ) );
        for( std::size_t t = 0; t < touched.size(  ); ++ t )
        {
            const int c2 = touched[ t ];
            if( t > 0 && touched[ t ] == touched[ t - 1 ] )
            {
                continue;
            }
            out.idx.push_back( c2 );
            out.val.push_back( w[ c2 ] );
            w[ c2 ] = 0.;
        }
        out.ptr[ c1 + 1 ] = int( out.idx.size(  ) );
    }
    return out;
};

};    // namespace mhd_ee::ni::edge_mg
