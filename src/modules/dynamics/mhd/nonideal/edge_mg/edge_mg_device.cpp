#include "edge_mg_device.h"

#include <algorithm>
#include <tuple>

#include "../../../../../../src/device/device.h"

////////////////////////////////////////////////////////////
//  The host half of the device path of the edge-MG leg.
//
//  `resource()` computes the launch geometry here;  it is
//  host code that never runs on the device.  `upload_csr`
//  and `free_csr` move the assembled operator in and out.
//  The op structs and their `apply`s,  the kernels and the
//  templates all stay in the header.

namespace mhd_ee::ni::edge_mg
{

__host__ std::tuple< dim3, dim3, int >
rhs_m12_t::resource( const int & n_th_lim ) const
{
    const int n = n_cell > 0 ? n_cell : 1;
    const int t = std::min( n_th_lim, n );
    return std::make_tuple( dim3( ( n + t - 1 ) / t ), dim3( t ), 0 );
};

__host__ void dev_csr_t::upload
( device::base_t & dev, const csr_t & A )
{
    n    = A.n;
    ncol = A.ncol;
    ptr = ( int    * ) dev.f_malloc( sizeof( int ) * A.ptr.size(  ) );
    idx = ( int    * ) dev.f_malloc( sizeof( int ) * A.idx.size(  ) );
    val = ( float_t * ) dev.f_malloc( sizeof( float_t ) *
        A.val.size(  ) );
    dev.f_cp( ptr, A.ptr.data(  ), sizeof( int ) * A.ptr.size(  ) );
    dev.f_cp( idx, A.idx.data(  ), sizeof( int ) * A.idx.size(  ) );
    dev.f_cp( val, A.val.data(  ), sizeof( float_t ) *
        A.val.size(  ) );
    dev.sync_all_streams(  );
    return;
};

__host__ void dev_csr_t::free( device::base_t & dev )
{
    if( ptr != nullptr )
    {
        dev.f_free( ptr );
    }
    if( idx != nullptr )
    {
        dev.f_free( idx );
    }
    if( val != nullptr )
    {
        dev.f_free( val );
    }
    * this = dev_csr_t(  );
    return;
};

__host__ std::tuple< dim3, dim3, int >
matvec_t::resource( const int & n_th_lim ) const
{
    const int n = S.n > 0 ? S.n : 1;
    const int t = std::min( n_th_lim, n );
    return std::make_tuple( dim3( ( n + t - 1 ) / t ), dim3( t ), 0 );
};

__host__ std::tuple< dim3, dim3, int >
matvec_t_t::resource( const int & n_th_lim ) const
{
    const int n = S.n > 0 ? S.n : 1;
    const int t = std::min( n_th_lim, n );
    return std::make_tuple( dim3( ( n + t - 1 ) / t ), dim3( t ), 0 );
};

__host__ std::tuple< dim3, dim3, int >
mf_edge_t::resource( const int & n_th_lim ) const
{
    const int n = c.n_cell > 0 ? c.n_cell : 1;
    const int t = std::min( n_th_lim, n );
    return std::make_tuple( dim3( ( n + t - 1 ) / t ), dim3( t ), 0 );
};

__host__ std::tuple< dim3, dim3, int >
blk_solve_t::resource( const int & n_th_lim ) const
{
    const int n = c.n_cell > 0 ? c.n_cell : 1;
    const int t = std::min( n_th_lim, n );
    return std::make_tuple( dim3( ( n + t - 1 ) / t ), dim3( t ), 0 );
};

__host__ std::tuple< dim3, dim3, int >
blk_scale_t::resource( const int & n_th_lim ) const
{
    const int m = n > 0 ? n : 1;
    const int t = std::min( n_th_lim, m );
    return std::make_tuple( dim3( ( m + t - 1 ) / t ), dim3( t ), 0 );
};

__host__ std::tuple< dim3, dim3, int >
resid_t::resource( const int & n_th_lim ) const
{
    const int n = S.n > 0 ? S.n : 1;
    const int t = std::min( n_th_lim, n );
    return std::make_tuple( dim3( ( n + t - 1 ) / t ), dim3( t ), 0 );
};

__host__ std::tuple< dim3, dim3, int >
matvec_add_t::resource( const int & n_th_lim ) const
{
    const int n = S.n > 0 ? S.n : 1;
    const int t = std::min( n_th_lim, n );
    return std::make_tuple( dim3( ( n + t - 1 ) / t ), dim3( t ), 0 );
};

};    // namespace mhd_ee::ni::edge_mg
