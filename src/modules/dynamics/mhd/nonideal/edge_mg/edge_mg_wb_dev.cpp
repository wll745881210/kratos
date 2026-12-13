#include "edge_mg_wb_dev.h"
#include "edge_mg_dev_vec.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

////////////////////////////////////////////////////////////
//  The host half of the device write-back.
//
//  The tables -- per-face slots,  areas,  d1 rows,  the
//  CSR cell lists -- are built once per block,  so a step
//  is one launch ( mode 1 ) or three ( mode 0 ) with no
//  host traffic beyond `dt` and `bc_edge`.  Nothing here
//  is device code:  the `__global__` half is in
//  kernels/ni_ie_kernels.h,  and `wb0_build` stays in
//  the header because it is a template on the geometry.
////////////////////////////////////////////////////////////

namespace mhd_ee::ni::edge_mg
{

__host__ wb_dev_t::wb_dev_t(  )
{
    n        = idx_t::null(  );
    n_face   = 0;
    n_cell   = 0;
    n_deg    = 0;
    n_ar0    = 0;
    n_written= 0;
    n_dup2   = 0;
    n_dsup   = 0;
    p_face   = nullptr;
};

__host__ bool wb_dev_t::ok(  ) const
{
    return p_face != nullptr;
};

__host__ int wb_dev_t::fill_far
( const cplx_t & c, const float2_t * p_a, float_t * far )
{
    for( int f = 0; f < c.n_face; ++ f )
    {
        int   a( 0 );
        idx_t nd( 0 );
        c.face_key( f, a, nd );
        int    s( 0 );
        idx_t  i( nd );
        const int na = int( c.n[ a ] );
        if( int( nd[ a ] ) >= na )
        {
            i[ a ] = na - 1;
            s      = 1;
        }
        const int ic = ( int( i[ 2 ] ) * int( c.n[ 1 ] )
                       + int( i[ 1 ] ) ) * int( c.n[ 0 ] )
                       + int( i[ 0 ] );
        far[ std::size_t( ic ) * 6 + 2 * a + s ] = float_t( p_a[ f ] );
    }
    return c.n_face;
};

__host__ void wb_dev_t::build
( const mesh::geo_t & geo, const cplx_t & c,
  const float_t * far_host, const dat_3d_t< float2_t > & bf )
{
    if( bf.n_int != 3 )
    {
        throw std::runtime_error
        ( "wb_build: bf must carry three components" );
    }
    if( int( c.n[ 0 ] ) != int( geo.n_ceff[ 0 ] )
     || int( c.n[ 1 ] ) != int( geo.n_ceff[ 1 ] )
     || int( c.n[ 2 ] ) != int( geo.n_ceff[ 2 ] ) )
    {
        throw std::runtime_error
        ( "wb_build: cplx_t does not belong to this geo" );
    }
    n      = c.n;
    n_face = c.n_face;
    n_cell = c.n_cell;
    n_deg  = 0;
    n_ar0  = 0;
    n_written = 0;
    n_dsup = 0;
    n_dup2 = 0;
    face_h.assign( std::size_t( c.n_face ), wb_face_t(  ) );
    std::vector< int > slot( std::size_t( c.n_face ), - 1 );
    int n_seam( 0 );
    for( int f = 0; f < c.n_face; ++ f )
    {
        int   a( 0 );
        idx_t nd( 0 );
        c.face_key( f, a, nd );
        //  ---- the canonical owner, the SAME decomposition
        //  the assembly uses
        int   s( 0 );
        idx_t i( nd );
        const int na = int( c.n[ a ] );
        if( int( nd[ a ] ) >= na )
        {
            i[ a ] = na - 1;
            s      = 1;
        }
        //  a periodic axis has no high wall -- no face of
        //  it
        //  may be owned from the s = 1 side
        if( s == 1 && c.per[ a ] != 0 )
        {
            ++ n_seam;
        }
        const int ic = ( int( i[ 2 ] ) * int( c.n[ 1 ] )
                       + int( i[ 1 ] ) ) * int( c.n[ 0 ] )
                       + int( i[ 0 ] );
        const int deg = c.degenerate_f( f ) ? 1 : 0;
        const float_t ar = far_host[ std::size_t( ic ) * 6
                                   + std::size_t( 2 * a + s ) ];
        //  ---- the bf slot:  `bf.idx` carries the ghost
        //  offsets and the component stride,  so the kernel
        //  only ever adds
        const int j = bf.idx( nd );
        if( j < 0 || j + 2 >= bf.n_ctot )
        {
            throw std::runtime_error
            ( "wb_build: bf slot outside the array" );
        }
        wb_face_t & r = face_h[ std::size_t( f ) ];
        r.slot  = j + a;
        r.ar    = ar;
        r.ct_ar = float_t( geo.surface( nd, a ) );
        r.a     = a;
        r.s    = s;
        r.ic   = ic;
        r.deg  = deg;
        //  ---- the duplicate of a periodic seam:  the CT
        //  update walks the node box and writes the
        //  `nd[ a ] = n[ a ]` copy too, so it holds the
        //  same
        //  `B_a`.  A write-back that touches only the
        //  canonical side leaves that copy stale, and every
        //  reader of the +1 ghost face ( flux
        //  reconstruction
        //  at the last cell,  EMF at the seam edges,  the
        //  divergence diagnostics ) then sees a face value
        //  that disagrees with its physical twin.
        r.slot2 = - 1;
        if( c.per[ a ] != 0 && int( nd[ a ] ) == 0
         && int( c.n[ a ] ) > 1 )
        {
            idx_t nd2( nd );
            nd2[ a ] = int( c.n[ a ] );
            const int j2 = bf.idx( nd2 );
            //  A caller may hand an array carrying only the
            //  canonical face
            //  of a wrap; when the duplicate is absent
            //  there is nothing to
            //  keep in sync.
            if( j2 >= 0 && j2 + 2 < bf.n_ctot )
            {
                r.slot2 = j2 + a;
                ++ n_dup2;
            }
        }
        if( deg != 0 )
        {
            ++ n_deg;
        }
        if( ! ( ar > float_t( 0 ) ) )
        {
            ++ n_ar0;
        }
        if( deg == 0 && ar > float_t( 0 ) )
        {
            ++ n_written;
        }
        slot[ std::size_t( f ) ] = r.slot;
    }
    //  ---- no atomics:  the slot map must be injective.  A
    //  collision would be a silent race ( last writer wins
    //  )
    if( n_seam != 0 )
    {
        throw std::runtime_error
        ( "wb_build: a periodic-axis face is owned from "
          "the high side" );
    }
    std::sort( slot.begin(  ), slot.end(  ) );
    for( std::size_t q = 1; q < slot.size(  ); ++ q )
    {
        if( slot[ q ] == slot[ q - 1 ] )
        {
            throw std::runtime_error
            ( "wb_build: two faces share a bf slot" );
        }
    }
    if( ! slot.empty( ) )
    {
        n_dsup = int( std::unique
                        ( slot.begin( ), slot.end( ) )
                        - slot.begin( ) );
    }
    return;
};

__host__ void wb_dev_t::upload( device::base_t & dev )
{
    if( p_face != nullptr )
    {
        dev.f_free( p_face );
        p_face = nullptr;
    }
    if( face_h.empty( ) )
    {
        return;
    }
    p_face = ( wb_face_t * ) dev.f_malloc
             ( face_h.size(  ) * sizeof( wb_face_t ) );
    dev.cp( p_face, face_h.data(  ), face_h.size(  ) );
    return;
};

__host__ void wb_dev_t::setup
( device::base_t & dev, const mesh::geo_t & geo,
  const cplx_t & c, const float_t * far_host,
  const dat_3d_t< float2_t > & bf )
{
    build( geo, c, far_host, bf );
    upload( dev );
    return;
};

__host__ void wb_dev_t::free( device::base_t & dev )
{
    if( p_face != nullptr )
    {
        dev.f_free( p_face );
        p_face = nullptr;
    }
    face_h.clear(  );
    face_h.shrink_to_fit(  );
    n_face = n_cell = 0;
    return;
};

__host__ void wb_dev_t::writeback
( device::base_t & dev, dat_3d_t< float2_t > & bf,
  const float_t * p_rep_old, const float_t * p_rep_new,
  const int & n_th_lim ) const
{
    if( p_face == nullptr || n_face <= 0 )
    {
        return;
    }
    int t = n_th_lim;
    if( t > real_vec_t::n_th_max )
    {
        t = real_vec_t::n_th_max;
    }
    if( t < 1 )
    {
        t = 1;
    }
    if( t > n_face )
    {
        t = n_face;
    }
    const int nb = ( n_face + t - 1 ) / t;
    wb1_face_t op;
    op.p_f   = p_face;
    op.p_bf  = bf.dat;
    op.p_old = p_rep_old;
    op.p_new = p_rep_new;
    dev.launch
    ( wb1_face_k< wb1_face_t >, dim3( nb ), dim3( t ), 0, nullptr,
      op, n_face );
    dev.sync_all_streams(  );
    return;
};

__host__ wb0_dev_t::wb0_dev_t(  )
{
    n         = idx_t::null(  );
    n_cell    = 0;
    n_face    = 0;
    n_edge    = 0;
    n_ctr     = 0;
    n_deg     = 0;
    n_wall    = 0;
    n_cnt0    = 0;
    a_n_ctot   = 0;
    bf_n_ctot  = 0;
    n_pole_grp = 0;
    p_cf      = nullptr;
    p_ar6     = nullptr;
    p_fed     = nullptr;
    p_fsg     = nullptr;
    p_fnz     = nullptr;
    p_fdg     = nullptr;
    p_eptr    = nullptr;
    p_ecell   = nullptr;
    p_edl     = nullptr;
    p_ewall   = nullptr;
    p_aslot   = nullptr;
    p_triad     = nullptr;
    p_ge        = nullptr;
    p_pole_ptr  = nullptr;
    p_pole_edge = nullptr;
    p_ej      = nullptr;
    p_ee      = nullptr;
    p_eemf    = nullptr;
    p_en      = nullptr;
};

__host__ bool wb0_dev_t::ok(  ) const
{
    return p_cf != nullptr && p_fed != nullptr
        && p_eptr != nullptr && n_face > 0 && n_edge > 0;
};


__host__ void wb0_dev_t::upload( device::base_t & dev )
{
    free( dev );
    auto alloc = [ & ]( const std::size_t & n_b ) -> void *
    {
        return dev.f_malloc( n_b == 0 ? 1 : n_b );
    };
    p_cf    = ( int *         ) alloc
        ( cf.size(  ) * sizeof( int ) );
    p_ar6   = ( float_t *     ) alloc
        ( ar6.size(  ) * sizeof( float_t ) );
    p_fed   = ( int *         ) alloc
        ( fed.size(  ) * sizeof( int ) );
    p_fsg   = ( signed char * ) alloc( fsg.size(  ) );
    p_fnz   = ( signed char * ) alloc( fnz.size(  ) );
    p_fdg   = ( signed char * ) alloc( fdg.size(  ) );
    p_eptr  = ( int *         ) alloc
        ( eptr.size(  ) * sizeof( int ) );
    p_ecell = ( int *         ) alloc
        ( ecell.size(  ) * sizeof( int ) );
    p_edl   = ( float_t *     ) alloc
        ( edl.size(  ) * sizeof( float_t ) );
    p_ewall = ( signed char * ) alloc( ewall.size(  ) );
    p_aslot = ( int *         ) alloc
        ( aslot.size(  ) * sizeof( int ) );
    p_triad = ( float_t *     ) alloc
        ( triad.size(  ) * sizeof( float_t ) );
    p_ge    = ( int *         ) alloc
        ( ge.size(  ) * sizeof( int ) );
    p_pole_ptr = ( int *      ) alloc
        ( pole_ptr.size(  ) * sizeof( int ) );
    p_pole_edge = ( int *     ) alloc
        ( pole_edge.size(  ) * sizeof( int ) );
    p_ej    = ( float_t *     ) alloc
        ( std::size_t( n_cell ) * 3 * sizeof( float_t ) );
    p_ee    = ( float_t *     ) alloc
        ( std::size_t( n_edge ) * sizeof( float_t ) );
    p_eemf  = ( float_t *     ) alloc
        ( std::size_t( n_edge ) * sizeof( float_t ) );
    p_en    = ( float_t *     ) alloc
        ( std::size_t( n_edge ) * sizeof( float_t ) );
    dev.cp( p_cf,    cf.data(  ),    cf.size(  ) );
    dev.cp( p_ar6,   ar6.data(  ),   ar6.size(  ) );
    dev.cp( p_fed,   fed.data(  ),   fed.size(  ) );
    dev.cp( p_fsg,   fsg.data(  ),   fsg.size(  ) );
    dev.cp( p_fnz,   fnz.data(  ),   fnz.size(  ) );
    dev.cp( p_fdg,   fdg.data(  ),   fdg.size(  ) );
    dev.cp( p_eptr,  eptr.data(  ),  eptr.size(  ) );
    dev.cp( p_ecell, ecell.data(  ), ecell.size(  ) );
    dev.cp( p_edl,   edl.data(  ),   edl.size(  ) );
    dev.cp( p_ewall, ewall.data(  ), ewall.size(  ) );
    dev.cp( p_aslot, aslot.data(  ), aslot.size(  ) );
    dev.cp( p_triad, triad.data(  ), triad.size(  ) );
    dev.cp( p_ge,    ge.data(  ),    ge.size(  ) );
    dev.cp( p_pole_ptr, pole_ptr.data(  ), pole_ptr.size(  ) );
    if( ! pole_edge.empty(  ) )
    {
        dev.cp( p_pole_edge, pole_edge.data(  ),
                pole_edge.size(  ) );
    }
    dev.sync_all_streams(  );
    return;
};

__host__ void wb0_dev_t::free( device::base_t & dev )
{
    for( auto * p : { ( void ** ) & p_cf, ( void ** ) & p_ar6,
                      ( void ** ) & p_fed, ( void ** ) & p_fsg,
                      ( void ** ) & p_fnz, ( void ** ) & p_fdg,
                      ( void ** ) & p_eptr, ( void ** ) & p_ecell,
                      ( void ** ) & p_edl, ( void ** ) & p_ewall,
                      ( void ** ) & p_aslot, ( void ** ) & p_triad,
                      ( void ** ) & p_ge, ( void ** ) & p_pole_ptr,
                      ( void ** ) & p_pole_edge, ( void ** ) & p_ej,
                      ( void ** ) & p_ee,
                      ( void ** ) & p_eemf,
                      ( void ** ) & p_en } )
    {
        if( * p != nullptr )
        {
            dev.f_free( * p );
            * p = nullptr;
        }
    }
    return;
};

__host__ void wb0_dev_t::setup
( device::base_t & dev, const mesh::geo_t & geo, const cplx_t & c,
  const float_t * far_host, const dat_3d_t< float_t > & a,
  const dat_3d_t< float2_t > & bf )
{
    if( c.n != geo.n_ceff )
    {
        throw std::runtime_error
            ( "wb0_dev_setup:  the complex was not built for"
              " this block." );
    }
    if( geo.geo_type == mesh::geo_t::cartesian )
    {
        geo_cart_t g;
        if( ! geo_cart_t::from( geo, g ) )
        {
            throw std::runtime_error
                ( "wb0_dev_setup:  cartesian policy." );
        }
        build( g, c, far_host, a, bf );
    }
    else if( geo.geo_type == mesh::geo_t::spherical )
    {
        geo_sph_t g;
        if( ! geo_sph_t::from( geo, g ) )
        {
            throw std::runtime_error
                ( "wb0_dev_setup:  spherical policy." );
        }
        build( g, c, far_host, a, bf );
    }
    else
    {
        throw std::runtime_error
            ( "wb0_dev_setup:  no policy for this geometry." );
    }
    upload( dev );
    return;
};

__host__ void wb0_dev_t::pole_emf
( device::base_t & dev, float_t * p_e, const int & n_th_lim ) const
{
    if( n_pole_grp <= 0 )
    {
        return;
    }
    if( p_e == nullptr || p_pole_ptr == nullptr
     || p_pole_edge == nullptr )
    {
        throw std::runtime_error
            ( "ni_ie_pole_emf_dev:  the polar table or EMF is null." );
    }
    int t = std::min( n_th_lim, real_vec_t::n_th_max );
    t = std::max( t, 1 );
    const int nb = ( n_pole_grp + t - 1 ) / t;
    pole_emf_t op;
    op.p_ptr  = p_pole_ptr;
    op.p_edge = p_pole_edge;
    op.p_e    = p_e;
    dev.launch
        ( ni_pole_emf_k< pole_emf_t >, dim3( nb ), dim3( t ), 0, nullptr,
          op, n_pole_grp );
    dev.sync_all_streams(  );
    return;
};

__host__ void wb0_dev_t::emf0
( device::base_t & dev, const wb_dev_t & w,
  const dat_3d_t< float_t > & a, const float2_t * p_lat,
  const int & bc_edge, const int & n_th_lim ) const
{
    if( ! w.ok(  ) || ! ok(  ) )
    {
        return;
    }
    if( p_lat == nullptr )
    {
        throw std::runtime_error
            ( "ni_ie_emf0_dev:  p_lat is null." );
    }
    if( int( a.n_ctot ) != a_n_ctot )
    {
        throw std::runtime_error
            ( "ni_ie_emf0_dev:  the a lattice changed;"
              " rebuild the table." );
    }
    int t = n_th_lim;
    if( t > real_vec_t::n_th_max )
    {
        t = real_vec_t::n_th_max;
    }
    if( t < 1 )
    {
        t = 1;
    }
    //  ---- pass 1
    {
        int tt = t;
        if( tt > n_cell )
        {
            tt = n_cell;
        }
        const int nb = ( n_cell + tt - 1 ) / tt;
        wb0_cell_t op;
        op.p_cf    = p_cf;
        op.p_ar6   = p_ar6;
        op.p_fdg   = p_fdg;
        op.p_fsg   = p_fsg;
        op.p_fnz   = p_fnz;
        op.p_fed   = p_fed;
        op.p_aslot = p_aslot;
        op.p_a     = a.dat;
        op.p_lat   = p_lat;
        op.p_triad = p_triad;
        op.p_ej    = p_ej;
        dev.launch
        ( wb0_cell_k< wb0_cell_t >, dim3( nb ), dim3( tt ), 0, nullptr,
          op, n_cell );
    }
    //  ---- pass 2
    {
        int tt = t;
        if( tt > n_edge )
        {
            tt = n_edge;
        }
        const int nb = ( n_edge + tt - 1 ) / tt;
        wb0_edge_t op;
        op.p_eptr  = p_eptr;
        op.p_ecell = p_ecell;
        op.p_edl   = p_edl;
        op.p_ewall = p_ewall;
        op.p_ej    = p_ej;
        op.bc_edge = bc_edge;
        op.p_ee    = p_ee;
        dev.launch
        ( wb0_edge_k< wb0_edge_t >, dim3( nb ), dim3( tt ), 0, nullptr,
          op, n_edge );
    }
    //  The zero-area polar face is skipped by the face
    //  update, so its
    //  edge circulation must vanish: radial EMFs on each
    //  axis ring
    //  are one physical value, just as in the ideal
    //  spherical CT
    //  update.
    pole_emf( dev, p_ee, n_th_lim );
    dev.sync_all_streams(  );
    return;
};

__host__ void wb0_dev_t::writeback0
( device::base_t & dev, const wb_dev_t & w,
  dat_3d_t< float2_t > & bf, const dat_3d_t< float_t > & a,
  const float2_t * p_lat, const float_t & dt, const int & bc_edge,
  const int & n_th_lim ) const
{
    emf0( dev, w, a, p_lat, bc_edge, n_th_lim );
    face_inc( dev, w, bf, p_ee, dt, n_th_lim );
    return;
};

__host__ void wb0_dev_t::emf0_part
( device::base_t & dev, const wb_dev_t & w,
  const dat_3d_t< float_t > & a, const float2_t * p_lat,
  const int & n_th_lim ) const
{
    if( ! w.ok(  ) || ! ok(  ) )
    {
        return;
    }
    if( p_lat == nullptr )
    {
        throw std::runtime_error
            ( "ni_ie_emf0_part_dev:  p_lat is null." );
    }
    if( int( a.n_ctot ) != a_n_ctot )
    {
        throw std::runtime_error
            ( "ni_ie_emf0_part_dev:  the a lattice changed;"
              " rebuild the table." );
    }
    if( p_en == nullptr )
    {
        throw std::runtime_error
            ( "ni_ie_emf0_part_dev:  the cell count of the"
              " edges is not allocated." );
    }
    int t = n_th_lim;
    if( t > real_vec_t::n_th_max )
    {
        t = real_vec_t::n_th_max;
    }
    if( t < 1 )
    {
        t = 1;
    }
    int tt = t;
    if( tt > n_cell )
    {
        tt = n_cell;
    }
    int nb = ( n_cell + tt - 1 ) / tt;
    wb0_cell_t op;
    op.p_cf    = p_cf;
    op.p_ar6   = p_ar6;
    op.p_fdg   = p_fdg;
    op.p_fsg   = p_fsg;
    op.p_fnz   = p_fnz;
    op.p_fed   = p_fed;
    op.p_aslot = p_aslot;
    op.p_a     = a.dat;
    op.p_lat   = p_lat;
    op.p_triad = p_triad;
    op.p_ej    = p_ej;
    dev.launch
    ( wb0_cell_k< wb0_cell_t >, dim3( nb ), dim3( tt ), 0, nullptr,
      op, n_cell );
    tt = t;
    if( tt > n_edge )
    {
        tt = n_edge;
    }
    nb = ( n_edge + tt - 1 ) / tt;
    wb0_edge_part_t op2;
    op2.p_eptr  = p_eptr;
    op2.p_ecell = p_ecell;
    op2.p_edl   = p_edl;
    op2.p_ej    = p_ej;
    op2.p_acc   = p_ee;
    op2.p_en    = p_en;
    dev.launch
    ( wb0_edge_part_k< wb0_edge_part_t >, dim3( nb ), dim3( tt ), 0,
      nullptr, op2, n_edge );
    dev.sync_all_streams(  );
    return;
};

__host__ void wb0_dev_t::emf0_pack
( device::base_t & dev, const int & bc_edge,
  const float_t * p_x, float_t * p_e, const int & n_th_lim ) const
{
    if( ! ok(  ) || p_x == nullptr || p_e == nullptr )
    {
        return;
    }
    int t = n_th_lim;
    if( t > real_vec_t::n_th_max )
    {
        t = real_vec_t::n_th_max;
    }
    if( t < 1 )
    {
        t = 1;
    }
    int tt = t;
    if( tt > n_edge )
    {
        tt = n_edge;
    }
    const int nb = ( n_edge + tt - 1 ) / tt;
    wb0_unpack_t op;
    op.p_ewall = p_ewall;
    op.bc_edge = bc_edge;
    op.p_x     = p_x;
    op.p_e     = p_e;
    dev.launch
    ( wb0_unpack_k< wb0_unpack_t >, dim3( nb ), dim3( tt ), 0, nullptr,
      op, n_edge );
    dev.sync_all_streams(  );
    //  The zero-area polar face is skipped by the face
    //  update, so its edge circulation must vanish: radial
    //  EMFs on each axis ring are one physical value.
    pole_emf( dev, p_e, n_th_lim );
    return;
};

__host__ void wb0_dev_t::pole_set
( device::base_t & dev, const float_t * p_val, float_t * p_e,
  const int & n_th_lim, const signed char * p_sel ) const
{
    if( n_pole_grp <= 0 )
    {
        return;
    }
    if( p_e == nullptr || p_val == nullptr
     || p_pole_ptr == nullptr
     || p_pole_edge == nullptr )
    {
        throw std::runtime_error
            ( "ni_ie_pole_emf_set_dev:  the polar"
              " table,  the values or the EMF is null." );
    }
    int t = std::min( n_th_lim, real_vec_t::n_th_max );
    t = std::max( t, 1 );
    const int nb = ( n_pole_grp + t - 1 ) / t;
    pole_set_t op;
    op.p_ptr  = p_pole_ptr;
    op.p_edge = p_pole_edge;
    op.p_val  = p_val;
    op.p_e    = p_e;
    op.p_sel  = p_sel;
    dev.launch
        ( ni_pole_set_k< pole_set_t >, dim3( nb ), dim3( t ), 0, nullptr,
          op, n_pole_grp );
    dev.sync_all_streams(  );
    return;
};

__host__ void wb0_dev_t::emf_rhs
( device::base_t & dev, const cell_blk_t * p_blk,
  const int * p_keep, const int * p_comp,
  const dat_3d_t< float_t > & a, const float2_t * p_lat,
  float_t * p_r, const int & n_th_lim ) const
{
    if( ! ok(  ) || p_r == nullptr )
    {
        return;
    }
    if( p_lat == nullptr || p_blk == nullptr )
    {
        throw std::runtime_error
            ( "ni_ie_emf_rhs_dev:  p_lat / p_blk is null." );
    }
    if( p_keep == nullptr || p_comp == nullptr )
    {
        throw std::runtime_error
            ( "ni_ie_emf_rhs_dev:  the mass factorisation's"
              " keep / comp maps are null -- build the"
              " multigrid first." );
    }
    if( int( a.n_ctot ) != a_n_ctot )
    {
        throw std::runtime_error
            ( "ni_ie_emf_rhs_dev:  the a lattice changed;"
              " rebuild the table." );
    }
    int t = n_th_lim;
    if( t > real_vec_t::n_th_max )
    {
        t = real_vec_t::n_th_max;
    }
    if( t < 1 )
    {
        t = 1;
    }
    int tt = t;
    if( tt > n_cell )
    {
        tt = n_cell;
    }
    const int nb = ( n_cell + tt - 1 ) / tt;
    wb1_cell_t op;
    op.p_blk   = p_blk;
    op.p_ar6   = p_ar6;
    op.p_cf    = p_cf;
    op.p_fdg   = p_fdg;
    op.p_fsg   = p_fsg;
    op.p_fnz   = p_fnz;
    op.p_fed   = p_fed;
    op.p_aslot = p_aslot;
    op.p_a     = a.dat;
    op.p_lat   = p_lat;
    op.p_ge    = p_ge;
    op.p_keep  = p_keep;
    op.p_comp  = p_comp;
    op.p_r     = p_r;
    dev.launch
    ( wb1_cell_k< wb1_cell_t >, dim3( nb ), dim3( tt ), 0, nullptr,
      op, n_cell );
    dev.sync_all_streams(  );
    return;
};

__host__ void wb0_dev_t::emf_pack
( device::base_t & dev, const int * p_keep, const int * p_comp,
  const int & bc_edge, const float_t * p_x, float_t * p_eemf,
  const int & n_th_lim ) const
{
    if( ! ok(  ) || p_x == nullptr || p_eemf == nullptr )
    {
        return;
    }
    if( p_keep == nullptr || p_comp == nullptr )
    {
        throw std::runtime_error
            ( "ni_ie_emf_pack_dev:  the mass factorisation's"
              " keep / comp maps are null." );
    }
    int t = n_th_lim;
    if( t > real_vec_t::n_th_max )
    {
        t = real_vec_t::n_th_max;
    }
    if( t < 1 )
    {
        t = 1;
    }
    int tt = t;
    if( tt > n_edge )
    {
        tt = n_edge;
    }
    const int nb = ( n_edge + tt - 1 ) / tt;
    wb1_pack_t op;
    op.p_keep  = p_keep;
    op.p_comp  = p_comp;
    op.p_ewall = p_ewall;
    op.bc_edge = bc_edge;
    op.p_x     = p_x;
    op.p_eemf  = p_eemf;
    dev.launch
    ( wb1_pack_k< wb1_pack_t >, dim3( nb ), dim3( tt ), 0, nullptr,
      op, n_edge );
    dev.sync_all_streams(  );
    pole_emf( dev, p_eemf, n_th_lim );
    return;
};

__host__ void wb0_dev_t::face_inc
( device::base_t & dev, const wb_dev_t & w,
  dat_3d_t< float2_t > & bf, const float_t * p_e, const float_t & dt,
  const int & n_th_lim ) const
{
    if( ! w.ok(  ) || ! ok(  ) )
    {
        return;
    }
    if( p_e == nullptr )
    {
        throw std::runtime_error
            ( "ni_ie_face_inc_dev:  the EMF array is null." );
    }
    if( int( bf.n_ctot ) != bf_n_ctot )
    {
        throw std::runtime_error
            ( "ni_ie_face_inc_dev:  the bf lattice changed;"
              " rebuild the table." );
    }
    int t = n_th_lim;
    if( t > real_vec_t::n_th_max )
    {
        t = real_vec_t::n_th_max;
    }
    if( t < 1 )
    {
        t = 1;
    }
    int tt = t;
    if( tt > n_face )
    {
        tt = n_face;
    }
    const int nb = ( n_face + tt - 1 ) / tt;
    wb0_face_t op;
    op.p_wf  = w.p_face;
    op.p_fed = p_fed;
    op.p_fsg = p_fsg;
    op.p_fnz = p_fnz;
    op.p_ee  = p_e;
    op.dt    = dt;
    op.p_bf  = bf.dat;
    dev.launch
    ( wb0_face_k< wb0_face_t >, dim3( nb ), dim3( tt ), 0, nullptr,
      op, n_face );
    dev.sync_all_streams(  );
    return;
};

};    // namespace mhd_ee::ni::edge_mg
