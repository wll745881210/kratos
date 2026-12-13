#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "../../../../../../src/device/device.h"
#include "../../../../../../src/mesh/geometry/geometry.h"
#include "../../../../../../src/mesh/types/dat_3d.h"
#include "../../../../../../src/types.h"

#include "edge_mg_cplx.h"
#include "edge_mg_geo.h"

//  the __global__ layer of this file lives in the kernels/
//  subdirectory here.
#include "kernels/ni_ie_kernels.h"

////////////////////////////////////////////////////////////
//  The DEVICE write-back: edge solution -> face field, one
//  thread per face, NO ATOMICS -- face_key is a bijection
//  onto
//  the faces, so each face owns one bf slot. The static
//  per-face
//  table is built once per block geometry; the face walk is
//  pure
//  elementwise arithmetic. A degenerate face is skipped,
//  never
//  divided;  a periodic seam writes both copies.
////////////////////////////////////////////////////////////

namespace mhd_ee::ni::edge_mg
{

using type::    idx_t;
using type::  float_t;
using type:: float2_t;
using mesh::dat_3d_t;

////////////////////////////////////////////////////////////
//  One face,  flattened for the device.
//
//  `slot` is the ABSOLUTE offset into `bf.dat`,  in units
//  of one `float2_t` -- i.e. `bf.idx( nd ) + a`.  It is
//  the whole reason the kernel needs no `idx_t` arithmetic,
//  no ghost offsets and no `n_int` multiply:  everything
//  index-shaped is resolved once,  on the host.
//
//  There is NO sign / orientation field, and that is not an
//  omission:  `bf.at( nd )[ a ]` holds `B_a` AT THE NODE
//  ( the host code stores `flux / ar`, not `+- flux / ar`
//  ),
//  so the face's own normal `a` fully determines the write.
//  The host loop has no sign bookkeeping either -- if one
//  is
//  ever added it must be added here,  once,  next to `a`.

////////////////////////////////////////////////////////////
//  The static per-face table plus the counters a caller
//  wants printed.
////////////////////////////////////////////////////////////

struct wb_dev_t
{
    //  shape / the lattice the table was built for
    idx_t          n;   // cells along the ( block's ) axes
    int       n_face;   // faces in the table
    int       n_cell;   // owner cells ( diagnostics )
    int        n_deg;   // degenerate faces ( pole theta rings )
    int        n_ar0;   // faces with a non-positive owner area
    int n_written;      // faces the kernel actually updates
    int      n_dup2;    // periodic-seam duplicates ( the slot2 set )
    int        n_dsup;  // distinct ( node, component ) slots
    //  the device table
    wb_face_t * p_face;
    //  the host copy ( diagnostics, and the sabotage runs )
    std::vector< wb_face_t > face_h;

    __host__ wb_dev_t(  );
    __host__ bool ok(  ) const;
    ////////// Functions //////////
    __host__ static int fill_far
    ( const cplx_t & c, const float2_t * p_a, float_t * far );
    __host__ void build
    ( const mesh::geo_t & geo, const cplx_t & c,
      const float_t * far_host, const dat_3d_t< float2_t > & bf );
    __host__ void upload( device::base_t & dev );
    __host__ void setup
    ( device::base_t & dev, const mesh::geo_t & geo,
      const cplx_t & c, const float_t * far_host,
      const dat_3d_t< float2_t > & bf );
    __host__ void free( device::base_t & dev );
    __host__ void writeback
    ( device::base_t & dev, dat_3d_t< float2_t > & bf,
      const float_t * p_rep_old, const float_t * p_rep_new,
      const int & n_th_lim ) const;
};

////////////////////////////////////////////////////////////
//  far[ ic*6 + 2a + s ] from the per-face areas.
//
//  `p_a[ f ]` is the area of face `f`,  in the canonical
//  decomposition `c.face_key( f, a, nd )`. The scatter
//  takes
//  the OWNER cell of each face, so the result is, entry by
//  entry, the owner entry of the per-cell 6-area array, and
//  the per-step loop that fills that array can go away.
//
//  Slots that no face owns are LEFT ALONE ( a periodic axis
//  has no high wall ),  so the caller should zero the
//  buffer once before the call -- both producers here do.
//  Returns the number of faces scattered.
////////////////////////////////////////////////////////////


////////////////////////////////////////////////////////////
//  Build the host table.  No device traffic -- `wb_upload`
//  is separate so that the table can be inspected or
//  perturbed before it is sent.
//
//  `far_host` must be the per-cell 6-area array for THIS
//  block's lattice,  i.e. `wb_dev_fill_far`'s output.  `bf`
//  supplies only `idx / n_gh / n_cell / n_int`:  the table
//  is tied to ONE array.
////////////////////////////////////////////////////////////


////////////////////////////////////////////////////////////
//  Allocate / upload the table.  Idempotent:  a second call
//  frees the first table ( the sabotage runs rely on it ).
////////////////////////////////////////////////////////////


////////////////////////////////////////////////////////////
//  setup = build + upload ( one call for production ).
////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////
//  THE KERNEL -- one thread per face,  no atomics.
//
//  The update is elementwise in the face's OWN three
//  numbers,  so the result is bit-identical to the host
//  loop at every PRECISION:  the same expression in the
//  same order,  `float_t( bf )` downcast included ( at
//  PRECISION = 1 the host also downcasts the stored
//  float2_t to float_t before the arithmetic ).
//
//  A face that is degenerate or has no positive
//  area is SKIPPED -- `bf` keeps its value bit for bit.
//  The `deg` test comes FIRST so that a stale / negative
//  area on an eliminated face can never divide.
////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////
//  The launcher.
//
//      ni_ie_writeback_dev( dev, w, bf, rep_old, rep_new,
//                           n_th_lim );
//
//  `bf` is updated IN PLACE on the device;  `rep_old` and
//  `rep_new` are the per-face edge-solution arrays ( what
//  the host loop calls `st.rep` / `rep_new` ).  With
//  `ee_writeback == 1` the caller then swaps them,  exactly
//  as before -- this function never touches `rep`.
//
//  `n_th_lim` caps the block size ( 1 .. 1024 ),  so a
//  par-file knob can compare thread counts without a
//  rebuild.  A full barrier follows,  so the caller sees
//  the updated `bf` when this returns ( the write-back is
//  the end of the step's device work;  the alternative is
//  for every caller to remember the sync ).
////////////////////////////////////////////////////////////


////////////////////////////////////////////////////////////
//  MODE 0 -- the STRONG write-back ( ee_writeback = 0 ):
//      inc[ f ] = -dt * sum_u sg[ u ] * ee[ ed[ u ] ]
//      ee[ e ]  = ( sum_cells ( eta J ) . dl_e ) / cnt[ e ]
//      bf[ slot ] += inc[ f ] / ct_ar
//  Three passes ( cell / edge / face ), three static
//  tables,
//  no atomics: the edge CSR is in ascending cell order, so
//  the
//  device sums in the host's order. Reads the raw p_lat
//  lattice
//  ( ee_subcell shapes the operator,  not the write-back ).
////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////
//  The mode-0 static tables plus its device scratch.
//
//  Everything index-shaped is resolved once,  on the host:
//  the cell's six global faces,  the six per-cell areas
//  ( computed once instead of every step ),  the four
//  ( edge, sign ) pairs of every face, the CSR cell list of
//  every edge,  the edge vectors,  the wall-tangent mask,
//  and the `a`-array slot of every edge.
////////////////////////////////////////////////////////////

struct wb0_dev_t
{
    //  shape
    idx_t          n;
    int       n_cell;   // cells
    int       n_face;   // faces
    int       n_edge;   // edges
    int        n_ctr;   // CSR entries ( one per ( cell, edge ) )
    int        n_deg;   // degenerate faces in the tables
    int       n_wall;   // wall-tangent edges ( bc_edge == 1 )
    int       n_cnt0;   // edges no cell holds ( ee = 0 )
    int     a_n_ctot;   // the `a` array the slots were built for
    int    bf_n_ctot;   // the `bf` array the slots were built for
    int  n_pole_grp;    // one radial EMF ring per ( pole, r ) group
    //  host mirrors ( diagnostics,  and the sabotage runs )
    std::vector< int          >     cf;   // nc*6  faces
    std::vector< float_t      >    ar6;   // nc*6  areas
    std::vector< int          >    fed;   // nf*4  edges
    std::vector< signed char  >    fsg;   // nf*4  signs
    std::vector< signed char  >    fnz;   // nf    count
    std::vector< signed char  >    fdg;   // nf    degenerate
    std::vector< int          >   eptr;   // ne+1  CSR
    std::vector< int          >  ecell;   // n_ctr cells
    std::vector< float_t      >    edl;   // ne*3  edge vector
    std::vector< signed char  >  ewall;   // ne    bc mask
    std::vector< int          >  aslot;   // ne    a slot
    std::vector< float_t      >  triad;   // nc*9  cell-centre triad
    //  mode 1's constitutive EMF:  the cell -> edge map the
    //  RHS `M12^T q` is scattered through
    std::vector< int          >     ge;   // nc*12 global edges
    //  Polar radial edges coincide around each axis ring.
    //  Their EMFs
    //  must be phi-independent, exactly as in the ideal
    //  spherical CT
    //  update, or skipping the zero-area theta face leaves
    //  its edge
    //  circulation in the adjacent cell's divergence.
    std::vector< int          > pole_ptr;   // n_pole_grp + 1
    std::vector< int          > pole_edge;  // grouped radial edge ids
    //  each group's pole ( 0, 1 ) and its radial cell node
    std::vector< int          > pole_side;
    std::vector< int          > pole_node;
    //  the device tables
    int         * p_cf;
    float_t     * p_ar6;
    int         * p_fed;
    signed char * p_fsg;
    signed char * p_fnz;
    signed char * p_fdg;
    int         * p_eptr;
    int         * p_ecell;
    float_t     * p_edl;
    signed char * p_ewall;
    int         * p_aslot;
    float_t     * p_triad;
    int         * p_ge;
    int   * p_pole_ptr;
    int  * p_pole_edge;
    //  per-step scratch ( allocated once,  reused )
    float_t     * p_ej;
    float_t     * p_ee;
    float_t     * p_eemf;  // ne  scratch:  the EMF
    float_t     * p_en;    // ne  scratch:  the cells of the
                           // block around an edge ( mode 0
                           //  )

    __host__ wb0_dev_t(  );
    __host__ bool ok(  ) const;
    ////////// Functions //////////
    template< class geo_T >
    __host__ void build
    ( const geo_T & g, const cplx_t & c, const float_t * far_host,
      const dat_3d_t< float_t > & a, const dat_3d_t< float2_t > & bf );
    __host__ void upload( device::base_t & dev );
    __host__ void free( device::base_t & dev );
    __host__ void setup
    ( device::base_t & dev, const mesh::geo_t & geo, const cplx_t & c,
      const float_t * far_host, const dat_3d_t< float_t > & a,
      const dat_3d_t< float2_t > & bf );
    __host__ void pole_emf
    ( device::base_t & dev, float_t * p_e, const int & n_th_lim ) const;
    __host__ void emf0
    ( device::base_t & dev, const wb_dev_t & w,
      const dat_3d_t< float_t > & a, const float2_t * p_lat,
      const int & bc_edge, const int & n_th_lim ) const;
    __host__ void writeback0
    ( device::base_t & dev, const wb_dev_t & w,
      dat_3d_t< float2_t > & bf, const dat_3d_t< float_t > & a,
      const float2_t * p_lat, const float_t & dt, const int & bc_edge,
      const int & n_th_lim ) const;
    __host__ void emf0_part
    ( device::base_t & dev, const wb_dev_t & w,
      const dat_3d_t< float_t > & a, const float2_t * p_lat,
      const int & n_th_lim ) const;
    __host__ void emf0_pack
    ( device::base_t & dev, const int & bc_edge,
      const float_t * p_x, float_t * p_e, const int & n_th_lim ) const;
    __host__ void pole_set
    ( device::base_t & dev, const float_t * p_val, float_t * p_e,
      const int & n_th_lim, const signed char * p_sel = nullptr ) const;
    __host__ void emf_rhs
    ( device::base_t & dev, const cell_blk_t * p_blk,
      const int * p_keep, const int * p_comp,
      const dat_3d_t< float_t > & a, const float2_t * p_lat,
      float_t * p_r, const int & n_th_lim ) const;
    __host__ void emf_pack
    ( device::base_t & dev, const int * p_keep, const int * p_comp,
      const int & bc_edge, const float_t * p_x, float_t * p_eemf,
      const int & n_th_lim ) const;
    __host__ void face_inc
    ( device::base_t & dev, const wb_dev_t & w,
      dat_3d_t< float2_t > & bf, const float_t * p_e,
      const float_t & dt, const int & n_th_lim ) const;
};

////////////////////////////////////////////////////////////
//  The flat cell index of the per-cell area array:
//      ic = ( i2*n1 + i1 ) * n0 + i0
////////////////////////////////////////////////////////////


////////////////////////////////////////////////////////////
//  Build the host tables.  `far_host` is the per-cell area
//  array a step needs:
//
//      far[ ic*6 + s ] = area of cell ic's side s
//
//  i.e. the OWN parametrisation of the cell -- NOT the
//  owner
//  side of its high faces.  That distinction is real: the
//  spherical policy maps `r = r0 + ( i + xi )*dr` and
//  `mu = ma + xi*( mb - ma )`, so a cell's `s = 1` area and
//  the neighbour's `s = 0` area of the same face differ in
//  the last bits. Pass 1 needs this per-cell FE array. The
//  bf incidence update instead uses wb_face_t::ct_ar,
//  cached
//  directly from the CT mesh's geo.surface.
//
//  Degenerate faces are zeroed here,  before `j_from_curl`
//  sees the array.
////////////////////////////////////////////////////////////


////////////////////////////////////////////////////////////
//  Upload ( frees a previous table first,  so it is safe to
//  re-upload the same struct -- the sabotage runs do ).
////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////
//  Build + upload in one call,  dispatching on the policy.
////////////////////////////////////////////////////////////


////////////////////////////////////////////////////////////
//  pass 1 -- eta ( curl B / A ) per cell.
////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////
//  pass 2 -- the edge average,  in the host's order.
////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////
//  pass 3 -- one update per GLOBAL face.
////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////
//  The mode-0 launcher.
//
//      ni_ie_writeback0_dev( dev, w, w0, bf, a, p_lat,
//                            dt, bc_edge, n_th_lim );
//
//  `w` is the shared face table ( slot + FE / CT areas +
//  degenerate flag ) -- pass 3 reuses it rather than a
//  second
//  slot map.  `w0` is this file's
//  mode-0 table.  `p_lat` is the per-cell tensor lattice on
//  the device ( `st.p_lat`,  six `float2_t` a cell ).
//
//  Per step this costs three launches and ONE barrier:  no
//  array is copied,  the host touches nothing but `dt` and
//  `bc_edge`.  The table is rebuilt only when the block's
//  geometry,  the complex,  or the `a` / `bf` lattices
//  change -- never per step.
////////////////////////////////////////////////////////////


////////////////////////////////////////////////////////////
//  The mode-1 pieces:  the constitutive EMF
//
//      M1 E = M12^T ( eta J flux )
//
//  is solved in the SAME mass-matrix metric the implicit
//  solve
//  uses ( the multigrid's V-cycle at dt = 0 ), and only
//  then
//  does the SAME incidence update as mode 0 run
//  (`wb0_face_k`). Its denominator is the CT geo.surface,
//  so
//  `d2 d1 = 0` makes the CT-flux increment divergence-free
//  for
//  ANY eta -- the
//  Hodge star stays in the constitutive law ( flux ->
//  1-form )
//  and never touches the CT state directly.
//
//  Split into three entry points on purpose: the mass solve
//  in
//  the middle is the caller's ( it owns the multigrid,  its
//  vectors and its tolerance ), so this header owns only
//  the
//  RHS assembly,  the uncompacting and the face update.
////////////////////////////////////////////////////////////



//  Impose polar single-EMF regularity on the raw edge
//  array. This is
//  an edge-boundary condition, not a face-field divergence
//  projection.
//  The average spans the BLOCK: a phi ring cut by block
//  faces is
//  averaged over its blocks by the step over the blocks
//  ( multiblock/mb_driver.h ), which writes the result with
//  the next
//  entry.

//  Every edge of polar group g takes val[ g ];  with p_sel,
//  the groups it marks only.

//  Write-back mode 0 up to the EMF for a block that holds
//  every cell around each of its edges ( a mesh of one
//  block ):
//  p_ee is formed on w0 from the edge state and the eta
//  lattice, and the polar groups of the block are averaged.
//  The face update is ni_ie_face_inc_dev with w0.p_ee.

//  Write-back mode 0 over the blocks,  in two entry points:
//  the partial sums of the block ( p_ee the sum of eta J .
//  dl
//  over the cells of the block around each edge, p_en their
//  number ),  the mean over the blocks being the caller's
//  ( multiblock/global_solve_t::emf0_average );  then the
//  EMF from that mean ( p_x,  the block's edge buffer ),
//  with the polar groups of the block averaged.


////////////////////////////////////////////////////////////
//  The device write-back ops. Each holds the table pointers
//  it walks and does the work of ONE face / edge / cell /
//  group
//  in apply();  the __global__ layer is a thin dispatcher.

//  mode-0 cell: eta J per cell, rotated to the Cartesian
//  triad.
struct wb0_cell_t
{
    const int         * p_cf;
    const float_t     * p_ar6;
    const signed char * p_fdg;
    const signed char * p_fsg;
    const signed char * p_fnz;
    const int         * p_fed;
    const int         * p_aslot;
    const float_t     * p_a;
    const float2_t    * p_lat;
    const float_t     * p_triad;
    float_t           * p_ej;
    //  J = curl B / A per cell,  the discrete dual curl.
    __host__ __device__ static void j_from_curl
    ( const float2_t ( & curl_f )[ 6 ], const float2_t ( & area )[ 6 ],
      float2_t ( & jc )[ 3 ] )
    {
        for( int a = 0; a < 3; ++ a )
        {
            const int lo = 2 * a;
            const int hi = 2 * a + 1;
            const bool vl = area[ lo ] > float2_t( 0 );
            const bool vh = area[ hi ] > float2_t( 0 );
            if( vl && vh )
            {
                jc[ a ] = float2_t( 0.5 )
                    * ( curl_f[ hi ] / area[ hi ]
                      + curl_f[ lo ] / area[ lo ] );
            }
            else if( vl || vh )
            {
                jc[ a ] = vh ? curl_f[ hi ] / area[ hi ]
                             : curl_f[ lo ] / area[ lo ];
            }
            else
            {
                jc[ a ] = float2_t( 0 );
            }
        }
        return;
    };
    __device__ void apply( const int & ic ) const
    {
        float2_t cf[ 6 ], ar[ 6 ];
        for( int s = 0; s < 6; ++ s )
        {
            const int gf = p_cf[ ic * 6 + s ];
            ar[ s ] = float2_t( p_ar6[ ic * 6 + s ] );
            if( p_fdg[ gf ] != 0 )
            {
                cf[ s ] = float2_t( 0 );
                continue;
            }
            const int nz = int( p_fnz[ gf ] );
            float2_t t( 0 );
            for( int u = 0; u < nz; ++ u )
            {
                const int fe = p_fed[ gf * 4 + u ];
                t += float2_t( p_fsg[ gf * 4 + u ] )
                   * float2_t( p_a[ p_aslot[ fe ] ] );
            }
            cf[ s ] = t;
        }
        float2_t j3[ 3 ];
        j_from_curl( cf, ar, j3 );
        const float2_t * e = p_lat + ic * 6;
        const float2_t v0 = e[ 0 ] * j3[ 0 ]
                          + e[ 3 ] * j3[ 1 ]
                          + e[ 4 ] * j3[ 2 ];
        const float2_t v1 = e[ 3 ] * j3[ 0 ]
                          + e[ 1 ] * j3[ 1 ]
                          + e[ 5 ] * j3[ 2 ];
        const float2_t v2 = e[ 4 ] * j3[ 0 ]
                          + e[ 5 ] * j3[ 1 ]
                          + e[ 2 ] * j3[ 2 ];
        const float_t * T = p_triad + ic * 9;
        p_ej[ ic * 3     ] = float_t( T[ 0 ] * v0
                                    + T[ 3 ] * v1
                                    + T[ 6 ] * v2 );
        p_ej[ ic * 3 + 1 ] = float_t( T[ 1 ] * v0
                                    + T[ 4 ] * v1
                                    + T[ 7 ] * v2 );
        p_ej[ ic * 3 + 2 ] = float_t( T[ 2 ] * v0
                                    + T[ 5 ] * v1
                                    + T[ 8 ] * v2 );
        return;
    };
};

//  mode-1 cell: the FLUX forces ( no rotation ), M12^T q
//  scatter.
struct wb1_cell_t
{
    const cell_blk_t  * p_blk;
    const float_t     * p_ar6;
    const int         * p_cf;
    const signed char * p_fdg;
    const signed char * p_fsg;
    const signed char * p_fnz;
    const int         * p_fed;
    const int         * p_aslot;
    const float_t     * p_a;
    const float2_t    * p_lat;
    const int         * p_ge;
    const int         * p_keep;
    const int         * p_comp;
    float_t           * p_r;
    __device__ void apply( const int & ic ) const
    {
        float2_t cf[ 6 ], ar[ 6 ];
        for( int s = 0; s < 6; ++ s )
        {
            const int gf = p_cf[ ic * 6 + s ];
            ar[ s ] = float2_t( p_ar6[ ic * 6 + s ] );
            if( p_fdg[ gf ] != 0 )
            {
                cf[ s ] = float2_t( 0 );
                continue;
            }
            const int nz = int( p_fnz[ gf ] );
            float2_t t( 0 );
            for( int u = 0; u < nz; ++ u )
            {
                const int fe = p_fed[ gf * 4 + u ];
                t += float2_t( p_fsg[ gf * 4 + u ] )
                   * float2_t( p_a[ p_aslot[ fe ] ] );
            }
            cf[ s ] = t;
        }
        float2_t j3[ 3 ];
        wb0_cell_t::j_from_curl( cf, ar, j3 );
        const float2_t * e = p_lat + ic * 6;
        const float2_t v0 = e[ 0 ] * j3[ 0 ]
                          + e[ 3 ] * j3[ 1 ]
                          + e[ 4 ] * j3[ 2 ];
        const float2_t v1 = e[ 3 ] * j3[ 0 ]
                          + e[ 1 ] * j3[ 1 ]
                          + e[ 5 ] * j3[ 2 ];
        const float2_t v2 = e[ 4 ] * j3[ 0 ]
                          + e[ 5 ] * j3[ 1 ]
                          + e[ 2 ] * j3[ 2 ];
        float_t q[ 6 ];
        for( int s = 0; s < 6; ++ s )
        {
            const float2_t va = ( s / 2 == 0 ? v0
                               : s / 2 == 1 ? v1 : v2 );
            q[ s ] = float_t( p_ar6[ ic * 6 + s ] ) * float_t( va );
        }
        const cell_blk_t & b = p_blk[ ic ];
        const int * ge = p_ge + ic * 12;
        for( int el = 0; el < 12; ++ el )
        {
            const int e_g = ge[ el ];
            if( e_g < 0 )
            {
                continue;
            }
            const int k = p_comp[ e_g ];
            if( k < 0 || p_keep[ e_g ] == 0 )
            {
                continue;
            }
            float_t t( 0 );
            for( int s = 0; s < 6; ++ s )
            {
                t += float_t( b.m12[ el * 6 + s ] ) * q[ s ];
            }
            atomicAdd( & p_r[ k ], t );
        }
        return;
    };
};

//  mode-0 edge mean ( host order ), and the partial-sum
//  variant.
struct wb0_edge_t
{
    const int         * p_eptr;
    const int         * p_ecell;
    const float_t     * p_edl;
    const signed char * p_ewall;
    const float_t     * p_ej;
    int                 bc_edge;
    float_t           * p_ee;
    __device__ void apply( const int & e ) const
    {
        const int b = p_eptr[ e ];
        const int n = p_eptr[ e + 1 ] - b;
        float_t acc( 0 );
        for( int q = 0; q < n; ++ q )
        {
            const int cc = p_ecell[ b + q ];
            acc += p_ej[ cc * 3     ] * p_edl[ e * 3     ]
                 + p_ej[ cc * 3 + 1 ] * p_edl[ e * 3 + 1 ]
                 + p_ej[ cc * 3 + 2 ] * p_edl[ e * 3 + 2 ];
        }
        float_t ee( 0 );
        if( n > 0 )
        {
            ee = acc / float_t( n );
        }
        if( bc_edge == 1 && p_ewall[ e ] != 0 )
        {
            ee = float_t( 0 );
        }
        p_ee[ e ] = ee;
        return;
    };
};

struct wb0_edge_part_t
{
    const int     * p_eptr;
    const int     * p_ecell;
    const float_t * p_edl;
    const float_t * p_ej;
    float_t       * p_acc;
    float_t       * p_en;
    __device__ void apply( const int & e ) const
    {
        const int b = p_eptr[ e ];
        const int n = p_eptr[ e + 1 ] - b;
        float_t acc( 0 );
        for( int q = 0; q < n; ++ q )
        {
            const int cc = p_ecell[ b + q ];
            acc += p_ej[ cc * 3     ] * p_edl[ e * 3     ]
                 + p_ej[ cc * 3 + 1 ] * p_edl[ e * 3 + 1 ]
                 + p_ej[ cc * 3 + 2 ] * p_edl[ e * 3 + 2 ];
        }
        p_acc[ e ] = acc;
        p_en[ e ]  = float_t( n );
        return;
    };
};

//  uncompact the global mean / the constitutive solution.
struct wb0_unpack_t
{
    const signed char * p_ewall;
    int                 bc_edge;
    const float_t     * p_x;
    float_t           * p_e;
    __device__ void apply( const int & e ) const
    {
        float_t ee = p_x[ e ];
        if( bc_edge == 1 && p_ewall[ e ] != 0 )
        {
            ee = float_t( 0 );
        }
        p_e[ e ] = ee;
        return;
    };
};

struct wb1_pack_t
{
    const int         * p_keep;
    const int         * p_comp;
    const signed char * p_ewall;
    int                 bc_edge;
    const float_t     * p_x;
    float_t           * p_eemf;
    __device__ void apply( const int & e ) const
    {
        float_t ee( 0 );
        const int k = p_comp[ e ];
        if( k >= 0 && p_keep[ e ] != 0 )
        {
            ee = p_x[ k ];
        }
        if( bc_edge == 1 && p_ewall[ e ] != 0 )
        {
            ee = float_t( 0 );
        }
        p_eemf[ e ] = ee;
        return;
    };
};

//  the face incidence update ( mode 0 ) and the
//  representation
//  face update ( mode 1 ).
struct wb0_face_t
{
    const wb_face_t   * p_wf;
    const int         * p_fed;
    const signed char * p_fsg;
    const signed char * p_fnz;
    const float_t     * p_ee;
    float_t             dt;
    float2_t          * p_bf;
    __device__ void apply( const int & f ) const
    {
        const wb_face_t & r = p_wf[ f ];
        if( r.deg != 0 )
        {
            return;
        }
        const float_t ar = r.ct_ar;
        if( ! ( ar > float_t( 0 ) ) )
        {
            return;
        }
        const int nz = int( p_fnz[ f ] );
        float_t sum( 0 );
        for( int u = 0; u < nz; ++ u )
        {
            sum += float_t( p_fsg[ f * 4 + u ] )
                 * p_ee[ p_fed[ f * 4 + u ] ];
        }
        const float_t inc = - dt * sum;
        const float2_t db = float2_t( inc / ar );
        p_bf[ r.slot ] += db;
        if( r.slot2 >= 0 )
        {
            p_bf[ r.slot2 ] += db;
        }
        return;
    };
};

struct wb1_face_t
{
    const wb_face_t * p_f;
    float2_t        * p_bf;
    const float_t   * p_old;
    const float_t   * p_new;
    __device__ void apply( const int & f ) const
    {
        const wb_face_t & r = p_f[ f ];
        if( r.deg != 0 )
        {
            return;
        }
        const float_t ar = r.ar;
        if( ! ( ar > float_t( 0 ) ) )
        {
            return;
        }
        const float_t bh   = float_t( p_bf[ r.slot ] );
        const float_t flux = bh * ar + p_new[ f ] - p_old[ f ];
        const float_t b_n  = flux / ar;
        p_bf[ r.slot ] = float2_t( b_n );
        if( r.slot2 >= 0 )
        {
            p_bf[ r.slot2 ] = float2_t( b_n );
        }
        return;
    };
};

//  the polar radial-EMF ring average,  and the ring write.
struct pole_emf_t
{
    const int * p_ptr;
    const int * p_edge;
    float_t   * p_e;
    __device__ void apply( const int & g ) const
    {
        const int b = p_ptr[ g ];
        const int n = p_ptr[ g + 1 ] - b;
        if( n <= 0 )
        {
            return;
        }
        float_t sum( 0 );
        for( int u = 0; u < n; ++ u )
        {
            sum += p_e[ p_edge[ b + u ] ];
        }
        const float_t mean = sum / float_t( n );
        for( int u = 0; u < n; ++ u )
        {
            p_e[ p_edge[ b + u ] ] = mean;
        }
        return;
    };
};

struct pole_set_t
{
    const int         * p_ptr;
    const int         * p_edge;
    const float_t     * p_val;
    float_t           * p_e;
    const signed char * p_sel;
    __device__ void apply( const int & g ) const
    {
        if( p_sel != nullptr && p_sel[ g ] == 0 )
        {
            return;
        }
        const int b = p_ptr[ g ];
        const int n = p_ptr[ g + 1 ] - b;
        const float_t v = p_val[ g ];
        for( int u = 0; u < n; ++ u )
        {
            p_e[ p_edge[ b + u ] ] = v;
        }
        return;
    };
};

};                              // namespace mhd_ee::ni::edge_mg

#include "edge_mg_wb_dev_impl.h"
