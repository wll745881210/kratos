#pragma once

#include <cstddef>
#include <vector>

#include "edge_mg_iface.h"
#include "edge_mg_assemble.h"
#include "edge_mg_cplx.h"
#include "edge_mg_data.h"
#include "edge_mg_dev_vec.h"
#include "edge_mg_device.h"
#include "edge_mg_eta_dev.h"
#include "edge_mg_geo.h"
#include "edge_mg_global.h"
#include "edge_mg_grad.h"
#include "edge_mg_hier.h"
#include "edge_mg_mf.h"
#include "edge_mg_op.h"
#include "edge_mg_rep_dev.h"
#include "edge_mg_solve.h"
#include "edge_mg_wb_dev.h"
#include "../../../../../../src/mesh/tree/tree.h"

////////////////////////////////////////////////////////////
//  The implicit step's driver:  the state it keeps across
//  steps,  and every host-side action of one step.
//
//  This header is INTERNAL to the module -- it is not the
//  pgen's interface ( that is edge_mg_iface.h ). Nothing
//  here
//  defines a body:  the declarations are satisfied by
//  edge_mg_driver.cpp,  and only the two templates ( the
//  geometry helpers ) are instantiated there.
//
//  The step over the blocks of a rank owns one of these per
//  block ( multiblock/mb_driver.h,  which edge_mg_iface.h
//  holds ),  so the host side of one block is a member
//  of one type instead of a scatter of namespace-level
//  functions.

namespace mhd_ee::ni::edge_mg
{

////////////////////////////////////////////////////////////
//  The state of one implicit step.  It is created once
//  (`new`, never copied) and lives across steps,  which is
//  what makes the matrix-free backend's x a WARM START.

struct step_state_t
{
    bool                  built { false };
    int                  n_edge { 0 };
    int                  n_cell { 0 };
    int                 n_face  { 0 };
    cplx_t                   cx;
    dof_map_t              dof;   // the 1-form ( edge ) space
    dof_map_t            dof_f;   // the 2-form ( face ) space
    //  the compact M1, for the right-hand side M1 a_old and
    //  for the bf -> a bridge ( the representation-in ).
    csr_t                    M1;
    bool         bridge_done { false };
    //  device scratch ( owned here, freed by driver_t::free
    //  )
    void *                p_blk { nullptr };
    void *                p_lat { nullptr };
    void *                p_gr  { nullptr };
    void *                p_xc  { nullptr };
    //  host mirrors. A matrix-free step does NOT touch
    //  them.
    std::vector< cell_blk_t > blk_h;
    std::vector< float2_t >   lat_h;
    std::vector< float_t  >   eta_h;
    std::vector< float_t  >     a_h;
    std::vector< float2_t >    bf_h;
    std::vector< float_t >       far;
    //  the matrix-free backend:  the device hierarchy is
    //  extracted once from the assembled one,  and the
    //  assembled one is then not built at all ( see
    //  edge_mg_mf.h ).
    mf_t                     mf;
    bool                mf_ready { false };
    //  the mode-1 constitutive EMF solves M1 E = M12^T q, a
    //  CONSTANT operator, so it keeps its own hierarchy:
    //  built
    //  and refilled once, then solved with no per-step
    //  refill.
    mf_t                  mf_m1;
    bool              mf_m1_ready { false };
    //  the device tail: the representation bridge and the
    //  face
    //  write-back run on the arrays the step already owns,
    //  so
    //  a step copies no per-cell or per-face array at all.
    rep_dev_t              rep_dev;
    wb_dev_t                    wb;
    wb0_dev_t                  wb0;
    bool               tail_ready { false };
    float_t *           p_rep_old { nullptr };
    float_t *           p_rep_new { nullptr };
};

////////////////////////////////////////////////////////////
//  One block of an implicit step,  and the state it
//  carries.  The phases of a block's part in a step are
//  methods here,  in the order the step over the blocks
//  runs them ( multiblock/mb_driver.h ):
//
//  prepare( )  -> _allocate,  _lattice,  ( _gradient ),
//                 _blocks,  _build ( once )
//  edge_rhs( )  the right-hand side of the edge solve;
//               the solve spans the blocks of the rank
//  expand( )    its solution onto the edge field
//  emf_rhs( ),  emf_pack( )   around the constitutive EMF
//               solve of write-back mode 1,  which spans
//               the blocks as well
//  emf0_part( ),  emf0_pack( )   around the strong EMF of
//               write-back mode 0:  the cells around an
//               edge on a block face lie in two blocks,  so
//               the mean is taken over every edge of the
//               grid ( the dropped ones included )
//  finish( )   -> _tail,  the face write-back
//
//  The EMF of either mode is made regular on the polar
//  rings of the block ( multiblock/mb_driver.h averages a
//  ring over the blocks it spans )  before the faces are
//  updated.
//
//  A mesh of one block is the same step over one block.
//  The phases are public;  the setup-time jobs a block's
//  assembly calls ( the complex,  the face areas,  the
//  device eta assembler,  the M12 product,  the bridge,
//  the G-AGG check ) are private methods.
//  The one exception is the traffic meter:  it is part of
//  the step state,  not of a phase.

class driver_t
{
public:
    ////////// Data //////////
    //  the state ( mirror( ) exposes its host mirrors;
    //  nothing
    //  else reads them )
    step_state_t                  st;
    ////////// Functions //////////
    __host__ driver_t(  );
    __host__ ~driver_t(  );
    //  A step is the phases below in the order of the
    //  step over the blocks of a rank
    //  ( multiblock/mb_driver.h ): prepare, edge_rhs, the
    //  solve,  expand,  ( mode 1 )  emf_rhs,  the solve of
    //  the constitutive EMF,  emf_pack,  ( mode 0 )  the
    //  partial sums emf0_part,  the mean over the blocks,
    //  emf0_pack,  the average of a polar ring over its
    //  blocks,  finish.
    //  The assembly of one step ( everything but the solve
    //  and the write-back ).  With a tree and the block's
    //  region the complex follows the rule of a block grid:
    //  the block is periodic along an axis only where it is
    //  the only block there,  and its walls are its
    //  physical faces,  so an interface is neither a seam
    //  nor a wall.  Without them it follows the rule of a
    //  mesh of one block.
    __host__ void prepare
    ( device::base_t & dev, view_t & v, const par_t & par,
      const mesh::tree_t * tree = nullptr,
      const mesh::region_logic_t * reg = nullptr );
    //  The right-hand side of the edge solve:  the
    //  operator of this step's dt and M1 a_old,  in st.mf.
    __host__ void edge_rhs
    ( device::base_t & dev, view_t & v,
      const float_t & dt );
    //  The solution in st.mf ( level 0 ) onto the edge
    //  field v.a.
    __host__ void expand
    ( device::base_t & dev, view_t & v );
    //  Write-back mode 1:  the right-hand side of the
    //  constitutive EMF solve in st.mf_m1,  from the edge
    //  field;  and its solution ( level 0 of st.mf_m1 )
    //  packed for the face write-back.
    __host__ void emf_rhs
    ( device::base_t & dev, view_t & v );
    __host__ void emf_pack
    ( device::base_t & dev, const par_t & par );
    //  Write-back mode 0:  the partial sums of the block
    //  in the tail state  ( emf0_acc:  eta J . dl summed
    //  over the block's cells around each edge;  emf0_n:
    //  their number ),  from the edge field;  and its EMF
    //  from the mean over the blocks ( p_x:  the block's
    //  edge buffer,  global_solve_t::emf0 ).  The face
    //  update ( finish ) reads the EMF from the tail state.
    __host__ void emf0_part
    ( device::base_t & dev, view_t & v );
    __host__ float_t * emf0_acc(  );
    __host__ float_t * emf0_n(  );
    __host__ void emf0_pack
    ( device::base_t & dev, const par_t & par,
      const float_t * p_x );
    //  Write-back:  the polar groups of the block,  the EMF
    //  they average and the device buffers of the group
    //  table.  A group is one phi ring of radial edges at
    //  one pole and one radial node of the block; its edges
    //  all hold the block's average of the ring's arc.
    //  pole_group( g )  is that radial node  ( the cell
    //  offset of the block is the caller's ), pole_side( g
    //  )
    //  the pole,  pole_size( g )  the number of edges.
    __host__ int pole_n(  ) const;
    __host__ int pole_side( const int & g ) const;
    __host__ int pole_node( const int & g ) const;
    __host__ int pole_size( const int & g ) const;
    //  the local edge of the q-th edge of the groups, in
    //  the
    //  order of the groups; pole_begin( g ) where the edges
    //  of group g start in that order
    __host__ int pole_edge( const int & q ) const;
    __host__ int pole_begin( const int & g ) const;
    //  the compact unknown of the block's local edge e ( -1
    //  where it has none )
    __host__ int comp( const int & e ) const;
    //  the average a group holds now  ( one device scalar )
    //  in the EMF of the mode ( 1 the constitutive,  0 the
    //  strong one )
    __host__ float_t pole_mean
    ( const int & g, const int & mode ) const;
    //  every edge of group g takes val[ g ]  ( a device
    //  buffer of pole_n( ) scalars ); with p_sel ( a device
    //  buffer of pole_n( ) flags ) the groups it marks only
    __host__ void pole_set
    ( device::base_t & dev, const float_t * p_val,
      const int & mode,
      const signed char * p_sel = nullptr );
    //  The face write-back:  the last phase of a step,  on
    //  the edge field and ( mode 1 )  the packed EMF.
    __host__ void finish
    ( device::base_t & dev, view_t & v, const par_t & par,
      solve_stat_t & out );
    //  The strong write-back of a mesh of one block in one
    //  call  ( the EMF formed and averaged over the block's
    //  polar groups,  the faces updated ):  the reference a
    //  gate holds the step over the blocks against.  It is
    //  right only where the block holds every cell around
    //  each of its edges.
    __host__ void finish_legacy
    ( device::base_t & dev, view_t & v, const par_t & par );
    //  release every device buffer ( the solver's finalize
    //  )
    __host__ void free(  );
    //  the array traffic of the LAST step
    __host__ void traffic
    ( int & n_read, int & n_write, int & b_read,
      int & b_write ) const;
    __host__ bool traffic_on(  ) const;
    //  the step state's host mirrors, for a caller that
    //  must
    //  PROVE a step copied nothing. `what` is 0..5 for
    //  blk_h
    //  / lat_h / eta_h / a_h / bf_h / far,  6 for the host
    //  solution vector, 7 for the matrix-free device
    //  vector;
    //  `n` is the size and `on_dev` says whether `pp` is a
    //  device pointer.
    __host__ void mirror
    ( const int & what, void ** pp, int & n, int & on_dev );
    //  An OPTIONAL report on the hierarchy, installed by
    //  the
    //  caller. The module itself asserts the two invariants
    //  of
    //  check_hierarchy( ) and throws; the numbers a human
    //  reads
    //  -- the per-level ladder,  the Galerkin image,  the
    //  smoother's lambda -- are a diagnostic, and the
    //  caller
    //  supplies the sink. The cycle's scalar is passed in,
    //  so
    //  the report never runs the cycle twice.
    //  Production leaves the hook null and prints nothing.
    using hier_audit_t = void (*)
    ( void * ctx, device::base_t & dev, const hier_t & h,
      const std::vector< op_lvl_t > & op, mf_t & mf,
      const type::float2_t & contraction );
    __host__ void audit( void * ctx, hier_audit_t fn );
    //  The cycle settings this block's hierarchies were
    //  built with: the ones the par file gave, or the ones
    //  its first step chose.
    __host__ int n_smooth( void ) const;
    __host__ int coarse_iter( void ) const;

private:
    ////////// The meter //////////
    bool                    tr_on;
    int                tr_n_read;
    int               tr_n_write;
    int                 tr_b_read;
    int                tr_b_write;
    //  the device this driver last ran on ( for the
    //  destructor
    //  only: a step may be the last thing before teardown )
    device::base_t *          p_dev;
    //  the hierarchy report hook ( null in production )
    void *            p_audit_ctx;
    hier_audit_t           p_audit;
    //  what prepare( ) hands the phases:  the step's dt,
    //  the block's periodic axes,  and its walls when the
    //  complex follows the rule of a block grid
    float_t                   dt_;
    //  the launch thread cap, from [nonideal]
    //  ee_thread_limit
    int                    n_th_lim;
    bool                   per_[ 3 ];
    int                  wall_[ 3 ][ 2 ];
    bool                 wall_on_;
    __host__ void read_arr
    ( const std::size_t & n, const std::size_t & el );
    __host__ void write_arr
    ( const std::size_t & n, const std::size_t & el );
    ////////// The setup-time jobs //////////
    __host__ void release( device::base_t & );
    __host__ void build_complex
    ( cplx_t & c, const mesh::geo_t & geo, const idx_t & n_ceff,
      const bool ( & per )[ 3 ],
      const int ( * wall )[ 2 ] = nullptr ) const;
    template< class geo_T >
    __host__ void face_areas
    ( const geo_T & g, const idx_t & i,
      float2_t ( & area )[ 6 ] ) const;
    template< class geo_T >
    __host__ void cells_dev_eta
    ( device::base_t & dev, const geo_T & g, const cplx_t & c,
      const float2_t * p_eta, const float2_t * p_deta,
      const float2_t * p_xc, cell_blk_t * p_dev,
      int * p_n_thr );
    __host__ void prod_rhs_m12
    ( const mesh::geo_t & geo, const idx_t & n_ceff,
      const bool ( & per )[ 3 ], const cell_blk_t * p_blk,
      const float2_t * p_b, float2_t * p_r ) const;
    static __host__ bool a_all_zero
    ( const std::vector< float_t > & a );
    __host__ float_t a_from_bf
    ( device::base_t & dev, const view_t & v, const cplx_t & c,
      const geo_sph_t & g, const geo_t & geo_h,
      const bool ( & per )[ 3 ], const float_t & tol );
    __host__ void check_hierarchy
    ( device::base_t & dev, const hier_t & h,
      const std::vector< op_lvl_t > & op, mf_t & mf );
    //  The two scalars of check_hierarchy( ),  measured on
    //  one built hierarchy: the worst mismatch of the
    //  device
    //  per-level operators against the assembled ones,  and
    //  the contraction of one V-cycle.  No decision here.
    __host__ void measure_hierarchy
    ( device::base_t & dev, const hier_t & h,
      const std::vector< op_lvl_t > & op, mf_t & mf,
      type::float2_t & worst_agg, type::float2_t & contraction );
    //  The two invariants of the hierarchy,  on scalars
    //  already measured: throws when either is out of band.
    static __host__ void assert_hierarchy
    ( const type::float2_t & worst_agg,
      const type::float2_t & contraction,
      const type::float2_t & contract_band = type::float2_t( 0.5 ) );
    //  Builds the block's hierarchy over the ladder of the
    //  settings the par file left out,  and keeps the first
    //  pair whose cycle contracts. On return st.mf is built
    //  and refilled with the pair it keeps,  and the two
    //  scalars are those of that hierarchy.
    __host__ void choose_cycle
    ( device::base_t & dev, const hier_t & h,
      const std::vector< op_lvl_t > & op, const par_t & par,
      const float_t & dt,
      type::float2_t & worst_agg, type::float2_t & contraction );
    ////////// The phases of one step //////////
    __host__ void _allocate
    ( device::base_t & dev, const view_t & v, const cplx_t & c );
    __host__ void _lattice
    ( device::base_t & dev, const view_t & v );
    __host__ void _gradient
    ( device::base_t & dev, const geo_sph_t & g, const cplx_t & c,
      float2_t *& p_deta, float2_t *& p_xc );
    __host__ void _blocks
    ( device::base_t & dev, const geo_sph_t & g, const cplx_t & c,
      const float2_t * p_deta, const float2_t * p_xc );
    __host__ void _build
    ( device::base_t & dev, view_t & v, const par_t & par,
      const geo_sph_t & g, const geo_t & geo_h, const cplx_t & c,
      const bool ( & per )[ 3 ], const float_t & dt );
    __host__ void _bridge_in
    ( device::base_t & dev, const view_t & v, const par_t & par,
      const geo_sph_t & g, const geo_t & geo_h, const cplx_t & c,
      const bool ( & per )[ 3 ] );
    __host__ void _tail_setup
    ( device::base_t & dev, view_t & v, const par_t & par,
      const geo_sph_t & g, const geo_t & geo_h );
    __host__ void _tail
    ( device::base_t & dev, view_t & v, const par_t & par,
      const float_t & dt, solve_stat_t & out );
};

};  // namespace mhd_ee::ni::edge_mg
