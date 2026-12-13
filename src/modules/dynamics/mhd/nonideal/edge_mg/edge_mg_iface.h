#pragma once

#include "edge_mg_data.h"
#include "edge_mg_device.h"

////////////////////////////////////////////////////////////
//  Interface of the edge-centred implicit diffusion solver.
//
//  This header is the ONLY thing a pgen ( or the module's
//  ni_t ) may include:  declarations and plain data,  no
//  device code,  no templates.  All the kernels and the
//  driver live in edge_mg.cpp.

#include <vector>

class input;

namespace device
{
class base_t;
}

namespace comm
{
class base_t;             // the communicator of the mesh
}

namespace mesh
{
struct region_logic_t;
struct tree_t;
}

namespace mhd_ee::ni::edge_mg
{
using type::float_t;


////////////////////////////////////////////////////////////
//  Knobs.  All under  [nonideal]  with the  ee_  prefix.
//  Every one of them defaults to the OFF value;  the leg
//  runs only when  ee_enable > 0.  See par_t::read().

struct par_t
{
    ////////// Data //////////
    int       enable;    // ee_enable   ( the whole leg )
    int        solve;    // ee_solve    0 = diagnostic only,  state untouched,
                         //  1 = assemble + solve + write
                         //  back
    int      subcell;    // ee_subcell  0 = one tensor a cell,  1 = + Taylor
    int      ee_coarsen; // cdir bits: 1 = r, 2 = theta, 4 = phi
    int      ee_verb;    // print the diagnostic every cycle
    int      ee_iter;    // iteration ( or cycle ) cap
    int     ee_nlevel;   // MG levels
    int    ee_n_smooth;  // smoothing sweeps per level
    //  bc_edge: 0 legacy / 1 n x E = 0 on wall-tangent
    //  edges / 2 n x B = 0 ( Dirichlet edge elimination ).
    int      bc_edge;
    //  ee_writeback: 0 = the strong increment,  with the
    //  EMF of an edge the mean of eta J . dl over the
    //  cells around it;  1 = the constitutive EMF,  M1 E =
    //  M12^T ( eta J ) solved on the edge space,  written
    //  as -dt d1( E ).
    int  ee_writeback;
    //  ee_dt: the dt TARGET of the implicit edge leg ( and
    //  of
    //  the STS A/B ). 0 = no target: the cycle runs at the
    //  ideal CFL.  > 0 = the cycle dt is capped at
    //  ee_dt_fac * ee_dt ( `[nonideal] ee_dt_fac`, default
    //  1,
    //  a plain factor -- 2 or 5 lets a sweep approach the
    //  ideal
    //  CFL without editing ee_dt, 0.9 buys margin ). It is
    //  a
    //  BOUND, never an override: min( ideal CFL, fac *
    //  ee_dt ).
    //  The Ohmic / ambipolar parabolic cap is NOT applied
    //  while
    //  the leg actually diffuses ( ee_enable && ee_solve ).
    float_t   ee_dt;
    //  ee_a_bridge:  representation IN,  M1 a = M12 b,
    //  when no edge state is available ( first step /
    //  restart ).  bf is converted from B.n to a flux with
    //  the CT face areas.
    int  ee_a_bridge;
    float_t    ee_tol;   // relative residual target
    //  ee_emf_tol: relative residual target of the per-step
    //  constitutive EMF solve M1 E = M12^T ( eta J flux )
    //  in
    //  the write-back tail.  It is NOT the implicit solve's
    //  tolerance:  E is a post-processing projection,  its
    //  error enters the flux increment only, and a
    //  mass-matrix
    //  system's attainable accuracy is limited by the
    //  V-cycle's
    //  smoothing -- asking for ee_tol = 1e-12 stalls the CG
    //  on
    //  its round-off floor until the iteration cap. Default
    //  1e-4: E's own discretization error is ~1e-3 relative
    //  ( it is a projection,  not a state ),  so solving it
    //  below that buys nothing; 1e-4 takes 1-2 iterations,
    //  a
    //  tighter target costs a full extra linear solve per
    //  step
    //  ( measured: 1e-8 doubles the magnetized bench's step
    //  ).
    //  The M1 hierarchy is constant,  so this solve is
    //  warm-started from the previous step's E.
    float_t    ee_emf_tol;
    //  ee_coarse_iter / ee_coarse_tol:  the cap and the
    //  tolerance of the COARSEST level's nested PCG. A
    //  solver
    //  setting, not a method setting: the coarse solve only
    //  conditions the V-cycle, so shrinking it costs
    //  accuracy
    //  nothing and can pay 3x of a step.  The defaults are
    //  set by par_t( ).
    int   ee_coarse_iter;
    float_t ee_coarse_tol;
    //  ee_contract_band: the one-V-cycle contraction tripwire
    //  ( default 0.5 ).  A high-contrast corona ( e.g. a
    //  density-reduced wind IC ) can leave the geometric
    //  V-cycle a weaker preconditioner; the outer CG still
    //  converges, so the band may be raised deliberately for
    //  such a block.  < 1 always ( a non-contracting cycle is
    //  never a usable preconditioner ).
    float_t ee_contract_band;
    //  Whether the par file gave ee_n_smooth and
    //  ee_coarse_iter. A block whose par leaves one of them
    //  out chooses its value on its first step ( the
    //  cycle's
    //  needs are a property of the block; driver_t::_build
    //  ).
    bool  ee_n_smooth_set;
    bool  ee_coarse_iter_set;
    //  ee_dbg: diagnostic bits, read once and carried by
    //  the
    //  solvers ( 1 = rep trace, 2 = pcg trace, 4 = coarse
    //  stats ).
    int      ee_dbg;
    //  ee_thread_limit: the launch thread cap ( cf. hydro's
    //  [dynamics] thread_limit ); 0 = the built-in default.
    int      ee_thread_limit;
    ////////// Functions //////////
    __host__ par_t(  );
    __host__ void read( const input & );
};

////////////////////////////////////////////////////////////
//  The solver of the implicit leg.  One instance per
//  enrolled integrator,  so the per-block arrays live in
//  the block data ( fld_t ) and only the small reductions
//  live here.
//
//  A step is one solve over the edge space of the blocks
//  of the rank,  and of every rank over the ranks
//  ( multiblock/mb_driver.h );  a mesh of one block is the
//  same step over one block.

class driver_t;           // one block ( edge_mg_driver.h )
namespace multiblock
{
class mb_driver_t;        // the step over the blocks
}

class solver_t
{
public:
    ////////// Data //////////
    par_t               par;
    bool               ready;
    float_t *        p_dmax;   // device: max |div b| ( smoke )
    float_t        div_dmax;   // host  : last read-back
    //  the last solve,  so a caller can quote its cost
    int               last_it;
    int            last_nred;
    int           last_ncomm;
    float_t         last_res;
    //  null until the first step
    multiblock::mb_driver_t * p_mb;
    ////////// Functions //////////
    __host__ solver_t(  );
    __host__ ~solver_t(  );
    __host__ void  read   ( const input & );
    __host__ void  setup  ( device::base_t & );
    //  The step over the blocks of the rank:  one view per
    //  local block,  with its host geo,  their regions in
    //  the same order,  and the mesh's tree.  `p_com` is
    //  the communicator of the mesh;  with more than one
    //  rank the solve spans the blocks of all of them.  A
    //  step runs on the default stream and joins the
    //  streams of the device at both of its ends.
    __host__ void  step
    ( device::base_t &, std::vector< view_t > &,
      const std::vector< mesh::region_logic_t > &,
      const mesh::tree_t &, comm::base_t * p_com );
    //  The same step over a mesh of one block.
    __host__ void  step   ( device::base_t &, const void *,
                            view_t & );
    __host__ void  finalize( device::base_t & );
    //  The driver of the first block,  created on first
    //  use.  Only a caller that wants the hierarchy report
    //  calls this ( driver_t::audit );  step( ) above is
    //  the production caller.
    __host__ driver_t * driver( void );
    //  The driver of local block b,  for a gate that reads
    //  the blocks' own arrays.
    __host__ driver_t * driver( const int & b );
    //  the array traffic of the LAST implicit step ( zero
    //  reads and zero writes is the invariant ).
    __host__ void  traffic_read
    ( int & n_read, int & n_write, int & b_read,
      int & b_write ) const;
    __host__ bool  traffic_on( void ) const;
};


////////////////////////////////////////////////////////////
//  The exit meter:  the array traffic of the LAST implicit
//  step ( solver_t::traffic_read above ).
//
//  The criterion is reads = 0 AND writes = 0:  inside one
//  implicit step,  no per-cell or per-face array may cross
//  the bus.  O(1) scalars do not count -- reading an
//  iteration count or a residual back is scheduling,  not a
//  violation. The setup traffic ( grid, coefficients, the
//  numbering ) moves once and is not counted either.
//
//  A hand-written meter can always be wrong,  and it cannot
//  see storage it never instruments,  so a caller that must
//  PROVE a step copied nothing uses driver_t::mirror( ) in
//  edge_mg_driver.h instead -- that accessor is NOT
//  declared
//  here.

};  // namespace edge_mg
