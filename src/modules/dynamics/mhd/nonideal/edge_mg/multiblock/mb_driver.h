#pragma once

#include <cstddef>
#include <exception>
#include <map>
#include <memory>
#include <vector>

#include "../../../../../../../src/device/device.h"
#include "../edge_mg_driver.h"
#include "coarse_grid.h"
#include "edge_map.h"
#include "face_sync.h"
#include "global_solve.h"
#include "rank_plan.h"
#include "refine.h"
#include "topology.h"

namespace comm
{
class base_t;
}

namespace mhd_ee::ni::edge_mg::multiblock
{

//  One implicit step over the blocks of one rank: each
//  block
//  keeps its own driver_t; the phases run over all blocks
//  with
//  each solve spanning them ( global_solve_t ). A mesh of
//  one
//  block is the same step over one block -- no separate
//  path.

class mb_driver_t
{
public:
    ////////// Types //////////
    struct block_t
    {
        std::unique_ptr< driver_t >    drv;
        mesh::region_logic_t           reg;
    };
    ////////// Functions //////////
    __host__ mb_driver_t( );
    __host__ ~mb_driver_t( );
    mb_driver_t( const mb_driver_t & ) = delete;
    mb_driver_t & operator = ( const mb_driver_t & )
        = delete;
    //  One step.  `v` holds one view per local block,  with
    //  its host geo ( v.p_geo_h ),  and `reg` the block's
    //  region;  both in the order the blocks are passed
    //  every time ( the edge map is built in it,  once ).
    //  `p_com` is the communicator of the mesh:  with more
    //  than one rank the step spans their blocks.
    __host__ void step
    ( device::base_t & dev, std::vector< view_t > & v,
      const std::vector< mesh::region_logic_t > & reg,
      const mesh::tree_t & tree, const par_t & par,
      solve_stat_t & out, comm::base_t * p_com = nullptr );
    //  The same step over one block that is the whole
    //  mesh:  the block grid of one block.
    __host__ void step
    ( device::base_t & dev, view_t & v, const par_t & par,
      solve_stat_t & out );
    //  The drivers,  the tables and the scratch.
    __host__ void free( );
    //  The driver of the first block,  created on first
    //  use:  a caller that installs the hierarchy report
    //  ( driver_t::audit ) does so before the first step.
    __host__ driver_t * driver( void );
    //  The state of the last step,  for a gate.
    __host__ const edge_map_t & map( ) const;
    __host__ const global_solve_t & solver( ) const;
    __host__ const std::vector< block_t > & blocks( )
        const;
private:
    ////////// Data //////////
    std::vector< block_t >                   blk;
    std::unique_ptr< global_topology_t >   topo;
    //  The keys and the interface relation of a grid whose
    //  leaves sit at two levels; null on a same-level grid,
    //  which keeps the topology and takes no interface.
    std::unique_ptr< refine_t >             ref;
    std::unique_ptr< rank_plan_t >          plan;
    //  the coarse grid over the blocks and the shared
    //  unknowns of the mesh,  per system;  none on a mesh
    //  of one block
    std::unique_ptr< coarse_grid_t >           cg[ 2 ];
    std::unique_ptr< face_sync_t >             fs[ 2 ];
    edge_map_t                                em;
    global_solve_t                            gs;
    comm::base_t *                        p_com;
    bool                                  built;
    //  the ring averages of one block,  on the device
    float_t *                       p_pole_val;
    signed char *                   p_pole_sel;
    //  the value of every ring of more than one block,  at
    //  every block that holds it,  by the block and by the
    //  ring's pole and radial node in the domain
    std::map< std::pair< std::size_t,
                        std::pair< int, int > >,
              float_t >               val_ring;
    int                               n_pole_cap;
    device::base_t *               p_dev;
    ////////// Functions //////////
    //  The polar groups of every block,  in the EMF of the
    //  mode ( 1 the constitutive,  0 the strong one ):  the
    //  arcs of one ring get the mean of the ring.
    __host__ void _ring_average
    ( device::base_t & dev, const int & mode );
    //  The edge map and the solver's tables,  from the
    //  assembled blocks.
    __host__ void _build
    ( device::base_t & dev, const mesh::tree_t & tree,
      const par_t & par, const std::vector< view_t > & v );
    //  The edge map of a mixed-level grid:  the keys come
    //  from `refine_t`,  and every interface edge is
    //  declared with its two halves.
    __host__ void _build_refined
    ( const mesh::tree_t & tree, const par_t & par );
    //  The coarse grid over the blocks,  once the
    //  hierarchies and the tables exist.
    __host__ void _coarse_grid
    ( device::base_t & dev, const par_t & par,
      const std::vector< view_t > & v );
    //  The tables and the drivers' scratch,  so that the
    //  next step builds them again.
    __host__ void _drop( );
    //  Whether a rank failed:  the flag is the maximum
    //  over the ranks,  and a rank that did not fail gets
    //  the error of the step.
    __host__ bool _any_failed( std::exception_ptr & err );
};

};  // namespace mhd_ee::ni::edge_mg::multiblock
