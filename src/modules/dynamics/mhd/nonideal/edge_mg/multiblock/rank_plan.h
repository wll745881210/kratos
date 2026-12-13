#pragma once

#include <cstddef>
#include <map>
#include <type_traits>
#include <vector>

#include "../../../../../../../src/comm/comm.h"
#include "../../../../../../../src/device/device.h"
#include "../../../../../../../src/types.h"
#include "topology.h"
#include "../edge_mg_dev_vec.h"

namespace mhd_ee::ni::edge_mg::multiblock
{
//  The real type of the solver.  Without the alias the
//  name would be the one of the device header,  a float.
using type::float_t;
static_assert(
    std::is_same< float_t, type::float_t >::value,
    "float_t is the real type of the solver" );

//  The share of one rank in the edge spaces:  owned entries
//  first, then the rest. update sends an owner's value to
//  every
//  holder; add sends a holder's partial sum to the owner.
//  The
//  lists are exchanged once at build; tags come from a
//  per-plan
//  base above the mesh's boundary exchange.

class rank_plan_t
{
public:
    ////////// Constants //////////
    //  space_dof:  the degrees of freedom;  space_all:
    //  every edge of the map.
    static const int space_dof = 0;
    static const int space_all = 1;
    static const int n_space   = 2;
    ////////// Functions //////////
    __host__ rank_plan_t( comm::base_t & com,
                          const global_topology_t & topo );
    __host__ ~rank_plan_t( );
    rank_plan_t( const rank_plan_t & ) = delete;
    rank_plan_t & operator =
        ( const rank_plan_t & ) = delete;
    //  The entries of one space by their keys,  in the
    //  order the edge map numbers them.  The degrees of
    //  freedom come first.
    __host__ void add_space
    ( const int & space, const std::vector< key_t > & key );
    //  The exchange of the lists with the other ranks.
    //  Throws std::logic_error when another rank holds
    //  an entry this rank does not have,  or does not
    //  own.
    __host__ void close( );
    __host__ int n_own( const int & space ) const;
    __host__ int n_all( const int & space ) const;
    //  The place of the entry the edge map numbers `g`.
    __host__ int loc( const int & space, const int & g )
        const;
    //  The rank owning that entry,  -1 when this rank
    //  does.
    __host__ int owner( const int & space, const int & g )
        const;
    //  The entries another rank also holds.
    __host__ std::size_t n_shared( ) const;
    //  The two exchanges over a device vector of one
    //  space,  on the default stream.  Each returns when
    //  its messages have arrived.
    __host__ void update( device::base_t & dev,
                          float_t * p_v,
                          const int & space ) const;
    __host__ void add( device::base_t & dev, float_t * p_v,
                       const int & space ) const;
    //  The sum of a device scalar over the ranks,  in
    //  place.
    __host__ void sum( device::base_t & dev,
                       float_t * p_s ) const;
private:
    ////////// Types //////////
    //  One list of shared entries with one rank:  their
    //  places in the vector here,  in the order of their
    //  keys.
    struct list_t
    {
        std::vector< int >               pos;
        mutable int *                  p_pos
            { nullptr };
        mutable float_t *               p_buf
            { nullptr };
    };
    //  The shared entries with one rank,  by who owns
    //  them.
    struct partner_t
    {
        //  the other rank owns them:  this rank sends
        //  its partial sums and receives the values
        list_t                           theirs;
        //  this rank owns them:  it sends the values
        //  and receives partial sums
        list_t                             mine;
    };
    struct space_t
    {
        int                              n_own
            { 0 };
        std::vector< int >                  loc;
        std::vector< int >                owner;
        std::map< key_t, int >           by_key;
        std::vector< key_t >              keys;
        std::vector< partner_t >            pt;
    };
    ////////// Data //////////
    comm::base_t *                      p_com;
    const global_topology_t *        p_topo;
    int                               my_rank;
    int                               n_rank;
    int                              tag_base;
    mutable device::base_t *           p_dev;
    std::vector< space_t >                sp;
    std::size_t                       n_shared_;
    ////////// Functions //////////
    //  The exchange `add` ( ) or `update` ( ) over one
    //  space.
    __host__ void _exchange
    ( device::base_t & dev, float_t * p_v,
      const int & space, const bool & is_add ) const;
    ////////// Constants //////////
    //  The threads of the small exchange kernels.
    static constexpr int n_th_lim =
        real_vec_t::n_th_lim_def;
    //  The base of the tags of one plan: every plan takes a
    //  block of sixteen tags above the mesh's boundary
    //  exchange.
    static int n_plan;
    __host__ static int _tag_base( );
};

}  // namespace mhd_ee::ni::edge_mg::multiblock
