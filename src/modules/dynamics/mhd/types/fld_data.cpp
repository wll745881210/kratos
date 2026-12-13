#include "fld_data.h"

namespace dynamics::mhd
{
////////////////////////////////////////////////////////////
// Data chunk for MHD

__host__ int & fld_t::n_stp(  ) const
{
    return const_cast< fld_t * >( this )->bf.n_step;
}

__host__ std::string fld_t::prefix(  ) const
{
    return "field_";
}

__host__ void fld_t::setup
( const f_new_t &  f_new, const geo_t & geo )
{
    auto n_ceff = geo  .  n_ceff;
    for( auto   & n_s  :  n_ceff.x )
        n_s +=  ( n_s  >  1 );
    idx_t n_gh  ( order(  ) );
    idx_t ones         (  1 );
    bf.init( f_new, n_ceff, n_gh, 3, n_stp(  ) );
    ec.init( f_new, n_ceff, n_gh, 3,         1 );
    ee.init( f_new, n_ceff, ones, 3,         1 );
    if( need_ni )
    {
        e_dif  .init( f_new, n_ceff, ones, 3, 1 );
        j_edge .init( f_new, n_ceff, ones, 3, 1 );
        e_diag .init( f_new, n_ceff, ones, 3, 1 );
        nod_w  .init( f_new, n_ceff, ones, 1, 1 );
        nod_p  .init( f_new, n_ceff, ones, 1, 1 );
        heat   .init( f_new, geo.n_ceff, n_gh, 2, 1 );
        bf_prev.init( f_new, n_ceff, n_gh, 3, 1 );
    }
    if( need_ni_ee )
    {
        a_edge .init( f_new, n_ceff, ones, 3, 1 );
        eta_cc .init( f_new, n_ceff, ones, 6, 1 );
    }
    if( need_ni_imp )
        cg_x .init( f_new, n_ceff, n_gh, 3, 1 );
    if( need_ni_proj )
    {
        //  No ghost ring: the projection's kernels index
        //  the
        //  potential by the real cells only ( see mg_cc_lam
        //  ).
        idx_t none( idx_t::null(  ) );
        phi  .init( f_new, geo.n_ceff, none, 1, 1 );
        prhs .init( f_new, geo.n_ceff, none, 1, 1 );
    }
    return;
}

__host__ void fld_t::free( const f_free_t & f_free )
{
    bf.free( f_free );
    ec.free( f_free );
    ee.free( f_free );
    if( need_ni )
    {
        e_dif  .free( f_free );
        j_edge .free( f_free );
        e_diag .free( f_free );
        nod_w  .free( f_free );
        nod_p  .free( f_free );
        heat   .free( f_free );
        bf_prev.free( f_free );
    }
    if( need_ni_ee )
    {
        a_edge .free( f_free );
        eta_cc .free( f_free );
    }
    if( need_ni_imp )
        cg_x .free( f_free );
    if( need_ni_proj )
    {
        phi  .free( f_free );
        prhs .free( f_free );
    }
    return;
}

__host__ void fld_t::read ( const  f_read_t & f_r )
{
    bf.read ( f_r, prefix(  ) + "bf_" );
    //  The edge state of the implicit non-ideal leg does
    //  not
    //  follow from the fields: the leg's next right-hand
    //  side
    //  is M1 a, and a restart that rebuilt it from bf would
    //  start from another state.  It is stored beside them.
    //  A snapshot written before that has no entry for it,
    //  and
    //  the leg bridges one from bf then (
    //  driver_t::_bridge_in
    //  bridges an all-zero state only ).
    if( need_ni_ee )
        a_edge.read( f_r, prefix(  ) + "a_edge_" );
    return;
}

__host__ void fld_t::write( const f_write_t & f_w )
{
    bf.write( f_w, prefix(  ) + "bf_" );
    if( need_ni_ee )
        a_edge.write( f_w, prefix(  ) + "a_edge_" );
    return;
};

__host__ void fld_t::copy_to
( const f_cp_t & f_cp, fld_t & tgt ) const
{
    bf.cp_to( tgt.bf, f_cp );
    //  The edge state is part of the state the snapshot
    //  carries ( read / write above ):  the upload after a
    //  restart,  and the download before an output,  go
    //  through this copy.
    if( need_ni_ee )
        a_edge.cp_to( tgt.a_edge, f_cp );
    return;
}

};                              // namespace dynamics::mhd

