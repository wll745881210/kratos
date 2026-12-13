#include "block_data.h"

namespace dynamics::mhd
{

__host__ void block_data_t::setup( const f_new_t & f_n )
{
    fld.setup( f_n, geo );
    super_t::setup( f_n );
    return;
};

__host__ void block_data_t::free( const f_free_t & f_f )
{
    super_t::free( f_f );
    return fld.free( f_f );
};

__host__ void block_data_t::copy_input
( const f_cp_t & f_cp, mesh::block::base_data_t & tgt )
{
    super_t::copy_input( f_cp, tgt );
    return fld.copy_to
        ( f_cp, static_cast< block_data_t & >( tgt ).fld );
};

__host__ void block_data_t::copy_output
( const f_cp_t & f_cp, mesh::block::base_data_t & tgt )
{
    return copy_input( f_cp, tgt );
};

__host__ void block_data_t::read( const f_read_t & f_r )
{
    super_t::read( f_r );
    return fld.read( f_r );
};

__host__ void block_data_t::write( const f_write_t & f_w )
{
    super_t::write( f_w );
    return fld.write( f_w );
};

};                              // namespace dynamics::mhd
