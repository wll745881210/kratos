#pragma once

#include <vector>

#include "edge_mg_cplx.h"
#include "edge_mg_csr.h"
#include "edge_mg_data.h"

//  From per-cell blocks to the block operator: one assembly
//  pass builds M1, K and A = M1 + dt K sharing their
//  sparsity.
//  The numbering is the caller's ( drop_t ): compact,
//  identity,
//  or raw;  the right-hand side must follow the same rule.

namespace mhd_ee::ni::edge_mg
{
using type::float_t;


};  // namespace edge_mg
