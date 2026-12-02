// Inkling lookahead: only repeat-visited layers are worth predicting from their last CPU route.
#pragma once

#include "models/inkling2/pack.hpp"

#include <cstddef>

namespace basalt::models::inkling2 {

inline int next_spill_warm_layer(const Geometry& g, size_t visit) {
    if (g.loop_passes <= 1 || visit + 1 >= g.visits.size()) return -1;
    const int layer = g.visits[visit + 1].layer;
    return g.looped(layer) ? layer : -1;
}

}  // namespace basalt::models::inkling2
