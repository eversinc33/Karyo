#pragma once

#include <karyo/pe_image.hpp>
#include <karyo/types.hpp>

#include <unordered_map>

namespace karyo {

/// Populates synthetic-VA and IAT-slot-VA import binding maps from a PE image's import table.
void populate_iat_bindings(const PEImage& img, std::unordered_map<VA, IATImportBinding>& synth_imports,
                           std::unordered_map<VA, IATImportBinding>& iat_imports);

/// Populates `opts.synth_imports` and `opts.iat_imports` from a PE image's import table.
void populate_iat_bindings(const PEImage& img, LiftOptions& opts);

}  // namespace karyo
