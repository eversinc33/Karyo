#pragma once

#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <cstdint>

namespace llvm {
class Function;
}  // namespace llvm

namespace karyo::passes {

uint32_t fold_overlay_constants_in_func(llvm::Function& F, Arch arch, const OverlayMap& overlay,
                                        bool trust_const = false, bool* out_cfg_changed = nullptr);

}  // namespace karyo::passes
