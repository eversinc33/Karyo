#pragma once

#include "eval_walk.hpp"

#include <karyo/llvm_lifter.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

namespace llvm {
class Module;
}  // namespace llvm

namespace karyo::concolic {

/// Outputs produced by single-pass direct-SSA lifting of an explored `EvalWalk`.
struct EvalLiftResult {
  std::unique_ptr<LiftedModule> module;
  std::unordered_map<uint64_t, std::string> site_id_to_bname;
  std::unordered_map<uint64_t, std::string> site_id_to_ssa;
  std::unordered_map<uint64_t, std::string> site_id_to_preview;
  std::unordered_map<uint32_t, std::string> node_id_to_bname;
};

/// Single-pass dominator-order direct-SSA lifter from `EvalWalk` to an LLVM `LiftedModule`.
/// Emits zero `%karyo_regs` allocas, materializes `%karyo_cstack` lazily only when stack memory
/// is read or escaped, lowers every `WalkMerge` directly as an LLVM `PHINode` (with automatic
/// edge splitting for multi-edge PHIs and guarded `kImageLoad` edges), and optionally attaches
/// `"karyo.ret"` / `"karyo.rsp"` / `"karyo.regs"` operand bundles on open transfer sites for
/// post-opt sentinel folding and constant state recovery during refinement / `resume()`.
EvalLiftResult lift_eval_walk(const EvalWalk& walk, const std::string& func_name, bool attach_site_bundles = true);

/// Strips internal `"karyo.ret"`, `"karyo.rsp"`, and `"karyo.regs"` operand bundles from all call
/// instructions in `mod`. Returns true if at least one bundle was stripped.
bool strip_internal_site_bundles(llvm::Module& mod);

}  // namespace karyo::concolic
