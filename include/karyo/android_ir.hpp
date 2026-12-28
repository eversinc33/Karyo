#pragma once

#include <karyo/llvm_lifter.hpp>

namespace karyo::android {

/// Input CFG and diagnostics retain the original terminator provenance. The simplified
/// module is independent of the Windows image, calling convention and code generator.
struct ProjectionReport {
  std::string triple;
  IRMetrics before;
  IRMetrics after;
  std::vector<IRBasicBlockInfo> blocks;
  std::vector<DispatcherInfo> dispatcher_candidates;
  std::string llvm_ir;
};

/// Analyze one bounded ARM integer projection. Never load or execute the input.
ProjectionReport analyze_projection(const std::string& llvm_ir);

/// Emit a relocatable ELF object for a verified ARM integer projection. Never executes the input.
std::vector<uint8_t> emit_object(const std::string& llvm_ir);

}  // namespace karyo::android
