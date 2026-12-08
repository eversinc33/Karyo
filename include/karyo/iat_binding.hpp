#pragma once

#include <karyo/pe_image.hpp>
#include <karyo/types.hpp>

#include <unordered_map>

namespace llvm {
class DataLayout;
class LoadInst;
class Value;
}  // namespace llvm

namespace karyo {

struct ResolvedIATTarget {
  const IATImportBinding* binding = nullptr;
  const llvm::LoadInst* load_inst = nullptr;
};

/// Populates synthetic-VA and IAT-slot-VA import binding maps from a PE image's import table.
void populate_iat_bindings(const PEImage& img, std::unordered_map<VA, IATImportBinding>& synth_imports,
                           std::unordered_map<VA, IATImportBinding>& iat_imports);

/// Populates `opts.synth_imports` and `opts.iat_imports` from a PE image's import table.
void populate_iat_bindings(const PEImage& img, LiftOptions& opts);

/// Resolves an LLVM IR call target to a PE IAT import binding when it is either:
/// - a constant synthetic import VA present in `synth_imports`, or
/// - an `addrspace(1)` pointer-width load from a constant IAT slot VA in `iat_imports`.
ResolvedIATTarget resolve_iat_load_target(const llvm::Value* v, const llvm::DataLayout& dl, Arch arch,
                                          const std::unordered_map<VA, IATImportBinding>& iat_imports,
                                          const std::unordered_map<VA, IATImportBinding>& synth_imports);

}  // namespace karyo
