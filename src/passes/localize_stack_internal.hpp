#pragma once

#include <llvm/ADT/APInt.h>

#include <cstdint>
#include <optional>

namespace llvm {
class AllocaInst;
class DataLayout;
class GEPOperator;
class Value;
}  // namespace llvm

namespace karyo::passes::localize_stack_detail {

uint64_t get_alloca_byte_size(const llvm::AllocaInst* ai, const llvm::DataLayout& dl);
std::optional<llvm::APInt> extract_const_gep_offset(const llvm::GEPOperator* gep, const llvm::DataLayout& dl,
                                                    unsigned idx_bits);
std::optional<llvm::APInt> resolve_const_offset_from_alloca(llvm::Value* v, llvm::AllocaInst* frame_alloca,
                                                            const llvm::DataLayout& dl, unsigned ptr_bits,
                                                            unsigned depth = 8);

}  // namespace karyo::passes::localize_stack_detail
