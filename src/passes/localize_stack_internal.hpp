#pragma once

#include <llvm/ADT/APInt.h>
#include <llvm/Support/Alignment.h>

#include <cstdint>
#include <optional>

namespace llvm {
class AllocaInst;
class AtomicRMWInst;
class DataLayout;
class Function;
class GEPOperator;
class LoadInst;
class Value;
}  // namespace llvm

namespace karyo::passes::localize_stack_detail {

uint64_t get_alloca_byte_size(const llvm::AllocaInst* ai, const llvm::DataLayout& dl);
std::optional<llvm::APInt> extract_const_gep_offset(const llvm::GEPOperator* gep, const llvm::DataLayout& dl,
                                                    unsigned idx_bits);
std::optional<llvm::APInt> resolve_const_offset_from_alloca(llvm::Value* v, llvm::AllocaInst* frame_alloca,
                                                            const llvm::DataLayout& dl, unsigned ptr_bits,
                                                            unsigned depth = 8);

/// Returns true iff `rmw` is a non-volatile integer `atomicrmw` whose op lowers cleanly to load + store.
bool can_lower_atomic_rmw_to_load_store(const llvm::AtomicRMWInst* rmw);

/// Lowers `rmw` targeting `dst_ptr` into a non-atomic load + optional integer binop + store,
/// replacing uses of `rmw` with the loaded old value (caller erases `rmw`).
llvm::LoadInst* lower_atomic_rmw_to_load_store(llvm::AtomicRMWInst* rmw, llvm::Value* dst_ptr, llvm::Align align);

/// Lowers non-volatile integer `atomicrmw` instructions targeting static `addrspace(0)` alloca `ai`
/// into plain load + store when either `force_thread_private` is true, or `ai` is provably unescaped
/// and `F` contains no other atomic/volatile/fence synchronization operations.
uint32_t lower_private_alloca_atomic_rmws(llvm::Function& F, llvm::AllocaInst* ai, bool force_thread_private);

}  // namespace karyo::passes::localize_stack_detail
