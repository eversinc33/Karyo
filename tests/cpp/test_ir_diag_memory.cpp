#include <gtest/gtest.h>

#include <karyo/intrinsics.hpp>
#include <karyo/ir_diagnostics.hpp>
#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Verifier.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {

using karyo::Arch;
using karyo::kTargetAS;
using karyo::MemoryMutability;
using karyo::OverlayMap;
using karyo::ir::GlobalMemoryCluster;
using karyo::ir::inspect_global_memory;

llvm::Value* make_target_ptr(llvm::IRBuilder<>& B, uint64_t va, unsigned int_bits = 64) {
  auto* i_ty = llvm::Type::getIntNTy(B.getContext(), int_bits);
  auto* p_ty = llvm::PointerType::get(B.getContext(), kTargetAS);
  return llvm::ConstantExpr::getIntToPtr(llvm::ConstantInt::get(i_ty, va), p_ty);
}

llvm::Function* create_void_fn(llvm::Module& mod, const char* name, llvm::ArrayRef<llvm::Type*> args = {}) {
  auto* fn_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(mod.getContext()), args, false);
  return llvm::Function::Create(fn_ty, llvm::Function::ExternalLinkage, name, mod);
}

const GlobalMemoryCluster* find_cluster(const std::vector<GlobalMemoryCluster>& clusters, uint64_t base_va) {
  for (const auto& c : clusters) {
    if (c.base_va == base_va) return &c;
  }
  return nullptr;
}

}  // namespace

TEST(IrDiagMemoryTest, EmptyModuleAndLocalAllocaIgnored) {
  llvm::LLVMContext ctx;
  llvm::Module mod("empty_diag", ctx);
  auto* fn = create_void_fn(mod, "f");
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);
  auto* i32 = llvm::Type::getInt32Ty(ctx);
  auto* local = B.CreateAlloca(i32);
  B.CreateStore(B.getInt32(7), local);
  (void)B.CreateLoad(i32, local);
  B.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  auto clusters = inspect_global_memory(mod, Arch::X86_64);
  EXPECT_TRUE(clusters.empty());
}

TEST(IrDiagMemoryTest, ReadonlyTableConstantAndUnmappedMultiOffset) {
  llvm::LLVMContext ctx;
  llvm::Module mod("ro_tables", ctx);
  auto* i32 = llvm::Type::getInt32Ty(ctx);
  auto* fn = create_void_fn(mod, "f");
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);

  constexpr uint64_t kConstTableVa = 0x140001000ULL;
  constexpr uint64_t kUnmappedTableVa = 0x140002000ULL;
  constexpr uint64_t kSingleMutableReadVa = 0x140003000ULL;

  (void)B.CreateLoad(i32, make_target_ptr(B, kConstTableVa));

  (void)B.CreateLoad(i32, make_target_ptr(B, kUnmappedTableVa));
  (void)B.CreateLoad(i32, make_target_ptr(B, kUnmappedTableVa + 4));

  (void)B.CreateLoad(i32, make_target_ptr(B, kSingleMutableReadVa));
  B.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  OverlayMap ov;
  ov.add_region(kConstTableVa, std::vector<uint8_t>(64, 0x11), MemoryMutability::Constant, ".rdata");
  ov.add_region(kSingleMutableReadVa, std::vector<uint8_t>(64, 0x22), MemoryMutability::Mutable, ".data");

  auto clusters = inspect_global_memory(mod, Arch::X86_64, &ov);
  ASSERT_EQ(clusters.size(), 3u);

  EXPECT_LT(clusters[0].base_va, clusters[1].base_va);
  EXPECT_LT(clusters[1].base_va, clusters[2].base_va);

  EXPECT_EQ(clusters[0].base_va, kConstTableVa);
  EXPECT_EQ(clusters[0].size_bytes, 4u);
  EXPECT_EQ(clusters[0].region_name, ".rdata");
  EXPECT_EQ(clusters[0].mutability, "constant");
  EXPECT_EQ(clusters[0].classification, "readonly_table");
  EXPECT_EQ(clusters[0].load_count, 1u);
  EXPECT_EQ(clusters[0].store_count, 0u);
  EXPECT_NE(clusters[0].suggestion.find("fold_luts"), std::string::npos);

  EXPECT_EQ(clusters[1].base_va, kUnmappedTableVa);
  EXPECT_EQ(clusters[1].mutability, "unmapped");
  EXPECT_EQ(clusters[1].distinct_offsets, 2u);
  EXPECT_EQ(clusters[1].classification, "readonly_table");
  EXPECT_NE(clusters[1].suggestion.find("overlay.mark_const("), std::string::npos);

  EXPECT_EQ(clusters[2].base_va, kSingleMutableReadVa);
  EXPECT_EQ(clusters[2].mutability, "mutable");
  EXPECT_EQ(clusters[2].classification, "shared_global");
}

TEST(IrDiagMemoryTest, AtomicLockCmpxchgAndZeroOnExit) {
  llvm::LLVMContext ctx;
  llvm::Module mod("atomic_lock", ctx);
  auto* i32 = llvm::Type::getInt32Ty(ctx);
  auto* fn = create_void_fn(mod, "f");
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);

  constexpr uint64_t kLockVa = 0x140005000ULL;
  auto* lock_ptr = make_target_ptr(B, kLockVa);
  B.CreateAtomicCmpXchg(lock_ptr, B.getInt32(0), B.getInt32(1), llvm::MaybeAlign(4),
                        llvm::AtomicOrdering::AcquireRelease, llvm::AtomicOrdering::Acquire);
  B.CreateStore(B.getInt32(0), lock_ptr);
  B.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  OverlayMap ov;
  ov.add_region(kLockVa, std::vector<uint8_t>(16, 0), MemoryMutability::Mutable, ".data");

  auto clusters = inspect_global_memory(mod, Arch::X86_64, &ov);
  ASSERT_EQ(clusters.size(), 1u);
  const auto& c = clusters[0];
  EXPECT_EQ(c.base_va, kLockVa);
  EXPECT_EQ(c.size_bytes, 4u);
  EXPECT_EQ(c.atomic_count, 1u);
  EXPECT_EQ(c.store_count, 1u);
  EXPECT_FALSE(c.written_before_read);
  EXPECT_TRUE(c.restored_or_zeroed_on_exit);
  EXPECT_EQ(c.classification, "atomic_lock");
  EXPECT_NE(c.suggestion.find("MemoryArena(\"arena\", base_va="), std::string::npos);
}

TEST(IrDiagMemoryTest, AtomicRmwXchgZeroSetsZeroedOnExit) {
  llvm::LLVMContext ctx;
  llvm::Module mod("atomic_rmw_lock", ctx);
  auto* i32 = llvm::Type::getInt32Ty(ctx);
  auto* fn = create_void_fn(mod, "f");
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);

  constexpr uint64_t kLockVa = 0x140005100ULL;
  auto* lock_ptr = make_target_ptr(B, kLockVa);
  B.CreateAtomicRMW(llvm::AtomicRMWInst::Xchg, lock_ptr, B.getInt32(1), llvm::MaybeAlign(4),
                    llvm::AtomicOrdering::AcquireRelease);
  B.CreateAtomicRMW(llvm::AtomicRMWInst::Xchg, lock_ptr, B.getInt32(0), llvm::MaybeAlign(4),
                    llvm::AtomicOrdering::Release);
  B.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  auto clusters = inspect_global_memory(mod, Arch::X86_64);
  ASSERT_EQ(clusters.size(), 1u);
  EXPECT_EQ(clusters[0].atomic_count, 2u);
  EXPECT_TRUE(clusters[0].restored_or_zeroed_on_exit);
  EXPECT_EQ(clusters[0].classification, "atomic_lock");
}

TEST(IrDiagMemoryTest, ArenaCandidateMultiOffsetVmContext) {
  llvm::LLVMContext ctx;
  llvm::Module mod("vm_ctx_arena", ctx);
  auto* i64 = llvm::Type::getInt64Ty(ctx);
  auto* fn = create_void_fn(mod, "vm_entry", {i64});
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);

  constexpr uint64_t kCtxVa = 0x140006000ULL;
  auto* arg = fn->getArg(0);

  B.CreateStore(arg, make_target_ptr(B, kCtxVa));
  B.CreateStore(B.getInt64(42), make_target_ptr(B, kCtxVa + 8));
  auto* v0 = B.CreateLoad(i64, make_target_ptr(B, kCtxVa));
  auto* v1 = B.CreateLoad(i64, make_target_ptr(B, kCtxVa + 16));
  B.CreateStore(B.CreateAdd(v0, v1), make_target_ptr(B, kCtxVa + 24));
  B.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  OverlayMap ov;
  ov.add_region(kCtxVa, std::vector<uint8_t>(0x100, 0), MemoryMutability::Mutable, ".data");

  auto clusters = inspect_global_memory(mod, Arch::X86_64, &ov);
  ASSERT_EQ(clusters.size(), 1u);
  const auto& c = clusters[0];
  EXPECT_EQ(c.base_va, kCtxVa);
  EXPECT_EQ(c.end_va, kCtxVa + 32);
  EXPECT_EQ(c.size_bytes, 32u);
  EXPECT_EQ(c.load_count, 2u);
  EXPECT_EQ(c.store_count, 3u);
  EXPECT_EQ(c.distinct_offsets, 4u);
  EXPECT_FALSE(c.escapes_to_call);
  EXPECT_FALSE(c.written_before_read);  // kCtxVa + 16 was loaded without prior write
  EXPECT_EQ(c.classification, "arena_candidate");
  EXPECT_NE(c.suggestion.find("MemoryArena(\"arena\", base_va="), std::string::npos);
}

TEST(IrDiagMemoryTest, SharedGlobalEscapingToExternalCallVsIntrinsics) {
  llvm::LLVMContext ctx;
  llvm::Module mod("escapes", ctx);
  auto* i64 = llvm::Type::getInt64Ty(ctx);
  auto* p1 = llvm::PointerType::get(ctx, kTargetAS);
  auto* ext_ptr = create_void_fn(mod, "ext_ptr", {p1});
  auto* ext_int = create_void_fn(mod, "ext_int", {i64});
  auto* fn = create_void_fn(mod, "f", {i64});
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);

  constexpr uint64_t kEscPtrVa = 0x140007000ULL;
  constexpr uint64_t kEscIntVa = 0x140008000ULL;
  constexpr uint64_t kIntrinsicOnlyVa = 0x140009000ULL;

  // Escapes via inttoptr pointer argument inside cluster range.
  B.CreateStore(fn->getArg(0), make_target_ptr(B, kEscPtrVa));
  B.CreateStore(B.getInt64(1), make_target_ptr(B, kEscPtrVa + 8));
  B.CreateCall(ext_ptr, {make_target_ptr(B, kEscPtrVa + 8)});

  // Escapes via integer VA argument.
  B.CreateStore(fn->getArg(0), make_target_ptr(B, kEscIntVa));
  B.CreateStore(B.getInt64(2), make_target_ptr(B, kEscIntVa + 8));
  B.CreateCall(ext_int, {B.getInt64(kEscIntVa)});

  // Passed only to a Karyo intrinsic: must NOT count as escaping.
  B.CreateStore(fn->getArg(0), make_target_ptr(B, kIntrinsicOnlyVa));
  B.CreateStore(B.getInt64(3), make_target_ptr(B, kIntrinsicOnlyVa + 8));
  auto jump_ind = karyo::intrinsics::get_or_insert_jump_indirect(mod, 64);
  B.CreateCall(jump_ind, {B.getInt64(kIntrinsicOnlyVa), B.getInt64(0), B.getInt64(0)});

  B.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  auto clusters = inspect_global_memory(mod, Arch::X86_64);
  ASSERT_EQ(clusters.size(), 3u);

  const auto* c_ptr = find_cluster(clusters, kEscPtrVa);
  ASSERT_NE(c_ptr, nullptr);
  EXPECT_TRUE(c_ptr->escapes_to_call);
  EXPECT_EQ(c_ptr->classification, "shared_global");

  const auto* c_int = find_cluster(clusters, kEscIntVa);
  ASSERT_NE(c_int, nullptr);
  EXPECT_TRUE(c_int->escapes_to_call);
  EXPECT_EQ(c_int->classification, "shared_global");

  const auto* c_intr = find_cluster(clusters, kIntrinsicOnlyVa);
  ASSERT_NE(c_intr, nullptr);
  EXPECT_FALSE(c_intr->escapes_to_call);
  EXPECT_EQ(c_intr->classification, "arena_candidate");
}

TEST(IrDiagMemoryTest, ClusterGapAndMutabilityBoundaryDoNotMerge) {
  llvm::LLVMContext ctx;
  llvm::Module mod("gap_and_mut", ctx);
  auto* i32 = llvm::Type::getInt32Ty(ctx);
  auto* fn = create_void_fn(mod, "f");
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);

  constexpr uint64_t kRdataVa = 0x140010000ULL;
  constexpr uint64_t kDataNearVa = 0x140010008ULL;   // within 64B gap, but different mutability/region
  constexpr uint64_t kDataMergeVa = 0x140010030ULL;  // within 64B gap of kDataNearVa, same region
  constexpr uint64_t kDataFarVa = 0x140010200ULL;    // beyond 64B gap

  (void)B.CreateLoad(i32, make_target_ptr(B, kRdataVa));
  B.CreateStore(B.getInt32(1), make_target_ptr(B, kDataNearVa));
  B.CreateStore(B.getInt32(2), make_target_ptr(B, kDataMergeVa));
  B.CreateStore(B.getInt32(3), make_target_ptr(B, kDataFarVa));
  B.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  OverlayMap ov;
  ov.add_region(kRdataVa, std::vector<uint8_t>(8, 0xAA), MemoryMutability::Constant, ".rdata");
  ov.add_region(kDataNearVa, std::vector<uint8_t>(0x400, 0), MemoryMutability::Mutable, ".data");

  auto clusters = inspect_global_memory(mod, Arch::X86_64, &ov, /*cluster_gap_bytes=*/64);
  ASSERT_EQ(clusters.size(), 3u);

  EXPECT_EQ(clusters[0].base_va, kRdataVa);
  EXPECT_EQ(clusters[0].mutability, "constant");
  EXPECT_EQ(clusters[0].region_name, ".rdata");
  EXPECT_EQ(clusters[0].classification, "readonly_table");

  EXPECT_EQ(clusters[1].base_va, kDataNearVa);
  EXPECT_EQ(clusters[1].end_va, kDataMergeVa + 4);
  EXPECT_EQ(clusters[1].mutability, "mutable");
  EXPECT_EQ(clusters[1].region_name, ".data");
  EXPECT_EQ(clusters[1].distinct_offsets, 2u);
  EXPECT_EQ(clusters[1].classification, "arena_candidate");

  EXPECT_EQ(clusters[2].base_va, kDataFarVa);
  EXPECT_EQ(clusters[2].distinct_offsets, 1u);
  EXPECT_EQ(clusters[2].classification, "shared_global");
}

TEST(IrDiagMemoryTest, DynamicBaseOffsetAddDisjointOrAndGep) {
  llvm::LLVMContext ctx;
  llvm::Module mod("dynamic_offsets", ctx);
  auto* i8 = llvm::Type::getInt8Ty(ctx);
  auto* i32 = llvm::Type::getInt32Ty(ctx);
  auto* i64 = llvm::Type::getInt64Ty(ctx);
  auto* p1 = llvm::PointerType::get(ctx, kTargetAS);
  auto* fn = create_void_fn(mod, "f", {i64});
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);

  constexpr uint64_t kAddBaseVa = 0x140020000ULL;
  constexpr uint64_t kOrBaseVa = 0x140030000ULL;
  constexpr uint64_t kGepBaseVa = 0x140040000ULL;
  constexpr uint64_t kUnboundedBaseVa = 0x140050000ULL;

  auto* idx = fn->getArg(0);

  // add with bounded mask [0, 31]
  auto* off_add = B.CreateAnd(idx, B.getInt64(0x1f));
  auto* p_add = B.CreateIntToPtr(B.CreateAdd(B.getInt64(kAddBaseVa), off_add), p1);
  (void)B.CreateLoad(i8, p_add);

  // disjoint or with bounded mask [0, 15]
  auto* off_or = B.CreateAnd(idx, B.getInt64(0x0f));
  auto* or_inst = llvm::BinaryOperator::CreateDisjointOr(B.getInt64(kOrBaseVa), off_or, "or_addr", bb);
  auto* p_or = B.CreateIntToPtr(or_inst, p1);
  (void)B.CreateLoad(i32, p_or);

  // GEPOperator with element size 4 and bounded index [0, 7]
  auto* off_gep = B.CreateAnd(idx, B.getInt64(0x07));
  auto* p_gep = B.CreateGEP(i32, make_target_ptr(B, kGepBaseVa), off_gep);
  B.CreateStore(B.getInt32(99), p_gep);

  // Unbounded dynamic offset falls back to [base, base + access_bytes) with has_dynamic_offset = true
  auto* p_unb = B.CreateIntToPtr(B.CreateAdd(idx, B.getInt64(kUnboundedBaseVa)), p1);
  (void)B.CreateLoad(i32, p_unb);

  B.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  auto clusters = inspect_global_memory(mod, Arch::X86_64);
  ASSERT_EQ(clusters.size(), 4u);

  EXPECT_EQ(clusters[0].base_va, kAddBaseVa);
  EXPECT_EQ(clusters[0].end_va, kAddBaseVa + 32);
  EXPECT_TRUE(clusters[0].has_dynamic_offset);
  EXPECT_EQ(clusters[0].distinct_offsets, 0u);

  EXPECT_EQ(clusters[1].base_va, kOrBaseVa);
  EXPECT_EQ(clusters[1].end_va, kOrBaseVa + 16 + 3);
  EXPECT_TRUE(clusters[1].has_dynamic_offset);

  EXPECT_EQ(clusters[2].base_va, kGepBaseVa);
  EXPECT_EQ(clusters[2].end_va, kGepBaseVa + 7 * 4 + 4);
  EXPECT_TRUE(clusters[2].has_dynamic_offset);

  EXPECT_EQ(clusters[3].base_va, kUnboundedBaseVa);
  EXPECT_EQ(clusters[3].size_bytes, 4u);
  EXPECT_TRUE(clusters[3].has_dynamic_offset);
}

TEST(IrDiagMemoryTest, X86MasksAddressesTo32Bits) {
  llvm::LLVMContext ctx;
  llvm::Module mod("x86_mask", ctx);
  auto* i32 = llvm::Type::getInt32Ty(ctx);
  auto* i64 = llvm::Type::getInt64Ty(ctx);
  auto* p1 = llvm::PointerType::get(ctx, kTargetAS);
  auto* ext = create_void_fn(mod, "ext", {i64});
  auto* fn = create_void_fn(mod, "f", {i64});
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);

  constexpr uint64_t kRawVa = 0x0000000100401000ULL;
  constexpr uint64_t kMaskedVa = 0x00401000ULL;
  constexpr uint64_t kRawDynBase = 0x0000000200402000ULL;
  constexpr uint64_t kMaskedDynBase = 0x00402000ULL;

  B.CreateStore(B.getInt32(5), make_target_ptr(B, kRawVa));
  B.CreateCall(ext, {B.getInt64(0x0000000300401000ULL)});

  auto* off = B.CreateAnd(fn->getArg(0), B.getInt64(0x0f));
  auto* p_dyn = B.CreateIntToPtr(B.CreateAdd(B.getInt64(kRawDynBase), off), p1);
  (void)B.CreateLoad(i32, p_dyn);
  B.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  OverlayMap ov;
  ov.add_region(kMaskedVa, std::vector<uint8_t>(16, 0), MemoryMutability::Mutable, ".data");
  ov.add_region(kMaskedDynBase, std::vector<uint8_t>(32, 0), MemoryMutability::Constant, ".rdata");

  auto clusters = inspect_global_memory(mod, Arch::X86, &ov);
  ASSERT_EQ(clusters.size(), 2u);

  EXPECT_EQ(clusters[0].base_va, kMaskedVa);
  EXPECT_EQ(clusters[0].mutability, "mutable");
  EXPECT_TRUE(clusters[0].escapes_to_call);
  EXPECT_EQ(clusters[0].classification, "shared_global");

  EXPECT_EQ(clusters[1].base_va, kMaskedDynBase);
  EXPECT_EQ(clusters[1].mutability, "constant");
  EXPECT_TRUE(clusters[1].has_dynamic_offset);
  EXPECT_EQ(clusters[1].classification, "readonly_table");
}

TEST(IrDiagMemoryTest, LifetimeSignalsDiamondWrittenBeforeReadAndMemIntrinsic) {
  llvm::LLVMContext ctx;
  llvm::Module mod("lifetime_signals", ctx);
  auto* i1 = llvm::Type::getInt1Ty(ctx);
  auto* i32 = llvm::Type::getInt32Ty(ctx);
  auto* fn = create_void_fn(mod, "f", {i1});

  auto* entry = llvm::BasicBlock::Create(ctx, "entry", fn);
  auto* then_bb = llvm::BasicBlock::Create(ctx, "then", fn);
  auto* else_bb = llvm::BasicBlock::Create(ctx, "else", fn);
  auto* merge_bb = llvm::BasicBlock::Create(ctx, "merge", fn);

  constexpr uint64_t kGoodScratchVa = 0x140060000ULL;
  constexpr uint64_t kPartialInitVa = 0x140061000ULL;

  {
    llvm::IRBuilder<> B(entry);
    B.CreateCondBr(fn->getArg(0), then_bb, else_bb);
  }
  {
    llvm::IRBuilder<> B(then_bb);
    B.CreateStore(B.getInt32(10), make_target_ptr(B, kGoodScratchVa));
    B.CreateStore(B.getInt32(20), make_target_ptr(B, kPartialInitVa));
    B.CreateBr(merge_bb);
  }
  {
    llvm::IRBuilder<> B(else_bb);
    B.CreateStore(B.getInt32(30), make_target_ptr(B, kGoodScratchVa));
    B.CreateBr(merge_bb);
  }
  {
    llvm::IRBuilder<> B(merge_bb);
    (void)B.CreateLoad(i32, make_target_ptr(B, kGoodScratchVa));
    (void)B.CreateLoad(i32, make_target_ptr(B, kPartialInitVa));
    B.CreateMemSet(make_target_ptr(B, kGoodScratchVa), B.getInt8(0), B.getInt64(4), llvm::MaybeAlign(4));
    B.CreateRetVoid();
  }
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  auto clusters = inspect_global_memory(mod, Arch::X86_64);
  ASSERT_EQ(clusters.size(), 2u);

  EXPECT_EQ(clusters[0].base_va, kGoodScratchVa);
  EXPECT_TRUE(clusters[0].written_before_read);
  EXPECT_TRUE(clusters[0].restored_or_zeroed_on_exit);
  EXPECT_EQ(clusters[0].classification, "arena_candidate");

  EXPECT_EQ(clusters[1].base_va, kPartialInitVa);
  EXPECT_FALSE(clusters[1].written_before_read);
  EXPECT_FALSE(clusters[1].restored_or_zeroed_on_exit);
  EXPECT_EQ(clusters[1].classification, "shared_global");
}

TEST(IrDiagMemoryTest, IntraClusterMemcpyKeepsBothLoadAndStore) {
  llvm::LLVMContext ctx;
  llvm::Module mod("intracluster_memcpy", ctx);
  auto* i64 = llvm::Type::getInt64Ty(ctx);
  auto* fn = create_void_fn(mod, "f", {i64});
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);

  constexpr uint64_t kUninitSrcVa = 0x140070000ULL;
  constexpr uint64_t kInitSrcVa = 0x140071000ULL;

  // Source [0, 8) is NOT initialized before intra-cluster memcpy to [8, 16), and dest [8, 16) is not zeroed.
  B.CreateMemCpy(make_target_ptr(B, kUninitSrcVa + 8), llvm::MaybeAlign(8), make_target_ptr(B, kUninitSrcVa),
                 llvm::MaybeAlign(8), B.getInt64(8));

  // Source [0, 8) IS initialized before intra-cluster memcpy to [8, 16); zeroing both clears exit dirty state.
  B.CreateStore(fn->getArg(0), make_target_ptr(B, kInitSrcVa));
  B.CreateMemCpy(make_target_ptr(B, kInitSrcVa + 8), llvm::MaybeAlign(8), make_target_ptr(B, kInitSrcVa),
                 llvm::MaybeAlign(8), B.getInt64(8));
  B.CreateMemSet(make_target_ptr(B, kInitSrcVa), B.getInt8(0), B.getInt64(16), llvm::MaybeAlign(8));
  B.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  auto clusters = inspect_global_memory(mod, Arch::X86_64);
  ASSERT_EQ(clusters.size(), 2u);

  EXPECT_EQ(clusters[0].base_va, kUninitSrcVa);
  EXPECT_EQ(clusters[0].load_count, 1u);
  EXPECT_EQ(clusters[0].store_count, 1u);
  EXPECT_FALSE(clusters[0].written_before_read);
  EXPECT_FALSE(clusters[0].restored_or_zeroed_on_exit);

  EXPECT_EQ(clusters[1].base_va, kInitSrcVa);
  EXPECT_EQ(clusters[1].load_count, 1u);
  EXPECT_EQ(clusters[1].store_count, 3u);
  EXPECT_TRUE(clusters[1].written_before_read);
  EXPECT_TRUE(clusters[1].restored_or_zeroed_on_exit);
}

TEST(IrDiagMemoryTest, PartialAndDynamicZeroingAreNotCleanOnExit) {
  llvm::LLVMContext ctx;
  llvm::Module mod("partial_zero", ctx);
  auto* i64 = llvm::Type::getInt64Ty(ctx);
  auto* fn = create_void_fn(mod, "f", {i64});
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);

  constexpr uint64_t kDiffOffsetVa = 0x140080000ULL;
  constexpr uint64_t kNarrowZeroVa = 0x140081000ULL;
  constexpr uint64_t kDynLenZeroVa = 0x140082000ULL;
  constexpr uint64_t kDynNonZeroVa = 0x140083000ULL;
  auto* p1 = llvm::PointerType::get(ctx, kTargetAS);
  auto* arg = fn->getArg(0);

  // Writes non-zero at +0 and zero at +8: [+0, +8) remains dirty.
  B.CreateStore(arg, make_target_ptr(B, kDiffOffsetVa));
  B.CreateStore(B.getInt64(0), make_target_ptr(B, kDiffOffsetVa + 8));

  // Writes 8-byte non-zero at +0 and 1-byte zero at +0: [+1, +8) remains dirty.
  B.CreateStore(arg, make_target_ptr(B, kNarrowZeroVa));
  B.CreateStore(B.getInt8(0), make_target_ptr(B, kNarrowZeroVa));

  // Writes 8-byte non-zero at +0 and dynamic-length memset(..., 0, %arg): length could be 0.
  B.CreateStore(arg, make_target_ptr(B, kDynLenZeroVa));
  B.CreateMemSet(make_target_ptr(B, kDynLenZeroVa), B.getInt8(0), arg, llvm::MaybeAlign(1));

  // Dynamic-offset non-zero write followed by constant zero at base: cannot prove clean.
  auto* off = B.CreateAnd(arg, B.getInt64(0x0f));
  auto* dyn_ptr = B.CreateIntToPtr(B.CreateAdd(B.getInt64(kDynNonZeroVa), off), p1);
  B.CreateStore(arg, dyn_ptr);
  B.CreateStore(B.getInt64(0), make_target_ptr(B, kDynNonZeroVa));

  B.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  auto clusters = inspect_global_memory(mod, Arch::X86_64);
  ASSERT_EQ(clusters.size(), 4u);

  for (const auto& c : clusters) {
    EXPECT_FALSE(c.restored_or_zeroed_on_exit) << "base_va=0x" << std::hex << c.base_va;
  }
}

TEST(IrDiagMemoryTest, DynamicPointerEscapeViaCallAndInvoke) {
  llvm::LLVMContext ctx;
  llvm::Module mod("dyn_escapes", ctx);
  auto* i64 = llvm::Type::getInt64Ty(ctx);
  auto* i8 = llvm::Type::getInt8Ty(ctx);
  auto* p1 = llvm::PointerType::get(ctx, kTargetAS);
  auto* ext_ptr = create_void_fn(mod, "ext_ptr", {p1});
  auto* pers_fn = llvm::Function::Create(llvm::FunctionType::get(llvm::Type::getInt32Ty(ctx), true),
                                         llvm::Function::ExternalLinkage, "personality", mod);
  auto* fn = create_void_fn(mod, "f", {i64});
  fn->setPersonalityFn(pers_fn);

  auto* entry = llvm::BasicBlock::Create(ctx, "entry", fn);
  auto* cont = llvm::BasicBlock::Create(ctx, "cont", fn);
  auto* lpad = llvm::BasicBlock::Create(ctx, "lpad", fn);

  constexpr uint64_t kGepEscapeVa = 0x140090000ULL;
  constexpr uint64_t kAddEscapeVa = 0x140091000ULL;

  {
    llvm::IRBuilder<> B(entry);
    auto* idx = fn->getArg(0);

    // Dynamic GEP passed to regular call.
    B.CreateStore(idx, make_target_ptr(B, kGepEscapeVa));
    B.CreateStore(B.getInt64(1), make_target_ptr(B, kGepEscapeVa + 8));
    auto* gep_arg = B.CreateGEP(i8, make_target_ptr(B, kGepEscapeVa), idx);
    B.CreateCall(ext_ptr, {gep_arg});

    // Dynamic add+inttoptr passed to invoke.
    B.CreateStore(idx, make_target_ptr(B, kAddEscapeVa));
    B.CreateStore(B.getInt64(2), make_target_ptr(B, kAddEscapeVa + 8));
    auto* add_arg = B.CreateIntToPtr(B.CreateAdd(B.getInt64(kAddEscapeVa), idx), p1);
    B.CreateInvoke(ext_ptr, cont, lpad, {add_arg});
  }
  {
    llvm::IRBuilder<> B(cont);
    B.CreateRetVoid();
  }
  {
    llvm::IRBuilder<> B(lpad);
    auto* lp_ty = llvm::StructType::get(ctx, {llvm::PointerType::getUnqual(ctx), llvm::Type::getInt32Ty(ctx)});
    auto* lp = B.CreateLandingPad(lp_ty, 0);
    lp->setCleanup(true);
    B.CreateResume(lp);
  }
  ASSERT_FALSE(llvm::verifyModule(mod, &llvm::errs()));

  auto clusters = inspect_global_memory(mod, Arch::X86_64);
  ASSERT_EQ(clusters.size(), 2u);

  EXPECT_EQ(clusters[0].base_va, kGepEscapeVa);
  EXPECT_TRUE(clusters[0].escapes_to_call);
  EXPECT_EQ(clusters[0].classification, "shared_global");

  EXPECT_EQ(clusters[1].base_va, kAddEscapeVa);
  EXPECT_TRUE(clusters[1].escapes_to_call);
  EXPECT_EQ(clusters[1].classification, "shared_global");
}
