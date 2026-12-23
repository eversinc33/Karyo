#include <gtest/gtest.h>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_diagnostics.hpp>
#include <karyo/overlay.hpp>

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/SourceMgr.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace karyo;
using namespace karyo::ir;

std::unique_ptr<llvm::Module> parse_ir(llvm::LLVMContext& ctx, const std::string& ir) {
  llvm::SMDiagnostic err;
  auto mod = llvm::parseAssemblyString(ir, err, ctx);
  if (!mod) {
    ADD_FAILURE() << "Failed to parse LLVM IR: " << err.getMessage().str() << "\n" << ir;
  }
  return mod;
}

const ResidualLoadGroup* find_group(const ResidualLoadReport& report, const std::string& reason) {
  for (const auto& g : report.groups) {
    if (g.reason == reason) return &g;
  }
  return nullptr;
}

bool contains_blocker(const ResidualLoadGroup& g, const std::string& needle) {
  return std::any_of(g.blockers.begin(), g.blockers.end(),
                     [&](const std::string& b) { return b.find(needle) != std::string::npos; });
}

TEST(IrDiagLoadsTest, EmptyAndLocalOnlyIgnored) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
    declare i64 @external_decl(i64)
    define i64 @local_only(i64 %x) {
    entry:
      %slot = alloca i64, align 8
      store i64 %x, ptr %slot, align 8
      %v = load i64, ptr %slot, align 8
      ret i64 %v
    }
  )");
  ASSERT_NE(mod, nullptr);
  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86_64);
  EXPECT_EQ(rep.total_target_loads, 0u);
  EXPECT_TRUE(rep.groups.empty());
}

TEST(IrDiagLoadsTest, VolatileAndAtomicClassifiedFirst) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
    define i32 @f(ptr addrspace(1) %p) {
    entry:
      %v = load volatile i32, ptr addrspace(1) %p, align 4, !karyo.va !0
      %a = load atomic i32, ptr addrspace(1) inttoptr (i64 5369200640 to ptr addrspace(1)) acquire, align 4, !karyo.va !1
      %s = add i32 %v, %a
      ret i32 %s
    }
    !0 = !{i64 5368713216}
    !1 = !{i64 5368713224}
  )");
  ASSERT_NE(mod, nullptr);
  OverlayMap overlay;
  overlay.add_region(0x140078000ULL, std::vector<uint8_t>(16, 0), MemoryMutability::Constant, ".rdata");
  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86_64, &overlay);
  EXPECT_EQ(rep.total_target_loads, 2u);
  ASSERT_EQ(rep.groups.size(), 1u);
  const auto* g = find_group(rep, "volatile_or_atomic");
  ASSERT_NE(g, nullptr);
  EXPECT_EQ(g->count, 2u);
  EXPECT_FALSE(g->suggestion.empty());
  EXPECT_EQ(g->examples[0].insn_va, 0x140001000ULL);
  EXPECT_EQ(g->examples[1].insn_va, 0x140001008ULL);
}

TEST(IrDiagLoadsTest, PhiPtrAndFreezePhiDetected) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
    define i8 @gvn_hoisted(i1 %cond, i64 %i) {
    entry:
      br i1 %cond, label %left, label %right
    left:
      %p0 = getelementptr i8, ptr addrspace(1) inttoptr (i64 5369200640 to ptr addrspace(1)), i64 %i
      br label %merge
    right:
      %p1 = getelementptr i8, ptr addrspace(1) inttoptr (i64 5369204736 to ptr addrspace(1)), i64 %i
      br label %merge
    merge:
      %phi = phi ptr addrspace(1) [ %p0, %left ], [ %p1, %right ]
      %fr = freeze ptr addrspace(1) %phi
      %a = load i8, ptr addrspace(1) %phi, align 1
      %b = load i8, ptr addrspace(1) %fr, align 1
      %r = xor i8 %a, %b
      ret i8 %r
    }
  )");
  ASSERT_NE(mod, nullptr);
  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86_64);
  EXPECT_EQ(rep.total_target_loads, 2u);
  const auto* g = find_group(rep, "phi_ptr");
  ASSERT_NE(g, nullptr);
  EXPECT_EQ(g->count, 2u);
  EXPECT_NE(g->suggestion.find("fold_luts_before_gvn"), std::string::npos);
}

TEST(IrDiagLoadsTest, NonConstOverlayConstAndDynamicAndStraddling) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
    define i64 @f(i8 %idx) {
    entry:
      %v1 = load i32, ptr addrspace(1) inttoptr (i64 5369266176 to ptr addrspace(1)), align 4
      %z = zext i8 %idx to i64
      %p2 = add i64 %z, 5369266176
      %ptr2 = inttoptr i64 %p2 to ptr addrspace(1)
      %v2 = load i8, ptr addrspace(1) %ptr2, align 1
      %v3 = load i64, ptr addrspace(1) inttoptr (i64 5369266172 to ptr addrspace(1)), align 4
      %e1 = zext i32 %v1 to i64
      %e2 = zext i8 %v2 to i64
      %s = add i64 %e1, %e2
      %s2 = add i64 %s, %v3
      ret i64 %s2
    }
  )");
  ASSERT_NE(mod, nullptr);
  OverlayMap overlay;
  overlay.add_region(0x140087FF8ULL, std::vector<uint8_t>(8, 0), MemoryMutability::Constant, ".rdata");
  overlay.add_region(0x140088000ULL, std::vector<uint8_t>(256, 0), MemoryMutability::Mutable, ".data");

  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86_64, &overlay);
  EXPECT_EQ(rep.total_target_loads, 3u);
  const auto* g = find_group(rep, "non_const_overlay");
  ASSERT_NE(g, nullptr);
  EXPECT_EQ(g->count, 3u);
  EXPECT_TRUE(contains_blocker(*g, ".data (mutable)"));
  EXPECT_NE(g->suggestion.find("overlay.mark_const(va, size)"), std::string::npos);
}

TEST(IrDiagLoadsTest, AliasedByUnknownWriteRecordsCalleeAndRespectsPreservesAttr) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
    declare void @mystery_writer()
    declare void @pure_const_helper() "karyo.preserves_const_overlay"

    define i32 @f(i8 %idx) {
    entry:
      call void @pure_const_helper()
      %ok = load i32, ptr addrspace(1) inttoptr (i64 5369200640 to ptr addrspace(1)), align 4
      call void @mystery_writer()
      %bad_const = load i32, ptr addrspace(1) inttoptr (i64 5369200644 to ptr addrspace(1)), align 4
      %z = zext i8 %idx to i64
      %tptr = getelementptr i8, ptr addrspace(1) inttoptr (i64 5369200640 to ptr addrspace(1)), i64 %z
      %bad_tbl = load i8, ptr addrspace(1) %tptr, align 1
      %e = zext i8 %bad_tbl to i32
      %s = add i32 %ok, %bad_const
      %s2 = add i32 %s, %e
      ret i32 %s2
    }
  )");
  ASSERT_NE(mod, nullptr);
  OverlayMap overlay;
  overlay.add_region(0x140078000ULL, std::vector<uint8_t>(256, 0xAB), MemoryMutability::Constant, ".rdata");

  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86_64, &overlay);
  EXPECT_EQ(rep.total_target_loads, 3u);

  const auto* ok_g = find_group(rep, "synth_or_table_unfolded");
  ASSERT_NE(ok_g, nullptr);
  EXPECT_EQ(ok_g->count, 1u);

  const auto* bad_g = find_group(rep, "aliased_by_unknown_write");
  ASSERT_NE(bad_g, nullptr);
  EXPECT_EQ(bad_g->count, 2u);
  EXPECT_TRUE(contains_blocker(*bad_g, "mystery_writer"));
  EXPECT_FALSE(contains_blocker(*bad_g, "pure_const_helper"));
}

TEST(IrDiagLoadsTest, AliasedByConstWriteVsNonOverlappingAndPostLoadStore) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
    define i32 @f() {
    entry:
      store i32 42, ptr addrspace(1) inttoptr (i64 5369200640 to ptr addrspace(1)), align 4
      %hit = load i32, ptr addrspace(1) inttoptr (i64 5369200642 to ptr addrspace(1)), align 2
      %miss = load i32, ptr addrspace(1) inttoptr (i64 5369200656 to ptr addrspace(1)), align 4
      store i32 99, ptr addrspace(1) inttoptr (i64 5369200656 to ptr addrspace(1)), align 4
      %s = add i32 %hit, %miss
      ret i32 %s
    }
  )");
  ASSERT_NE(mod, nullptr);
  OverlayMap overlay;
  overlay.add_region(0x140078000ULL, std::vector<uint8_t>(64, 0), MemoryMutability::Constant, ".rdata");

  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86_64, &overlay);
  EXPECT_EQ(rep.total_target_loads, 2u);

  const auto* cw_g = find_group(rep, "aliased_by_const_write");
  ASSERT_NE(cw_g, nullptr);
  EXPECT_EQ(cw_g->count, 1u);
  EXPECT_EQ(cw_g->examples[0].const_va, 0x140078002ULL);
  EXPECT_TRUE(contains_blocker(*cw_g, "0x140078000"));

  const auto* un_g = find_group(rep, "synth_or_table_unfolded");
  ASSERT_NE(un_g, nullptr);
  EXPECT_EQ(un_g->count, 1u);
  EXPECT_EQ(un_g->examples[0].const_va, 0x140078010ULL);
}

TEST(IrDiagLoadsTest, ArgOrGlobalDerefVariants) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
    define i64 @f(ptr addrspace(1) %buf, i64 %raw_ptr, i64 %idx) {
    entry:
      %a = load i64, ptr addrspace(1) %buf, align 8
      %p1 = getelementptr i8, ptr addrspace(1) %buf, i64 %idx
      %b = load i8, ptr addrspace(1) %p1, align 1
      %p2_i = add i64 %raw_ptr, 16
      %p2 = inttoptr i64 %p2_i to ptr addrspace(1)
      %c = load i64, ptr addrspace(1) %p2, align 8
      %bz = zext i8 %b to i64
      %s = add i64 %a, %bz
      %s2 = add i64 %s, %c
      ret i64 %s2
    }
  )");
  ASSERT_NE(mod, nullptr);
  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86_64);
  EXPECT_EQ(rep.total_target_loads, 3u);
  const auto* g = find_group(rep, "arg_or_global_deref");
  ASSERT_NE(g, nullptr);
  EXPECT_EQ(g->count, 3u);
}

TEST(IrDiagLoadsTest, ConeTooWideVsMaskedBoundedTableLookup) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
    define i8 @f(i64 %w, i8 %b0, i8 %b1, i8 %b2, ptr addrspace(1) %raw_p) {
    entry:
      %raw = load i64, ptr addrspace(1) %raw_p, align 8
      %masked = and i64 %raw, 255
      %p_ok = add i64 %masked, 5369200640
      %ptr_ok = inttoptr i64 %p_ok to ptr addrspace(1)
      %ok = load i8, ptr addrspace(1) %ptr_ok, align 1

      %b0z = zext i8 %b0 to i64
      %b1z = zext i8 %b1 to i64
      %b2m = and i8 %b2, 15
      %b2z = zext i8 %b2m to i64
      %t0 = xor i64 %w, %b0z
      %t1 = xor i64 %t0, %b1z
      %t2 = xor i64 %t1, %b2z
      %p_wide = add i64 %t2, 5369200640
      %ptr_wide = inttoptr i64 %p_wide to ptr addrspace(1)
      %wide = load i8, ptr addrspace(1) %ptr_wide, align 1

      %r = xor i8 %ok, %wide
      ret i8 %r
    }
  )");
  ASSERT_NE(mod, nullptr);
  OverlayMap overlay;
  overlay.add_region(0x140078000ULL, std::vector<uint8_t>(256, 0x55), MemoryMutability::Constant, ".sbox");

  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86_64, &overlay);
  EXPECT_EQ(rep.total_target_loads, 3u);

  const auto* ok_g = find_group(rep, "synth_or_table_unfolded");
  ASSERT_NE(ok_g, nullptr);
  EXPECT_EQ(ok_g->count, 1u);

  const auto* wide_g = find_group(rep, "cone_too_wide");
  ASSERT_NE(wide_g, nullptr);
  EXPECT_EQ(wide_g->count, 1u);
  EXPECT_TRUE(contains_blocker(*wide_g, "4 inputs (64+8+8+4 bits)"));

  const auto* arg_g = find_group(rep, "arg_or_global_deref");
  ASSERT_NE(arg_g, nullptr);
  EXPECT_EQ(arg_g->count, 1u);
}

TEST(IrDiagLoadsTest, MaxExamplesCapAndGroupSorting) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
    define i8 @f(ptr addrspace(1) %p) {
    entry:
      %u0 = load i8, ptr addrspace(1) inttoptr (i64 5369331712 to ptr addrspace(1)), align 1
      %u1 = load i8, ptr addrspace(1) inttoptr (i64 5369331713 to ptr addrspace(1)), align 1
      %u2 = load i8, ptr addrspace(1) inttoptr (i64 5369331714 to ptr addrspace(1)), align 1
      %u3 = load i8, ptr addrspace(1) inttoptr (i64 5369331715 to ptr addrspace(1)), align 1
      %a0 = load i8, ptr addrspace(1) %p, align 1
      %v0 = load volatile i8, ptr addrspace(1) %p, align 1
      %x0 = xor i8 %u0, %u1
      %x1 = xor i8 %u2, %u3
      %x2 = xor i8 %x0, %x1
      %x3 = xor i8 %x2, %a0
      %x4 = xor i8 %x3, %v0
      ret i8 %x4
    }
  )");
  ASSERT_NE(mod, nullptr);
  OverlayMap overlay;
  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86_64, &overlay, /*max_examples=*/2);
  EXPECT_EQ(rep.total_target_loads, 6u);
  ASSERT_EQ(rep.groups.size(), 3u);
  EXPECT_EQ(rep.groups[0].reason, "unmapped_const_va");
  EXPECT_EQ(rep.groups[0].count, 4u);
  EXPECT_EQ(rep.groups[0].examples.size(), 2u);
  EXPECT_EQ(rep.groups[1].reason, "arg_or_global_deref");
  EXPECT_EQ(rep.groups[1].count, 1u);
  EXPECT_EQ(rep.groups[2].reason, "volatile_or_atomic");
  EXPECT_EQ(rep.groups[2].count, 1u);

  ResidualLoadReport rep_zero = diagnose_residual_loads(*mod, Arch::X86_64, &overlay, /*max_examples=*/0);
  EXPECT_EQ(rep_zero.groups[0].count, 4u);
  EXPECT_TRUE(rep_zero.groups[0].examples.empty());
}

TEST(IrDiagLoadsTest, X86MasksAddressesTo32Bits) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:x-p:32:32-p1:32:32-i64:64-n8:16:32-S32"
    define i8 @f(i8 %idx) {
    entry:
      %c = load i8, ptr addrspace(1) inttoptr (i64 4299182080 to ptr addrspace(1)), align 1, !karyo.va !0
      %z = zext i8 %idx to i64
      %p = add i64 %z, 4299182080
      %ptr = inttoptr i64 %p to ptr addrspace(1)
      %d = load i8, ptr addrspace(1) %ptr, align 1, !karyo.va !0
      %r = xor i8 %c, %d
      ret i8 %r
    }
    !0 = !{i64 4299165696}
  )");
  ASSERT_NE(mod, nullptr);
  OverlayMap overlay;
  overlay.add_region(0x00405000ULL, std::vector<uint8_t>(256, 0x33), MemoryMutability::Constant, ".rdata32");

  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86, &overlay);
  EXPECT_EQ(rep.total_target_loads, 2u);
  const auto* g = find_group(rep, "synth_or_table_unfolded");
  ASSERT_NE(g, nullptr);
  EXPECT_EQ(g->count, 2u);
  ASSERT_EQ(g->examples.size(), 2u);
  EXPECT_EQ(g->examples[0].const_va, 0x00405000ULL);
  EXPECT_EQ(g->examples[0].insn_va, 0x00401000ULL);
  EXPECT_EQ(g->examples[1].insn_va, 0x00401000ULL);
}

TEST(IrDiagLoadsTest, OuterConstGepOffsetShiftsTableBase) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
    define i8 @f(i8 %idx) {
    entry:
      %z = zext i8 %idx to i64
      %sum = add i64 %z, 5369200624
      %base = inttoptr i64 %sum to ptr addrspace(1)
      %shifted = getelementptr i8, ptr addrspace(1) %base, i64 16
      %v = load i8, ptr addrspace(1) %shifted, align 1
      ret i8 %v
    }
  )");
  ASSERT_NE(mod, nullptr);
  OverlayMap overlay;
  overlay.add_region(0x140078000ULL, std::vector<uint8_t>(256, 0x77), MemoryMutability::Constant, ".sbox");

  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86_64, &overlay);
  EXPECT_EQ(rep.total_target_loads, 1u);
  const auto* g = find_group(rep, "synth_or_table_unfolded");
  ASSERT_NE(g, nullptr);
  EXPECT_EQ(g->count, 1u);
  ASSERT_EQ(g->examples.size(), 1u);
  EXPECT_NE(g->examples[0].detail.find("0x140078000"), std::string::npos);
}

TEST(IrDiagLoadsTest, DynamicBaseUnknown) {
  llvm::LLVMContext ctx;
  auto mod = parse_ir(ctx, R"(
    target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
    declare i64 @compute_ptr() "karyo.preserves_const_overlay" readnone
    define i32 @f() {
    entry:
      %raw = call i64 @compute_ptr()
      %p = inttoptr i64 %raw to ptr addrspace(1)
      %v = load i32, ptr addrspace(1) %p, align 4
      ret i32 %v
    }
  )");
  ASSERT_NE(mod, nullptr);
  ResidualLoadReport rep = diagnose_residual_loads(*mod, Arch::X86_64);
  EXPECT_EQ(rep.total_target_loads, 1u);
  const auto* g = find_group(rep, "dynamic_base_unknown");
  ASSERT_NE(g, nullptr);
  EXPECT_EQ(g->count, 1u);
}

}  // namespace
