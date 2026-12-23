#include <gtest/gtest.h>

#include <karyo/intrinsics.hpp>
#include <karyo/ir_diagnostics.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::vector<uint8_t> u64_bytes(uint64_t v) {
  std::vector<uint8_t> out(8);
  std::memcpy(out.data(), &v, 8);
  return out;
}

bool contains_str(const std::vector<std::string>& v, const std::string& needle) {
  for (const auto& s : v) {
    if (s == needle) return true;
  }
  return false;
}

bool contains_va(const std::vector<karyo::VA>& v, karyo::VA needle) {
  for (karyo::VA x : v) {
    if (x == needle) return true;
  }
  return false;
}

}  // namespace

TEST(IrDiagSitesTest, ResolvedConstAndRetBundleAndCallIndirect) {
  const std::string ir = R"(
declare void @karyo.jump_indirect(i64, i64, i64)
declare i64 @karyo.call_indirect(i64, i64, i64, i64, i64)

define void @test_sites(i64 %rcx, i64 %rsp) {
entry:
  call void @karyo.jump_indirect(i64 5368714240, i64 5368713728, i64 10), !karyo.va !0
  br label %ret_bb

ret_bb:
  call void @karyo.jump_indirect(i64 %rcx, i64 5368713744, i64 20) [ "karyo.ret"(i64 %rcx) ], !karyo.va !1
  br label %call_bb

call_bb:
  %decoded = xor i64 %rcx, 4660
  %ret = call i64 @karyo.call_indirect(i64 %decoded, i64 5368713760, i64 0, i64 %rsp, i64 0), !karyo.site !2, !karyo.va !3
  ret void
}

!0 = !{i64 5368713728}
!1 = !{i64 5368713744}
!2 = !{i64 30}
!3 = !{i64 5368713760}
)";

  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);

  const auto all = karyo::ir::diagnose_indirect_sites(lm->module(), karyo::Arch::X86_64);
  ASSERT_EQ(all.size(), 3u);

  // Sorted deterministically by (site_id, insn_va, block_name).
  EXPECT_EQ(all[0].site_id, 10u);
  EXPECT_EQ(all[0].block_name, "entry");
  EXPECT_EQ(all[0].insn_va, 0x140001200ULL);
  EXPECT_EQ(all[0].xfer_kind, "jmp");
  EXPECT_EQ(all[0].reason, "resolved_const");
  ASSERT_EQ(all[0].candidate_targets.size(), 1u);
  EXPECT_EQ(all[0].candidate_targets[0], 0x140001400ULL);

  EXPECT_EQ(all[1].site_id, 20u);
  EXPECT_EQ(all[1].block_name, "ret_bb");
  EXPECT_EQ(all[1].insn_va, 0x140001210ULL);
  EXPECT_EQ(all[1].xfer_kind, "jmp");
  EXPECT_EQ(all[1].reason, "symbolic_arg_dependent");
  EXPECT_TRUE(contains_str(all[1].blocking_sources, "%rcx"));

  EXPECT_EQ(all[2].site_id, 30u);
  EXPECT_EQ(all[2].block_name, "call_bb");
  EXPECT_EQ(all[2].insn_va, 0x140001220ULL);
  EXPECT_EQ(all[2].xfer_kind, "call");
  EXPECT_EQ(all[2].target_ssa_name, "%decoded");
  EXPECT_EQ(all[2].reason, "symbolic_arg_dependent");
  EXPECT_TRUE(contains_str(all[2].blocking_sources, "%rcx"));
  EXPECT_GE(all[2].cone_nodes, 2u);
  EXPECT_GE(all[2].cone_depth, 1u);

  // Filter to a single site_id.
  const auto filtered = karyo::ir::diagnose_indirect_sites(lm->module(), karyo::Arch::X86_64, nullptr, 30);
  ASSERT_EQ(filtered.size(), 1u);
  EXPECT_EQ(filtered[0].site_id, 30u);
  EXPECT_EQ(filtered[0].xfer_kind, "call");

  const auto missing = karyo::ir::diagnose_indirect_sites(lm->module(), karyo::Arch::X86_64, nullptr, 999);
  EXPECT_TRUE(missing.empty());
}

TEST(IrDiagSitesTest, EntryRegArgSource) {
  const std::string ir = R"(
declare i64 @karyo.intrinsic.entry_reg(i32)
declare void @karyo.jump_indirect(i64, i64, i64)

define void @f() {
entry:
  %r = call i64 @karyo.intrinsic.entry_reg(i32 8)
  %t = add i64 %r, 16
  call void @karyo.jump_indirect(i64 %t, i64 0, i64 7)
  ret void
}
)";

  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);

  const auto diags = karyo::ir::diagnose_indirect_sites(lm->module(), karyo::Arch::X86_64);
  ASSERT_EQ(diags.size(), 1u);
  EXPECT_EQ(diags[0].site_id, 7u);
  EXPECT_EQ(diags[0].reason, "symbolic_arg_dependent");
  ASSERT_FALSE(diags[0].blocking_sources.empty());
  EXPECT_NE(diags[0].blocking_sources[0].find(std::string(karyo::intrinsics::kEntryReg)), std::string::npos);
}

TEST(IrDiagSitesTest, BlockedByUnknownWriteAndPreservesConstOverlay) {
  constexpr karyo::VA kTableVa = 0x140004000ULL;
  karyo::OverlayMap ov;
  ov.add_region(kTableVa, u64_bytes(0x140005000ULL), karyo::MemoryMutability::Constant, "iat_slot");

  const std::string ir_blocked = R"(
declare void @opaque_writer(i64)
declare void @karyo.jump_indirect(i64, i64, i64)

define void @blocked_fn(i64 %x) {
entry:
  call void @opaque_writer(i64 %x)
  %p = inttoptr i64 5368725504 to ptr addrspace(1)
  %t = load i64, ptr addrspace(1) %p, align 8
  call void @karyo.jump_indirect(i64 %t, i64 5368713984, i64 41)
  ret void
}
)";

  auto lm_blocked = karyo::LiftedModule::from_ir(ir_blocked, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm_blocked, nullptr);

  const auto diags = karyo::ir::diagnose_indirect_sites(lm_blocked->module(), karyo::Arch::X86_64, &ov);
  ASSERT_EQ(diags.size(), 1u);
  EXPECT_EQ(diags[0].site_id, 41u);
  EXPECT_EQ(diags[0].reason, "blocked_by_unknown_write");
  EXPECT_TRUE(contains_str(diags[0].blocking_sources, "opaque_writer"));
  EXPECT_TRUE(contains_va(diags[0].blocking_vas, kTableVa));
  EXPECT_NE(diags[0].suggestion.find("clobber_constant_memory=False"), std::string::npos);
  EXPECT_EQ(diags[0].suggestion.find("preserves_const_overlay=True"), std::string::npos);

  // Dynamic addrspace(1) load preceded by unknown write is also detected.
  const std::string ir_dyn = R"(
declare void @dyn_writer()
declare void @karyo.jump_indirect(i64, i64, i64)

define void @dyn_blocked(i64 %idx) {
entry:
  call void @dyn_writer()
  %off = shl i64 %idx, 3
  %addr = add i64 5368725504, %off
  %p = inttoptr i64 %addr to ptr addrspace(1)
  %t = load i64, ptr addrspace(1) %p, align 8
  call void @karyo.jump_indirect(i64 %t, i64 0, i64 42)
  ret void
}
)";

  auto lm_dyn = karyo::LiftedModule::from_ir(ir_dyn, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm_dyn, nullptr);
  const auto dyn_diags = karyo::ir::diagnose_indirect_sites(lm_dyn->module(), karyo::Arch::X86_64, &ov);
  ASSERT_EQ(dyn_diags.size(), 1u);
  EXPECT_EQ(dyn_diags[0].reason, "blocked_by_unknown_write");
  EXPECT_TRUE(contains_str(dyn_diags[0].blocking_sources, "dyn_writer"));

  // Contrast: call marked with kAttrPreservesConstOverlay does not block const overlay load.
  const std::string ir_preserved = R"(
declare void @safe_ext(i64) "karyo.preserves_const_overlay"
declare void @karyo.jump_indirect(i64, i64, i64)

define void @preserved_fn(i64 %x) {
entry:
  call void @safe_ext(i64 %x)
  %p = inttoptr i64 5368725504 to ptr addrspace(1)
  %t = load i64, ptr addrspace(1) %p, align 8
  call void @karyo.jump_indirect(i64 %t, i64 0, i64 43)
  ret void
}
)";

  auto lm_ok = karyo::LiftedModule::from_ir(ir_preserved, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm_ok, nullptr);
  const auto ok_diags = karyo::ir::diagnose_indirect_sites(lm_ok->module(), karyo::Arch::X86_64, &ov);
  ASSERT_EQ(ok_diags.size(), 1u);
  EXPECT_NE(ok_diags[0].reason, "blocked_by_unknown_write");
}

TEST(IrDiagSitesTest, BlockedByMutableAndVolatileMemory) {
  constexpr karyo::VA kMutVa = 0x140006000ULL;
  constexpr karyo::VA kVolVa = 0x140006100ULL;
  karyo::OverlayMap ov;
  ov.add_region(kMutVa, u64_bytes(0x140007000ULL), karyo::MemoryMutability::Mutable, "data_dispatch");
  ov.add_region(kVolVa, u64_bytes(0x140007100ULL), karyo::MemoryMutability::Volatile, "mmio_slot");

  const std::string ir = R"(
declare void @karyo.jump_indirect(i64, i64, i64)

define void @f() {
entry:
  %pm = inttoptr i64 5368733696 to ptr addrspace(1)
  %tm = load i64, ptr addrspace(1) %pm, align 8
  call void @karyo.jump_indirect(i64 %tm, i64 0, i64 50)
  %pv = inttoptr i64 5368733952 to ptr addrspace(1)
  %tv = load i64, ptr addrspace(1) %pv, align 8
  call void @karyo.jump_indirect(i64 %tv, i64 0, i64 51)
  ret void
}
)";

  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);

  const auto diags = karyo::ir::diagnose_indirect_sites(lm->module(), karyo::Arch::X86_64, &ov);
  ASSERT_EQ(diags.size(), 2u);

  EXPECT_EQ(diags[0].site_id, 50u);
  EXPECT_EQ(diags[0].reason, "blocked_by_mutable_memory");
  EXPECT_TRUE(contains_va(diags[0].blocking_vas, kMutVa));
  EXPECT_TRUE(contains_str(diags[0].blocking_sources, "data_dispatch"));
  EXPECT_NE(diags[0].suggestion.find("overlay.mark_const(va, size)"), std::string::npos);
  EXPECT_EQ(diags[0].suggestion.find("mark_const_range"), std::string::npos);

  EXPECT_EQ(diags[1].site_id, 51u);
  EXPECT_EQ(diags[1].reason, "blocked_by_mutable_memory");
  EXPECT_TRUE(contains_va(diags[1].blocking_vas, kVolVa));
  EXPECT_TRUE(contains_str(diags[1].blocking_sources, "mmio_slot"));
}

TEST(IrDiagSitesTest, DispatchKeyWidenedByCyclicPhi) {
  const std::string ir = R"(
declare void @karyo.jump_indirect(i64, i64, i64)

define void @loop_dispatch(i64 %init, i1 %cond) {
entry:
  br label %loop_hdr

loop_hdr:
  %key = phi i64 [ %init, %entry ], [ %next, %loop_body ]
  %next = add i64 %key, 8
  br i1 %cond, label %loop_body, label %exit

loop_body:
  br label %loop_hdr

exit:
  %tgt = xor i64 %key, 4660
  call void @karyo.jump_indirect(i64 %tgt, i64 5368714496, i64 60)
  ret void
}
)";

  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);

  const auto diags = karyo::ir::diagnose_indirect_sites(lm->module(), karyo::Arch::X86_64);
  ASSERT_EQ(diags.size(), 1u);
  EXPECT_EQ(diags[0].site_id, 60u);
  EXPECT_EQ(diags[0].reason, "dispatch_key_widened");
  EXPECT_TRUE(contains_str(diags[0].blocking_sources, "%key"));
}

TEST(IrDiagSitesTest, BlockedByCallReturn) {
  const std::string ir = R"(
declare i64 @resolve_handler(i64)
declare void @karyo.jump_indirect(i64, i64, i64)

define void @f(i64 %arg) {
entry:
  %h = call i64 @resolve_handler(i64 %arg)
  call void @karyo.jump_indirect(i64 %h, i64 0, i64 70)
  ret void
}
)";

  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);

  const auto diags = karyo::ir::diagnose_indirect_sites(lm->module(), karyo::Arch::X86_64);
  ASSERT_EQ(diags.size(), 1u);
  EXPECT_EQ(diags[0].site_id, 70u);
  EXPECT_EQ(diags[0].reason, "blocked_by_call_return");
  EXPECT_TRUE(contains_str(diags[0].blocking_sources, "resolve_handler"));
}

TEST(IrDiagSitesTest, X86MasksAddressesTo32Bits) {
  const std::string ir = R"(
declare void @karyo.jump_indirect(i64, i64, i64)

define void @f32() {
entry:
  call void @karyo.jump_indirect(i64 42991620096, i64 0, i64 80), !karyo.va !0
  ret void
}

!0 = !{i64 42953867520}
)";
  // 42991620096 = 0xA02801000 -> masked 32-bit = 0x02801000
  // 42953867520 = 0xA00400100 -> masked 32-bit = 0x00400100
  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x00401000ULL);
  ASSERT_NE(lm, nullptr);

  const auto diags = karyo::ir::diagnose_indirect_sites(lm->module(), karyo::Arch::X86);
  ASSERT_EQ(diags.size(), 1u);
  EXPECT_EQ(diags[0].site_id, 80u);
  EXPECT_EQ(diags[0].reason, "resolved_const");
  EXPECT_EQ(diags[0].insn_va, 0x00400100ULL);
  ASSERT_EQ(diags[0].candidate_targets.size(), 1u);
  EXPECT_EQ(diags[0].candidate_targets[0], 0x02801000ULL);
}

TEST(IrDiagSitesTest, DynamicConstTableAfterPreservesConstOverlayPopulatesCandidates) {
  constexpr karyo::VA kTableVa = 0x140004000ULL;
  constexpr karyo::VA kTarget0 = 0x140005100ULL;
  constexpr karyo::VA kTarget1 = 0x140005200ULL;

  std::vector<uint8_t> table(16);
  std::memcpy(table.data(), &kTarget0, 8);
  std::memcpy(table.data() + 8, &kTarget1, 8);

  karyo::OverlayMap ov;
  ov.add_region(kTableVa, std::move(table), karyo::MemoryMutability::Constant, "ro_jtab");

  const std::string ir = R"(
declare void @safe_ext(i64) "karyo.preserves_const_overlay"
declare void @karyo.jump_indirect(i64, i64, i64)

define void @dyn_const_tab(i1 %cond, i64 %x) {
entry:
  call void @safe_ext(i64 %x)
  %off = select i1 %cond, i64 8, i64 0
  %addr = add i64 5368725504, %off
  %p = inttoptr i64 %addr to ptr addrspace(1)
  %t = load i64, ptr addrspace(1) %p, align 8
  call void @karyo.jump_indirect(i64 %t, i64 5368713780, i64 90)
  ret void
}
)";

  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);

  const auto diags = karyo::ir::diagnose_indirect_sites(lm->module(), karyo::Arch::X86_64, &ov);
  ASSERT_EQ(diags.size(), 1u);
  EXPECT_EQ(diags[0].site_id, 90u);
  EXPECT_NE(diags[0].reason, "blocked_by_unknown_write");
  EXPECT_EQ(diags[0].insn_va, 0x140001234ULL);
  ASSERT_EQ(diags[0].candidate_targets.size(), 2u);
  EXPECT_EQ(diags[0].candidate_targets[0], kTarget0);
  EXPECT_EQ(diags[0].candidate_targets[1], kTarget1);
}

TEST(IrDiagSitesTest, InsnVaFallbackToArg1AndRetBundleKeepsJmp) {
  const std::string ir = R"(
declare void @karyo.jump_indirect(i64, i64, i64)

define void @arg1_va(i64 %tgt, i64 %rax) {
entry:
  call void @karyo.jump_indirect(i64 %tgt, i64 5368713780, i64 7) [ "karyo.ret"(i64 %rax) ]
  ret void
}
)";

  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);

  const auto diags = karyo::ir::diagnose_indirect_sites(lm->module(), karyo::Arch::X86_64);
  ASSERT_EQ(diags.size(), 1u);
  EXPECT_EQ(diags[0].site_id, 7u);
  EXPECT_EQ(diags[0].insn_va, 0x140001234ULL);
  EXPECT_EQ(diags[0].xfer_kind, "jmp");
}

TEST(IrDiagSitesTest, FiniteDomainOverflowVsExact64Targets) {
  const std::string ir_overflow = R"(
declare void @karyo.jump_indirect(i64, i64, i64)

define void @over64(i1 %b0, i1 %b1, i1 %b2, i1 %b3, i1 %b4, i1 %b5, i1 %b6) {
entry:
  %z0 = zext i1 %b0 to i64
  %z1 = zext i1 %b1 to i64
  %z2 = zext i1 %b2 to i64
  %z3 = zext i1 %b3 to i64
  %z4 = zext i1 %b4 to i64
  %z5 = zext i1 %b5 to i64
  %z6 = zext i1 %b6 to i64
  %s1 = shl i64 %z1, 1
  %s2 = shl i64 %z2, 2
  %s3 = shl i64 %z3, 3
  %s4 = shl i64 %z4, 4
  %s5 = shl i64 %z5, 5
  %s6 = shl i64 %z6, 6
  %a01 = or i64 %z0, %s1
  %a23 = or i64 %s2, %s3
  %a45 = or i64 %s4, %s5
  %b03 = or i64 %a01, %a23
  %b46 = or i64 %a45, %s6
  %idx = or i64 %b03, %b46
  %tgt = add i64 5368725504, %idx
  call void @karyo.jump_indirect(i64 %tgt, i64 0, i64 100)
  ret void
}
)";

  auto lm_over = karyo::LiftedModule::from_ir(ir_overflow, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm_over, nullptr);
  const auto over_diags = karyo::ir::diagnose_indirect_sites(lm_over->module(), karyo::Arch::X86_64);
  ASSERT_EQ(over_diags.size(), 1u);
  EXPECT_EQ(over_diags[0].reason, "finite_domain_overflow");

  const std::string ir_exact64 = R"(
declare void @karyo.jump_indirect(i64, i64, i64)

define void @exact64(i1 %b0, i1 %b1, i1 %b2, i1 %b3, i1 %b4, i1 %b5) {
entry:
  %z0 = zext i1 %b0 to i64
  %z1 = zext i1 %b1 to i64
  %z2 = zext i1 %b2 to i64
  %z3 = zext i1 %b3 to i64
  %z4 = zext i1 %b4 to i64
  %z5 = zext i1 %b5 to i64
  %s1 = shl i64 %z1, 1
  %s2 = shl i64 %z2, 2
  %s3 = shl i64 %z3, 3
  %s4 = shl i64 %z4, 4
  %s5 = shl i64 %z5, 5
  %a01 = or i64 %z0, %s1
  %a23 = or i64 %s2, %s3
  %a45 = or i64 %s4, %s5
  %b03 = or i64 %a01, %a23
  %idx = or i64 %b03, %a45
  %tgt = add i64 5368725504, %idx
  call void @karyo.jump_indirect(i64 %tgt, i64 0, i64 101)
  ret void
}
)";

  auto lm_exact = karyo::LiftedModule::from_ir(ir_exact64, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm_exact, nullptr);
  const auto exact_diags = karyo::ir::diagnose_indirect_sites(lm_exact->module(), karyo::Arch::X86_64);
  ASSERT_EQ(exact_diags.size(), 1u);
  EXPECT_NE(exact_diags[0].reason, "finite_domain_overflow");
  EXPECT_EQ(exact_diags[0].candidate_targets.size(), 64u);
}
