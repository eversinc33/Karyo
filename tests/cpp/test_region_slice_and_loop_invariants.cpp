#include <gtest/gtest.h>

#include <karyo/intrinsics.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/overlay.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/IR/Attributes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<uint8_t> u64_le(uint64_t v) {
  std::vector<uint8_t> out(8);
  for (size_t i = 0; i < 8; ++i)
    out[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
  return out;
}

TEST(RegionSliceTest, SingleAndMultiBlockLiveInsLiveOutsAndNoOptimisticAttrs) {
  auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @target_fn(i64 %a, ptr %buf, i1 %flag) {
entry:
  %init = add i64 %a, 5
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %body ]
  %acc = phi i64 [ %init, %entry ], [ %acc.next, %body ]
  %v = load i64, ptr %buf
  %t = add i64 %acc, %v
  br i1 %flag, label %body, label %exit

body:
  %acc.next = xor i64 %t, 7
  %i.next = add i64 %i, 1
  %cont = icmp ult i64 %i.next, 10
  br i1 %cont, label %loop, label %after_body

after_body:
  br label %merge

exit:
  %exit_val = add i64 %t, 1
  ret i64 %exit_val

merge:
  %m = phi i64 [ %acc.next, %after_body ]
  %r = add i64 %m, %t
  ret i64 %r
}
)",
                                          karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  mod->set_image_bounds(0x140000000ULL, 0x140020000ULL);
  const std::string orig_ir = mod->to_ir_string();

  const llvm::Function* fn = mod->module().getFunction("target_fn");
  ASSERT_NE(fn, nullptr);

  // 1. Slice 2-block loop with live-out anchoring enabled.
  karyo::passes::RegionSliceOptions opts;
  opts.func_name = "loop_slice";
  opts.capture_live_outs = true;
  auto res = karyo::passes::extract_block_region(*fn, karyo::Arch::X86_64, 0x140001000ULL, 0x140000000ULL,
                                                 0x140020000ULL, {"loop", "body"}, "", opts);
  ASSERT_NE(res.module, nullptr);
  EXPECT_EQ(mod->to_ir_string(), orig_ir);  // Read-only guarantee on source module.
  EXPECT_FALSE(res.entry_edge_arg_index.has_value());
  EXPECT_EQ(res.module->image_base(), 0x140000000ULL);
  EXPECT_EQ(res.module->image_end(), 0x140020000ULL);

  std::string err;
  EXPECT_TRUE(res.module->verify(&err)) << err;

  // Verify live-ins recorded and zero optimistic attributes attached.
  ASSERT_EQ(res.live_ins.size(), 3u);  // %init, %buf, %flag
  const llvm::Function* sfn = res.module->module().getFunction("loop_slice");
  ASSERT_NE(sfn, nullptr);
  EXPECT_EQ(sfn->arg_size(), 3u);
  for (unsigned i = 0; i < sfn->arg_size(); ++i) {
    EXPECT_FALSE(sfn->hasParamAttribute(i, llvm::Attribute::NoAlias));
    EXPECT_FALSE(sfn->hasParamAttribute(i, llvm::Attribute::NoUndef));
    EXPECT_FALSE(sfn->hasParamAttribute(i, llvm::Attribute::NonNull));
    EXPECT_FALSE(sfn->hasParamAttribute(i, llvm::Attribute::Dereferenceable));
    EXPECT_FALSE(sfn->hasParamAttribute(i, llvm::Attribute::ReadOnly));
  }

  // Live-outs (%t on loop->exit, %acc.next & %t on body->after_body) must survive default<O2>.
  res.module->run_passes("default<O2>");
  EXPECT_TRUE(res.module->verify(&err)) << err;
  const std::string opt_ir = res.module->to_ir_string();
  EXPECT_NE(opt_ir.find("__karyo_region_exit."), std::string::npos) << opt_ir;
  EXPECT_NE(opt_ir.find("xor i64"), std::string::npos) << opt_ir;

  // 2. capture_live_outs = false drops exit sinks and return sinks cleanly.
  auto no_lo = mod->extract_region({"loop", "body", "exit"}, "loop", /*capture_live_outs=*/false);
  ASSERT_NE(no_lo, nullptr);
  EXPECT_TRUE(no_lo->verify(&err)) << err;
  const std::string no_lo_ir = no_lo->to_ir_string();
  EXPECT_EQ(no_lo_ir.find("__karyo_region_exit."), std::string::npos) << no_lo_ir;
  EXPECT_EQ(no_lo_ir.find("__karyo_region_ret."), std::string::npos) << no_lo_ir;

  // 3. Return anchoring inside region when capture_live_outs = true.
  auto with_ret = mod->extract_region({"exit"}, "exit", /*capture_live_outs=*/true);
  ASSERT_NE(with_ret, nullptr);
  EXPECT_TRUE(with_ret->verify(&err)) << err;
  EXPECT_NE(with_ret->to_ir_string().find("__karyo_region_ret.0(i64"), std::string::npos) << with_ret->to_ir_string();
}

TEST(RegionSliceTest, MultiPreheaderTrampolinesMultiEdgeAndDeadUnreachablePred) {
  auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @multi_pre(i32 %sel, i64 %a, i64 %b) {
entry:
  switch i32 %sel, label %p0 [
    i32 0, label %p0
    i32 1, label %p1
  ]

p0:
  ; Multi-edge switch from p0 to hdr (2 identical edges to hdr).
  switch i32 %sel, label %hdr [
    i32 0, label %hdr
  ]

p1:
  %b2 = add i64 %b, 3
  br label %hdr

dead_pred:
  %dead_only = add i64 %a, 999
  br label %hdr

hdr:
  %p = phi i64 [ %a, %p0 ], [ %a, %p0 ], [ %b2, %p1 ], [ %dead_only, %dead_pred ], [ %next, %hdr ], [ %next, %hdr ]
  %next = add i64 %p, 1
  switch i32 %sel, label %done [
    i32 2, label %hdr
    i32 3, label %hdr
  ]

done:
  ret i64 %next
}
)",
                                          karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  const llvm::Function* fn = mod->module().getFunction("multi_pre");
  ASSERT_NE(fn, nullptr);

  auto res = karyo::passes::extract_block_region(*fn, karyo::Arch::X86_64, 0, 0, 0, {"hdr"});
  ASSERT_NE(res.module, nullptr);
  std::string err;
  EXPECT_TRUE(res.module->verify(&err)) << err;

  // Two distinct reachable outside preds (p0, p1) -> entry_edge_arg_index synthesized!
  ASSERT_TRUE(res.entry_edge_arg_index.has_value());
  // `%dead_only` from unreachable `dead_pred` must NOT become a live-in!
  for (const auto& li : res.live_ins) {
    EXPECT_NE(li.arg_name, "dead_only");
  }
  const std::string ir = res.module->to_ir_string();
  EXPECT_NE(ir.find("__karyo_entry_edge"), std::string::npos) << ir;
  EXPECT_NE(ir.find("region.in.0"), std::string::npos) << ir;
  EXPECT_NE(ir.find("region.in.1"), std::string::npos) << ir;
}

TEST(RegionSliceTest, GlobalsCalleesIntrinsicsAliasesMetadataAndPreviewTaint) {
  auto mod = karyo::LiftedModule::from_ir(R"(
@g_const = internal constant i64 42, align 8
@g_alias = alias i64, ptr @g_const
@fn_alias = alias i64 (i64), ptr @helper_def

declare i64 @karyo.x86.rdtsc() #0
declare i64 @llvm.fshl.i64(i64, i64, i64)
declare i64 @ext_api(i64)
declare void @llvm.dbg.value(metadata, metadata, metadata)

define internal i64 @helper_def(i64 noundef %x) #1 {
entry:
  %r = add i64 %x, 1
  ret i64 %r
}

define i64 @main_fn(i64 %x) !dbg !5 {
entry:
  br label %body

body:
  call void @llvm.dbg.value(metadata i64 %x, metadata !9, metadata !DIExpression()), !dbg !10
  %t = call i64 @karyo.x86.rdtsc(), !karyo.va !11, !dbg !10
  %rot = call i64 @llvm.fshl.i64(i64 %x, i64 %t, i64 3), !dbg !10
  %h = call i64 @helper_def(i64 %rot), !dbg !10
  %fa = call i64 @fn_alias(i64 %h), !dbg !10
  %ea = call i64 @ext_api(i64 %fa), !dbg !10
  %gv = load i64, ptr @g_const, align 8
  %ga = load i64, ptr @g_alias, align 8
  %ce = add i64 %ea, ptrtoint (ptr @g_const to i64)
  %sum0 = add i64 %gv, %ga
  %sum = add i64 %sum0, %ce
  ret i64 %sum
}

attributes #0 = { nounwind willreturn memory(inaccessiblemem: readwrite) }
attributes #1 = { nounwind willreturn memory(none) }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}
!karyo.preview_stubbed = !{!12}
!karyo.extern_syms = !{!13, !14}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!3 = !{i32 2, !"Dwarf Version", i32 4}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = distinct !DISubprogram(name: "main_fn", scope: !1, file: !1, line: 1, type: !6, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DISubroutineType(types: !7)
!7 = !{!8}
!8 = !DIBasicType(name: "i64", size: 64, encoding: DW_ATE_signed)
!9 = !DILocalVariable(name: "x", scope: !5, file: !1, line: 1, type: !8)
!10 = !DILocation(line: 2, column: 1, scope: !5)
!11 = !{i64 5368713232}
!12 = !{!"preview_only"}
!13 = !{!"ext_api", i64 5368750080}
!14 = !{!"unreferenced_api", i64 5368750112}
)",
                                          karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  std::string err;
  ASSERT_TRUE(mod->verify(&err)) << err;

  // Test name collision when opts.func_name == "helper_def" (which is referenced inside body!).
  const llvm::Function* main_fn = mod->module().getFunction("main_fn");
  ASSERT_NE(main_fn, nullptr);
  karyo::passes::RegionSliceOptions opts;
  opts.func_name = "helper_def";
  opts.capture_live_outs = true;
  auto res =
      karyo::passes::extract_block_region(*main_fn, karyo::Arch::X86_64, 0x140001000ULL, 0, 0, {"body"}, "", opts);
  ASSERT_NE(res.module, nullptr);
  EXPECT_TRUE(res.module->verify(&err)) << err;

  const llvm::Module& sm = res.module->module();
  // Preview taint MUST propagate across slicing!
  EXPECT_NE(sm.getNamedMetadata(karyo::intrinsics::kMdPreviewStubbed), nullptr);
  EXPECT_THROW((void)res.module->emit_coff_object(/*allow_preview=*/false), std::runtime_error);

  // `!karyo.extern_syms` keeps referenced `ext_api` and drops `unreferenced_api`.
  const auto ext_syms = res.module->extern_symbols();
  EXPECT_EQ(ext_syms.size(), 1u);
  EXPECT_EQ(ext_syms.at("ext_api"), 5368750080ULL);

  // `helper_def` must be an opaque external decl WITHOUT optimistic memory(none) / noundef attrs!
  const llvm::Function* hdecl = sm.getFunction("helper_def");
  ASSERT_NE(hdecl, nullptr);
  EXPECT_TRUE(hdecl->isDeclaration());
  EXPECT_FALSE(hdecl->doesNotAccessMemory());
  EXPECT_FALSE(hdecl->hasParamAttribute(0, llvm::Attribute::NoUndef));

  // `@karyo.x86.rdtsc` keeps its `memory(inaccessiblemem: readwrite)` declaration attrs!
  const llvm::Function* rdtsc_decl = sm.getFunction(karyo::intrinsics::kX86Rdtsc);
  ASSERT_NE(rdtsc_decl, nullptr);
  EXPECT_TRUE(rdtsc_decl->getMemoryEffects().onlyAccessesInaccessibleMem());

  // Debug info stripped, `!karyo.va` preserved.
  const std::string sir = res.module->to_ir_string();
  EXPECT_EQ(sir.find("!dbg"), std::string::npos) << sir;
  EXPECT_EQ(sir.find("llvm.dbg.value"), std::string::npos) << sir;
  EXPECT_NE(sir.find("!karyo.va"), std::string::npos) << sir;
}

TEST(RegionSliceTest, OuterLoopBackedgePhiAndUnreachableRegion) {
  // 1. Sub-region inside an outer loop where entry_bb's PHI references an in-region def via outer_latch.
  auto mod_outer = karyo::LiftedModule::from_ir(R"(
define i64 @outer_loop(i64 %n) {
entry:
  br label %hdr

hdr:
  %p = phi i64 [ 0, %entry ], [ %x, %outer_latch ]
  %x = add i64 %p, 1
  br label %mid

mid:
  %cond = icmp ult i64 %x, %n
  br i1 %cond, label %outer_latch, label %exit

outer_latch:
  br label %hdr

exit:
  ret i64 %x
}
)",
                                                karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_outer, nullptr);
  auto sliced_outer = mod_outer->extract_region({"hdr", "mid"});
  ASSERT_NE(sliced_outer, nullptr);
  std::string err;
  EXPECT_TRUE(sliced_outer->verify(&err)) << err;

  // 2. Unreachable loop region with 0 reachable outside preds and entry PHI.
  auto mod_dead = karyo::LiftedModule::from_ir(R"(
define i64 @has_dead_loop(i1 %c) {
entry:
  ret i64 0

dead_hdr:
  %p = phi i64 [ 1, %dead_pre ], [ %next, %dead_hdr ]
  %next = add i64 %p, 2
  br i1 %c, label %dead_hdr, label %dead_exit

dead_pre:
  br label %dead_hdr

dead_exit:
  ret i64 %next
}
)",
                                               karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_dead, nullptr);
  auto sliced_dead = mod_dead->extract_region({"dead_hdr"});
  ASSERT_NE(sliced_dead, nullptr);
  EXPECT_TRUE(sliced_dead->verify(&err)) << err;
}

TEST(RegionSliceTest, ValidationRejectsInvalidRegions) {
  auto mod = karyo::LiftedModule::from_ir(R"(
declare void @ext_decl()

define i64 @irred(i1 %c, i64 %x) {
entry:
  br i1 %c, label %a, label %b

a:
  %pa = phi i64 [ %x, %entry ], [ %nb, %b ]
  %na = add i64 %pa, 1
  br i1 %c, label %b, label %exit

b:
  %pb = phi i64 [ %x, %entry ], [ %na, %a ]
  %nb = add i64 %pb, 2
  br i1 %c, label %a, label %exit

exit:
  %r = phi i64 [ %na, %a ], [ %nb, %b ]
  ret i64 %r
}

define void @has_ibr(ptr %p) {
entry:
  indirectbr ptr %p, [label %t1, label %t2]
t1:
  ret void
t2:
  ret void
}

define ptr @has_ba() {
entry:
  br label %bb
bb:
  ret ptr blockaddress(@has_ba, %bb)
}
)",
                                          karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  const llvm::Function* ext_decl = mod->module().getFunction("ext_decl");
  const llvm::Function* irred = mod->module().getFunction("irred");
  const llvm::Function* has_ibr = mod->module().getFunction("has_ibr");
  const llvm::Function* has_ba = mod->module().getFunction("has_ba");

  EXPECT_THROW((void)karyo::passes::extract_block_region(*ext_decl, karyo::Arch::X86_64, 0, 0, 0, {"entry"}),
               std::invalid_argument);
  EXPECT_THROW((void)mod->extract_region({}), std::invalid_argument);
  EXPECT_THROW((void)mod->extract_region({"does_not_exist"}), std::invalid_argument);
  EXPECT_THROW((void)mod->extract_region({"a", "a"}), std::invalid_argument);
  EXPECT_THROW((void)mod->extract_region({"a"}, "does_not_exist"), std::invalid_argument);
  EXPECT_THROW((void)mod->extract_region({"a", "b"}), std::invalid_argument);  // Irreducible (2 entries)
  EXPECT_THROW((void)mod->extract_region({"a", "b"}, "a"),
               std::invalid_argument);  // Irreducible even with explicit entry
  EXPECT_THROW((void)mod->extract_region({"entry", "exit"}),
               std::invalid_argument);  // Disconnected + exit has outside pred
  EXPECT_THROW((void)karyo::passes::extract_block_region(*irred, karyo::Arch::X86_64, 0, 0, 0,
                                                         llvm::ArrayRef<const llvm::BasicBlock*>{nullptr}),
               std::invalid_argument);
  EXPECT_THROW(
      (void)karyo::passes::extract_block_region(*irred, karyo::Arch::X86_64, 0, 0, 0,
                                                llvm::ArrayRef<const llvm::BasicBlock*>{&has_ba->getEntryBlock()}),
      std::invalid_argument);
  EXPECT_THROW((void)karyo::passes::extract_block_region(*has_ibr, karyo::Arch::X86_64, 0, 0, 0, {"entry"}),
               std::invalid_argument);
  EXPECT_THROW((void)karyo::passes::extract_block_region(*has_ba, karyo::Arch::X86_64, 0, 0, 0, {"bb"}),
               std::invalid_argument);
}

TEST(HoareLoopInvariantsTest, MutuallyDependentCircularPhisAndBitwuzlaEquiv) {
  const char* kIr = R"(
define i64 @circular_mba(i64 %n, i64 %x) {
entry:
  %bound = and i64 %n, 3
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = phi i64 [ 1144201745, %entry ], [ %p.next, %loop ]
  %q = phi i64 [ 2288403490, %entry ], [ %q.next, %loop ]
  ; Symbolic-coupled circular MBA: `-O3` / IPSCCP see `%x` as overdefined and cannot fold `%p` or `%q`.
  %xp = add i64 %x, %p
  %xc1 = add i64 %x, 1144201745
  %mask_p = xor i64 %xp, %xc1
  %q.next = xor i64 %q, %mask_p
  %xq = add i64 %x, %q
  %xc2 = add i64 %x, 2288403490
  %mask_q = xor i64 %xq, %xc2
  %p.next = xor i64 %p, %mask_q
  %i.next = add i64 %i, 1
  %cond = icmp ult i64 %i.next, %bound
  br i1 %cond, label %loop, label %exit

exit:
  %out0 = add i64 %p, %q
  %out1 = xor i64 %out0, %x
  ret i64 %out1
}
)";
  auto orig = karyo::LiftedModule::from_ir(kIr, karyo::Arch::X86_64, 0x140001000ULL);
  auto opt = orig->clone();
  ASSERT_NE(orig, nullptr);

  // Confirm stock -O3 cannot eliminate the circular symbolic-coupled PHIs.
  auto o3 = orig->clone();
  o3->run_passes("default<O3>");
  EXPECT_NE(o3->to_ir_string().find("phi i64"), std::string::npos) << o3->to_ir_string();

  const uint32_t proved = opt->prove_loop_invariants();
  EXPECT_EQ(proved, 2u);
  std::string err;
  EXPECT_TRUE(opt->verify(&err)) << err;
  opt->run_passes("function(instcombine<max-iterations=4>,dce)");

  const std::string after_ir = opt->to_ir_string();
  EXPECT_EQ(after_ir.find("%p = phi"), std::string::npos) << after_ir;
  EXPECT_EQ(after_ir.find("%q = phi"), std::string::npos) << after_ir;
  EXPECT_NE(after_ir.find("%i = phi"), std::string::npos) << after_ir;

  // Verify semantic equivalence with Bitwuzla!
  karyo::EquivOptions eq_opts;
  eq_opts.fuzz_rounds = 32;
  eq_opts.timeout_ms = 5000;
  eq_opts.max_loop_iters = 4;
  auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
  EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason;
}

TEST(HoareLoopInvariantsTest, DominatingNonConstOverlayShrinkingNestedAndNewPM) {
  // 1. Dominating non-const `ptrtoint %karyo_cstack` + `noundef` arg + greatest-fixpoint shrinking
  //    (counter + dependent PHI drop out over 2 steps; true invariants survive!).
  auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @shrink_and_dom(i64 noundef %k, i64 %n) {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %cbase = ptrtoint ptr %karyo_cstack to i64
  br label %loop

loop:
  %cnt = phi i64 [ 0, %entry ], [ %cnt.next, %loop ]
  %dep = phi i64 [ 100, %entry ], [ %dep.next, %loop ]
  %sp = phi i64 [ %cbase, %entry ], [ %sp.next, %loop ]
  %kv = phi i64 [ %k, %entry ], [ %kv.next, %loop ]
  %cnt.next = add i64 %cnt, 1
  %dep.next = add i64 %dep, %cnt
  %sp.tmp = add i64 %sp, 16
  %sp.next = sub i64 %sp.tmp, 16
  %kv.tmp = xor i64 %kv, 3735928559
  %kv.next = xor i64 %kv.tmp, 3735928559
  %cond = icmp ult i64 %cnt.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  %r0 = add i64 %sp, %kv
  %r1 = add i64 %r0, %dep
  ret i64 %r1
}
)",
                                          karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);

  // With max_iters=1, S_0={cnt,dep,sp,kv} shrinks to S_1={dep,sp,kv} (not converged!) -> MUST commit 0!
  auto mod_cap1 = mod->clone();
  EXPECT_EQ(mod_cap1->prove_loop_invariants("", nullptr, 16, /*max_iters=*/1), 0u);

  // With default max_iters=8, converges to {sp, kv} -> proves exactly 2 invariants!
  EXPECT_EQ(mod->prove_loop_invariants(), 2u);
  std::string err;
  EXPECT_TRUE(mod->verify(&err)) << err;
  const std::string ir = mod->to_ir_string();
  EXPECT_EQ(ir.find("%sp = phi"), std::string::npos) << ir;
  EXPECT_EQ(ir.find("%kv = phi"), std::string::npos) << ir;
  EXPECT_NE(ir.find("%cnt = phi"), std::string::npos) << ir;
  EXPECT_NE(ir.find("%dep = phi"), std::string::npos) << ir;

  // 2. Overlay-backed constant load invariant + NewPM registration + re-entrancy guard.
  EXPECT_TRUE(karyo::is_karyo_pass_name("prove_loop_invariants"));
  EXPECT_TRUE(karyo::is_karyo_pass_name("prove_loop_invariants<max_loop_blocks=16;max_iters=8>"));

  karyo::OverlayMap ov;
  ov.add_region(0x140005000ULL, u64_le(0xCAFEBABEULL), karyo::MemoryMutability::Constant, "ro_key");
  auto mod_ov = karyo::LiftedModule::from_ir(R"(
define i64 @overlay_inv(i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %key = phi i64 [ 3405691582, %entry ], [ %key.next, %loop ]
  %loaded = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  %diff = xor i64 %key, %loaded
  %key.next = add i64 %diff, 3405691582
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  ret i64 %key
}
)",
                                             karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_ov, nullptr);
  // Without overlay, `%loaded` is unknown so `%key` cannot be proved invariant.
  EXPECT_EQ(mod_ov->clone()->prove_loop_invariants(), 0u);
  // Test NewPM pass syntax with overlay.
  mod_ov->run_passes("prove_loop_invariants<max_loop_blocks=16;max_iters=8>", &ov);
  EXPECT_TRUE(mod_ov->verify(&err)) << err;
  EXPECT_EQ(mod_ov->to_ir_string().find("%key = phi"), std::string::npos) << mod_ov->to_ir_string();

  // Invalid NewPM parameter values must fail cleanly.
  EXPECT_THROW((void)mod_ov->run_passes("prove_loop_invariants<max_iters=0>"), std::runtime_error);
  EXPECT_THROW((void)mod_ov->run_passes("prove_loop_invariants<max_loop_blocks=0>"), std::runtime_error);
  EXPECT_THROW((void)mod_ov->run_passes("prove_loop_invariants<bogus=1>"), std::runtime_error);

  // Re-entrancy guard: passing `prove_loop_invariants` as probe_pipeline must terminate immediately!
  auto mod_re = mod->clone();
  EXPECT_NO_THROW((void)mod_re->prove_loop_invariants("prove_loop_invariants"));

  // 3. Nested loops (outer invariant unlocks inner invariant, and inner unlocks outer).
  auto mod_nested = karyo::LiftedModule::from_ir(R"(
define i64 @nested(i64 %n, i64 %m) {
entry:
  br label %outer

outer:
  %oi = phi i64 [ 0, %entry ], [ %oi.next, %outer_latch ]
  %op = phi i64 [ 77, %entry ], [ %ip, %outer_latch ]
  br label %inner

inner:
  %ii = phi i64 [ 0, %outer ], [ %ii.next, %inner ]
  %ip = phi i64 [ %op, %outer ], [ %ip.next, %inner ]
  %ip.tmp = add i64 %ip, 5
  %ip.next = sub i64 %ip.tmp, 5
  %ii.next = add i64 %ii, 1
  %ic = icmp ult i64 %ii.next, %m
  br i1 %ic, label %inner, label %outer_latch

outer_latch:
  %oi.next = add i64 %oi, 1
  %oc = icmp ult i64 %oi.next, %n
  br i1 %oc, label %outer, label %exit

exit:
  ret i64 %op
}
)",
                                                 karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_nested, nullptr);
  EXPECT_EQ(mod_nested->prove_loop_invariants(), 2u);
  EXPECT_TRUE(mod_nested->verify(&err)) << err;
  EXPECT_EQ(mod_nested->to_ir_string().find("%op = phi"), std::string::npos);
  EXPECT_EQ(mod_nested->to_ir_string().find("%ip = phi"), std::string::npos);
}

TEST(HoareLoopInvariantsTest, CustomPassPluginComposesInProbePipeline) {
  auto info = karyo::load_pass_plugin(KARYO_TEST_PASS_PLUGIN_PATH);
  EXPECT_EQ(info.name, "KaryoTestPassPlugin");

  auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @plugin_probe(i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = phi i64 [ 1234, %entry ], [ %p.next, %loop ]
  ; Plugin pass `karyo-test-rewrite-xor` rewrites `xor %p, 4919` -> `add %p, 1`,
  ; making `sub (add %p, 1), 1` simplify back to `%p` == 1234!
  %x = xor i64 %p, 4919
  %p.next = sub i64 %x, 1
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  ret i64 %p
}
)",
                                          karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  // Without plugin pass, 1234 ^ 4919 - 1 != 1234 -> 0 proved.
  EXPECT_EQ(mod->clone()->prove_loop_invariants(), 0u);
  // With plugin pass in custom probe pipeline -> proves %p == 1234!
  EXPECT_EQ(mod->prove_loop_invariants("function(karyo-test-rewrite-xor,instcombine<max-iterations=4>)"), 1u);
}

TEST(HoareLoopInvariantsTest, AdversarialSoundnessNegativeTests) {
  // 1. Un-frozen non-`noundef` Argument (Alive2 undef counterexample).
  auto mod_undef = karyo::LiftedModule::from_ir(R"(
define i64 @undef_arg(i64 %arg, i1 %c) {
entry:
  br label %loop

loop:
  %p = phi i64 [ %arg, %entry ], [ %next, %loop ]
  %eq = icmp eq i64 %p, %arg
  %next = select i1 %eq, i64 %p, i64 42
  br i1 %c, label %loop, label %exit

exit:
  ret i64 %p
}
)",
                                                karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_undef, nullptr);
  EXPECT_EQ(mod_undef->prove_loop_invariants(), 0u);

  // 2. Un-frozen non-`noundef` Argument with freeze(sub %p, %arg) (Alive2 poison anti-refinement counterexample).
  auto mod_poison = karyo::LiftedModule::from_ir(R"(
define i64 @poison_arg(i64 %arg, i1 %c) {
entry:
  br label %loop

loop:
  %p = phi i64 [ %arg, %entry ], [ %next, %loop ]
  %d = sub i64 %p, %arg
  %f = freeze i64 %d
  %eq = icmp eq i64 %f, 0
  %next = select i1 %eq, i64 %arg, i64 42
  br i1 %c, label %loop, label %exit

exit:
  ret i64 %p
}
)",
                                                 karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_poison, nullptr);
  EXPECT_EQ(mod_poison->prove_loop_invariants(), 0u);

  // 2b. `freeze(poison)` inside loop body must NOT be refined to `0` by InstCombine inside the probe!
  auto mod_freeze_poison = karyo::LiftedModule::from_ir(R"(
declare void @observe(i64)
define i64 @freeze_multi_use(i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = phi i64 [ 0, %entry ], [ %next, %loop ]
  %bad = shl i64 %p, 64
  %next = freeze i64 %bad
  call void @observe(i64 %next)
  call void @observe(i64 %p)
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %p
}
)",
                                                        karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_freeze_poison, nullptr);
  EXPECT_EQ(mod_freeze_poison->prove_loop_invariants(), 0u);

  // 3. Pre-loop dynamic addrspace(1) write clobbering Constant overlay -> MUST NOT fold!
  karyo::OverlayMap ov;
  ov.add_region(0x140005000ULL, u64_le(42ULL), karyo::MemoryMutability::Constant, "ro_val");
  auto mod_pre_store = karyo::LiftedModule::from_ir(R"(
define i64 @pre_store(ptr addrspace(1) %dyn, i1 %c) {
entry:
  store i64 999, ptr addrspace(1) %dyn, align 8
  br label %loop

loop:
  %p = phi i64 [ 42, %entry ], [ %v, %loop ]
  %v = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  br i1 %c, label %loop, label %exit

exit:
  ret i64 %p
}
)",
                                                    karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_pre_store, nullptr);
  EXPECT_EQ(mod_pre_store->prove_loop_invariants("", &ov), 0u);

  // 4. In-loop POST-load addrspace(1) store BEFORE backedge (static VA AND dynamic ptr) -> MUST NOT fold!
  auto mod_post_store_static = karyo::LiftedModule::from_ir(R"(
define i64 @post_store_static(i1 %c) {
entry:
  br label %loop

loop:
  %p = phi i64 [ 42, %entry ], [ %v, %loop ]
  %v = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  store i64 999, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  br i1 %c, label %loop, label %exit

exit:
  ret i64 %p
}
)",
                                                            karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_post_store_static, nullptr);
  EXPECT_EQ(mod_post_store_static->prove_loop_invariants("", &ov), 0u);
  // Even with `overlay_fold<trust_const=1>` in custom probe_pipeline, overlapping static-VA store MUST block!
  EXPECT_EQ(mod_post_store_static->prove_loop_invariants("overlay_fold<trust_const=1>", &ov), 0u);

  auto mod_post_store_dyn = karyo::LiftedModule::from_ir(R"(
define i64 @post_store_dyn(ptr addrspace(1) %dyn, i1 %c) {
entry:
  br label %loop

loop:
  %p = phi i64 [ 42, %entry ], [ %v, %loop ]
  %v = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  store i64 999, ptr addrspace(1) %dyn, align 8
  br i1 %c, label %loop, label %exit

exit:
  ret i64 %p
}
)",
                                                         karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_post_store_dyn, nullptr);
  EXPECT_EQ(mod_post_store_dyn->prove_loop_invariants("", &ov), 0u);

  // 5. Irreducible 2-entry loop -> 0 proved.
  auto mod_irred = karyo::LiftedModule::from_ir(R"(
define i64 @irred_loop(i1 %c) {
entry:
  br i1 %c, label %a, label %b

a:
  %pa = phi i64 [ 7, %entry ], [ %pb, %b ]
  br i1 %c, label %b, label %exit

b:
  %pb = phi i64 [ 7, %entry ], [ %pa, %a ]
  br i1 %c, label %a, label %exit

exit:
  %r = phi i64 [ %pa, %a ], [ %pb, %b ]
  ret i64 %r
}
)",
                                                karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_irred, nullptr);
  EXPECT_EQ(mod_irred->prove_loop_invariants(), 0u);

  // 6. Loop mutating alloca initialized in preheader -> 0 proved.
  auto mod_mem = karyo::LiftedModule::from_ir(R"(
define i64 @mem_mut(i1 %c) {
entry:
  %slot = alloca i64, align 8
  store i64 42, ptr %slot, align 8
  br label %loop

loop:
  %p = phi i64 [ 42, %entry ], [ %v, %loop ]
  %v = load i64, ptr %slot, align 8
  store i64 99, ptr %slot, align 8
  br i1 %c, label %loop, label %exit

exit:
  ret i64 %p
}
)",
                                              karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_mem, nullptr);
  EXPECT_EQ(mod_mem->prove_loop_invariants(), 0u);

  // 7. `max_loop_blocks` cap respected.
  auto mod_cap = karyo::LiftedModule::from_ir(R"(
define i64 @two_block_loop(i1 %c) {
entry:
  br label %hdr

hdr:
  %p = phi i64 [ 5, %entry ], [ %p.next, %body ]
  br label %body

body:
  %p.tmp = xor i64 %p, 9
  %p.next = xor i64 %p.tmp, 9
  br i1 %c, label %hdr, label %exit

exit:
  ret i64 %p
}
)",
                                              karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_cap, nullptr);
  EXPECT_EQ(mod_cap->prove_loop_invariants("", nullptr, /*max_loop_blocks=*/1), 0u);
  EXPECT_EQ(mod_cap->prove_loop_invariants("", nullptr, /*max_loop_blocks=*/2), 1u);
}

TEST(RegionSliceTest, AdversarialMetadataAliasMusttailAndContextIntrinsics) {
  std::string err;

  // 1. Cross-module ConstantAsMetadata (`!callees` / custom global MD) is stripped cleanly instead of corrupting bc.
  auto mod_md = karyo::LiftedModule::from_ir(R"(
@g = global i64 7
declare void @t1()
declare void @t2()

define i64 @with_global_md(i64 %x, ptr %fp) {
entry:
  br label %body
body:
  call void %fp(), !callees !0
  %y = add i64 %x, 1, !custom !1
  ret i64 %y
}

!0 = !{ptr @t1, ptr @t2}
!1 = !{ptr @g}
)",
                                             karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_md, nullptr);
  auto sliced_md = mod_md->extract_region({"body"});
  ASSERT_NE(sliced_md, nullptr);
  EXPECT_TRUE(sliced_md->verify(&err)) << err;
  EXPECT_EQ(sliced_md->to_ir_string().find("!callees"), std::string::npos);
  EXPECT_EQ(sliced_md->to_ir_string().find("!custom"), std::string::npos);

  // Also works inside a loop under `prove_loop_invariants` without crashing bitcode parse!
  auto mod_loop_md = karyo::LiftedModule::from_ir(R"(
declare void @t1()
declare void @t2()
define i64 @loop_callees(ptr %fp, i1 %c) {
entry:
  br label %loop
loop:
  %p = phi i64 [ 5, %entry ], [ %p.next, %loop ]
  call void %fp(), !callees !0
  %t = xor i64 %p, 3
  %p.next = xor i64 %t, 3
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %p
}
!0 = !{ptr @t1, ptr @t2}
)",
                                                  karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_loop_md, nullptr);
  EXPECT_EQ(mod_loop_md->prove_loop_invariants(), 1u);

  // 2. GlobalAlias to Function with mismatched FunctionType must not copy out-of-bounds param attrs.
  auto mod_alias = karyo::LiftedModule::from_ir(R"(
define i64 @caller() {
entry:
  br label %body
body:
  %r = call i64 @fn_alias()
  ret i64 %r
}

define i64 @helper_2args(i32 signext %a, ptr byval(i64) %b) {
entry:
  ret i64 0
}

@fn_alias = alias i64 (), ptr @helper_2args
)",
                                                karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_alias, nullptr);
  auto sliced_alias = mod_alias->extract_region({"body"});
  ASSERT_NE(sliced_alias, nullptr);
  EXPECT_TRUE(sliced_alias->verify(&err)) << err;

  // 3. `musttail` call in sliced region is downgraded to normal call and passes verification.
  auto mod_musttail = karyo::LiftedModule::from_ir(R"(
declare i64 @tail_callee(i64, i64)
define i64 @has_musttail(i64 %a, i64 %b) {
entry:
  br label %tail_exit
tail_exit:
  %r = musttail call i64 @tail_callee(i64 %a, i64 %b)
  ret i64 %r
}
)",
                                                   karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_musttail, nullptr);
  auto sliced_mt = mod_musttail->extract_region({"tail_exit"});
  ASSERT_NE(sliced_mt, nullptr);
  EXPECT_TRUE(sliced_mt->verify(&err)) << err;
  EXPECT_EQ(sliced_mt->to_ir_string().find("musttail call"), std::string::npos);

  // 4. Function-context-bound intrinsics (`va_start`, `localescape`) and `swifterror` fail closed with
  //    `std::invalid_argument` in `extract_region` and skip cleanly (0 proved, no throw) in `prove_loop_invariants`.
  auto mod_va = karyo::LiftedModule::from_ir(R"(
declare void @llvm.va_start.p0(ptr)
define i64 @vararg_loop(i64 %n, ...) {
entry:
  %ap = alloca [32 x i8], align 8
  br label %loop
loop:
  %p = phi i64 [ 9, %entry ], [ %p.next, %loop ]
  call void @llvm.va_start.p0(ptr %ap)
  %p.next = add i64 %p, 0
  %c = icmp ult i64 %p, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %p
}
)",
                                             karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_va, nullptr);
  EXPECT_THROW((void)mod_va->extract_region({"loop"}), std::invalid_argument);
  EXPECT_EQ(mod_va->prove_loop_invariants(), 0u);

  auto mod_swift = karyo::LiftedModule::from_ir(R"(
declare void @callee_swift(ptr swifterror)
define i64 @swift_loop(i1 %c) {
entry:
  %e = alloca swifterror ptr, align 8
  br label %loop
loop:
  %p = phi i64 [ 9, %entry ], [ %p.next, %loop ]
  call void @callee_swift(ptr swifterror %e)
  %p.next = add i64 %p, 0
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %p
}
)",
                                                karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_swift, nullptr);
  EXPECT_THROW((void)mod_swift->extract_region({"loop"}), std::invalid_argument);
  EXPECT_EQ(mod_swift->prove_loop_invariants(), 0u);

  auto mod_locesc = karyo::LiftedModule::from_ir(R"(
declare void @llvm.localescape(...)
define void @has_localescape() {
entry:
  %a = alloca i64, align 8
  call void (...) @llvm.localescape(ptr %a)
  ret void
}
)",
                                                 karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_locesc, nullptr);
  EXPECT_THROW((void)mod_locesc->extract_region({"entry"}), std::invalid_argument);
}

TEST(HoareLoopInvariantsTest, ReviewRound1SoundnessRegressionsAndX86Wrap) {
  // 1. Inner-loop `freeze(poison)` must NOT be hoisted or CSEd under `default<O2>`.
  auto mod_inner_fr = karyo::LiftedModule::from_ir(R"(
declare void @observe(i64)
define i64 @inner_loop_freeze_hoist(i64 %n) {
entry:
  br label %outer
outer:
  %op = phi i64 [ 0, %entry ], [ %op.next, %outer_latch ]
  br label %inner
inner:
  %ii = phi i64 [ 0, %outer ], [ %ii.next, %inner ]
  %prev = phi i64 [ 0, %outer ], [ %fr, %inner ]
  %bad = shl i64 1, 64
  %fr = freeze i64 %bad
  %ii.next = add i64 %ii, 1
  %ic = icmp ult i64 %ii.next, 2
  br i1 %ic, label %inner, label %outer_latch
outer_latch:
  %diff = xor i64 %prev, %fr
  call void @observe(i64 %diff)
  call void @observe(i64 %op)
  %op.next = add i64 %op, %diff
  %oc = icmp ult i64 %op, %n
  br i1 %oc, label %outer, label %exit
exit:
  ret i64 %op
}
)",
                                                   karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_inner_fr, nullptr);
  EXPECT_EQ(mod_inner_fr->prove_loop_invariants("default<O2>"), 0u);

  // 2. Stale `TargetWriteSummary` across outer->inner committed loops under `trust_const=1`:
  //    outer proves `%ptr_va == 0x140005000`, exposing a static-VA store in `inner`; `inner` MUST NOT fold `%p`!
  karyo::OverlayMap ov;
  ov.add_region(0x140005000ULL, u64_le(42ULL), karyo::MemoryMutability::Constant, "ro_val");
  auto mod_stale_tws = karyo::LiftedModule::from_ir(R"(
define i64 @stale_tws(i64 %n, i64 %m) {
entry:
  br label %outer
outer:
  %oi = phi i64 [ 0, %entry ], [ %oi.next, %outer_latch ]
  %ptr_va = phi i64 [ 5368729600, %entry ], [ %ptr_va.next, %outer_latch ]
  %ptr_va.tmp = xor i64 %ptr_va, 123
  %ptr_va.next = xor i64 %ptr_va.tmp, 123
  br label %inner
inner:
  %ii = phi i64 [ 0, %outer ], [ %ii.next, %inner ]
  %p = phi i64 [ 42, %outer ], [ %v, %inner ]
  %v = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  %wp = inttoptr i64 %ptr_va to ptr addrspace(1)
  store i64 999, ptr addrspace(1) %wp, align 8
  %ii.next = add i64 %ii, 1
  %ic = icmp ult i64 %ii.next, %m
  br i1 %ic, label %inner, label %outer_latch
outer_latch:
  %oi.next = add i64 %oi, 1
  %oc = icmp ult i64 %oi.next, %n
  br i1 %oc, label %outer, label %exit
exit:
  ret i64 %p
}
)",
                                                    karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_stale_tws, nullptr);
  EXPECT_EQ(
      mod_stale_tws->prove_loop_invariants("overlay_fold<trust_const=1>,function(instcombine<max-iterations=4>)", &ov),
      1u);
  EXPECT_NE(mod_stale_tws->to_ir_string().find("%p = phi"), std::string::npos);

  // 3. In-loop dynamic store whose address folds to overlapping static VA under inductive hypothesis (`trust_const=1`):
  //    ONLY `%idx` may be proved; `%p` MUST NOT be proved!
  auto mod_intra_store = karyo::LiftedModule::from_ir(R"(
define i64 @intra_const_store(i1 %c) {
entry:
  br label %loop
loop:
  %idx = phi i64 [ 0, %entry ], [ %idx, %loop ]
  %p = phi i64 [ 42, %entry ], [ %v, %loop ]
  %v = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  %addr = add i64 5368729600, %idx
  %wp = inttoptr i64 %addr to ptr addrspace(1)
  store i64 999, ptr addrspace(1) %wp, align 8
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %p
}
)",
                                                      karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_intra_store, nullptr);
  EXPECT_EQ(mod_intra_store->prove_loop_invariants(
                "overlay_fold<trust_const=1>,function(instcombine<max-iterations=4>)", &ov),
            1u);
  EXPECT_NE(mod_intra_store->to_ir_string().find("%p = phi"), std::string::npos);
  EXPECT_EQ(mod_intra_store->to_ir_string().find("%idx = phi"), std::string::npos);

  // 4. Arch::X86 (32-bit) positive + 32-bit wraparound static store clobbering Constant overlay at VA 0x0.
  karyo::OverlayMap ov32;
  ov32.add_region(0x00000000ULL, {0x2A, 0x00, 0x00, 0x00}, karyo::MemoryMutability::Constant, "zero_page");
  ov32.add_region(0x00405000ULL, {0x78, 0x56, 0x34, 0x12}, karyo::MemoryMutability::Constant, "ro32");

  // 4a. Clean x86-32 overlay invariant proves cleanly.
  auto mod_x86_ok = karyo::LiftedModule::from_ir(R"(
define i32 @x86_ok(i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %k = phi i32 [ 305419896, %entry ], [ %k.next, %loop ]
  %v = load i32, ptr addrspace(1) inttoptr (i32 4214784 to ptr addrspace(1)), align 4
  %d = xor i32 %k, %v
  %k.next = add i32 %d, 305419896
  %i.next = add i32 %i, 1
  %c = icmp ult i32 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i32 %k
}
)",
                                                 karyo::Arch::X86, 0x00401000ULL);
  ASSERT_NE(mod_x86_ok, nullptr);
  EXPECT_EQ(mod_x86_ok->prove_loop_invariants("", &ov32), 1u);

  // 4b. x86-32 4-byte store at 0xFFFFFFFE wraps around to bytes [0x0, 0x1], clobbering VA 0x0 -> MUST NOT fold!
  auto mod_x86_wrap = karyo::LiftedModule::from_ir(R"(
define i32 @x86_wrap(i1 %c) {
entry:
  br label %loop
loop:
  %p = phi i32 [ 42, %entry ], [ %v, %loop ]
  %v = load i32, ptr addrspace(1) inttoptr (i32 0 to ptr addrspace(1)), align 1
  store i32 999, ptr addrspace(1) inttoptr (i32 -2 to ptr addrspace(1)), align 1
  br i1 %c, label %loop, label %exit
exit:
  ret i32 %p
}
)",
                                                   karyo::Arch::X86, 0x00401000ULL);
  ASSERT_NE(mod_x86_wrap, nullptr);
  EXPECT_EQ(mod_x86_wrap->prove_loop_invariants("overlay_fold<trust_const=1>", &ov32), 0u);
}

TEST(HoareLoopInvariantsTest, AllocaPreservingProbeAndAliasSoundness) {
  // 1. Positive: loop-carried constant invariant spilled/reloaded through static entry `%karyo_cstack`
  //    alloca (with `ptrtoint` in entry, matching real Karyo-lifted IR).
  auto mod_spill = karyo::LiftedModule::from_ir(R"(
define i64 @spill_const_inv(i64 %n) {
entry:
  %karyo_cstack = alloca [1024 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %k = phi i64 [ 4660, %entry ], [ %k.next, %loop ]
  %sp_inv = phi i64 [ %base, %entry ], [ %sp.next, %loop ]
  %slot = getelementptr i8, ptr %karyo_cstack, i64 64
  %slot2 = getelementptr i8, ptr %karyo_cstack, i64 72
  store i64 %k, ptr %slot, align 8
  store i64 %sp_inv, ptr %slot2, align 8
  %k.next = load i64, ptr %slot, align 8
  %sp.next = load i64, ptr %slot2, align 8
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  %res = add i64 %k, %sp_inv
  ret i64 %res
}
)",
                                                karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_spill, nullptr);
  EXPECT_EQ(mod_spill->prove_loop_invariants(), 2u) << mod_spill->to_ir_string();
  std::string err;
  ASSERT_TRUE(mod_spill->verify(&err)) << err;
  const std::string spill_ir = mod_spill->to_ir_string();
  EXPECT_EQ(spill_ir.find("%k = phi"), std::string::npos) << spill_ir;
  EXPECT_EQ(spill_ir.find("%sp_inv = phi"), std::string::npos) << spill_ir;

  // 2. Negative: unstored alloca offset MUST remain havoc'd by `clobber_range` (never folded to undef/const).
  auto mod_unstored = karyo::LiftedModule::from_ir(R"(
define i64 @unstored_slot(i64 %n) {
entry:
  %karyo_cstack = alloca [1024 x i8], align 16
  %slot = getelementptr i8, ptr %karyo_cstack, i64 128
  store i64 7, ptr %slot, align 8
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %k = phi i64 [ 42, %entry ], [ %v, %loop ]
  %p = getelementptr i8, ptr %karyo_cstack, i64 128
  %v = load i64, ptr %p, align 8
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %k
}
)",
                                                   karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_unstored, nullptr);
  EXPECT_EQ(mod_unstored->prove_loop_invariants(), 0u) << mod_unstored->to_ir_string();

  // 3. Negative: aliased dynamic-offset live-in pointer derived from `%karyo_cstack` MUST fail closed.
  auto mod_alias = karyo::LiftedModule::from_ir(R"(
define i64 @aliased_live_in_ptr(i64 %n, i64 %off) {
entry:
  %karyo_cstack = alloca [1024 x i8], align 16
  %dyn_p = getelementptr i8, ptr %karyo_cstack, i64 %off
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %k = phi i64 [ 42, %entry ], [ %k.next, %loop ]
  %slot = getelementptr i8, ptr %karyo_cstack, i64 64
  store i64 %k, ptr %slot, align 8
  store i64 999, ptr %dyn_p, align 8
  %k.next = load i64, ptr %slot, align 8
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %k
}
)",
                                                karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_alias, nullptr);
  EXPECT_EQ(mod_alias->prove_loop_invariants(), 0u) << mod_alias->to_ir_string();

  // 4. Negative: pre-loop memory-escaped alloca clobbered by opaque external call inside loop MUST fail closed.
  auto mod_mem_esc = karyo::LiftedModule::from_ir(R"(
declare void @escape_ptr(ptr)
declare void @clobber_escaped()
define i64 @pre_loop_mem_escaped(i64 %n) {
entry:
  %karyo_cstack = alloca [1024 x i8], align 16
  call void @escape_ptr(ptr %karyo_cstack)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %k = phi i64 [ 42, %entry ], [ %k.next, %loop ]
  %slot = getelementptr i8, ptr %karyo_cstack, i64 64
  store i64 %k, ptr %slot, align 8
  call void @clobber_escaped()
  %k.next = load i64, ptr %slot, align 8
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %k
}
)",
                                                  karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_mem_esc, nullptr);
  EXPECT_EQ(mod_mem_esc->prove_loop_invariants(), 0u) << mod_mem_esc->to_ir_string();

  // 5. Negative: pre-loop integer live-in `%rsp0 = add (ptrtoint %stk), 0` converted to `inttoptr` inside loop.
  auto mod_int_live_in = karyo::LiftedModule::from_ir(R"(
define i64 @int_live_in_alias(i64 %n) {
entry:
  %stk = alloca [256 x i8], align 16
  %p2i = ptrtoint ptr %stk to i64
  %rsp0 = add i64 %p2i, 0
  br label %header
header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %header ]
  %inv = phi i64 [ 42, %entry ], [ %next, %header ]
  store i64 %inv, ptr %stk, align 8
  %slot = inttoptr i64 %rsp0 to ptr addrspace(1)
  store i64 99, ptr addrspace(1) %slot, align 8
  %next = load i64, ptr %stk, align 8
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %header, label %exit
exit:
  ret i64 %inv
}
)",
                                                      karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_int_live_in, nullptr);
  EXPECT_EQ(mod_int_live_in->prove_loop_invariants(), 0u) << mod_int_live_in->to_ir_string();

  // 6. Negative: pre-loop self-store of `ptrtoint %stk` reloaded and dereferenced via `inttoptr` inside loop.
  auto mod_self_store = karyo::LiftedModule::from_ir(R"(
define i64 @self_store_p2i_alias(i64 %n) {
entry:
  %stk = alloca [64 x i8], align 8
  %p2i = ptrtoint ptr %stk to i64
  %p8 = getelementptr i8, ptr %stk, i64 8
  store i64 %p2i, ptr %p8, align 8
  br label %header
header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %header ]
  %inv = phi i64 [ 42, %entry ], [ %next, %header ]
  store i64 %inv, ptr %stk, align 8
  %p8_in = getelementptr i8, ptr %stk, i64 8
  %r = load i64, ptr %p8_in, align 8
  %slot = inttoptr i64 %r to ptr addrspace(1)
  store i64 99, ptr addrspace(1) %slot, align 8
  %next = load i64, ptr %stk, align 8
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %header, label %exit
exit:
  ret i64 %inv
}
)",
                                                     karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_self_store, nullptr);
  EXPECT_EQ(mod_self_store->prove_loop_invariants(), 0u) << mod_self_store->to_ir_string();

  // 7. Negative: pre-loop `icmp eq %p2i, 65536` exposes address bits while `%p2i` is ALSO a direct live-in;
  //    in-loop store to `inttoptr 65536` aliases `%stk[0]` and MUST NOT fold `%inv` to 42!
  auto mod_bits_exp_p2i = karyo::LiftedModule::from_ir(R"(
define i64 @bits_exposed_with_live_p2i(i64 %n) {
entry:
  %stk = alloca [64 x i8], align 8
  %p2i = ptrtoint ptr %stk to i64
  %eq = icmp eq i64 %p2i, 65536
  br i1 %eq, label %header, label %other
other:
  ret i64 0
header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %header ]
  %inv = phi i64 [ 42, %entry ], [ %next, %header ]
  store i64 %inv, ptr %stk, align 8
  %d = add i64 %p2i, 16
  %pd = inttoptr i64 %d to ptr addrspace(1)
  store i64 7, ptr addrspace(1) %pd, align 8
  %pq = inttoptr i64 65536 to ptr addrspace(1)
  store i64 99, ptr addrspace(1) %pq, align 8
  %next = load i64, ptr %stk, align 8
  %i.next = add i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %header, label %exit
exit:
  ret i64 %inv
}
)",
                                                       karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_bits_exp_p2i, nullptr);
  EXPECT_EQ(mod_bits_exp_p2i->prove_loop_invariants(), 0u) << mod_bits_exp_p2i->to_ir_string();
}

}  // namespace
