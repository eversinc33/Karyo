#include <gtest/gtest.h>

#include <karyo/func_summary.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include <cstdint>
#include <string>

namespace {

void expect_smt_equiv(const std::string& orig_ir, const karyo::LiftedModule& opt,
                      karyo::Arch arch = karyo::Arch::X86_64) {
  auto orig = karyo::LiftedModule::from_ir(orig_ir, arch, arch == karyo::Arch::X86 ? 0x00401000ULL : 0x140001000ULL);
  ASSERT_NE(orig, nullptr);
  karyo::EquivOptions opts;
  opts.timeout_ms = 10000;
  const auto eq = karyo::SmtEngine::verify_equiv(*orig, opt, opts);
  EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT IR:\n" << opt.to_ir_string();
}

uint64_t splitmix_step(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

TEST(GeneralPassUpgradesTest, NarrowDomainIcmpInversionPositiveAndEquiv) {
  const uint64_t h_z42 = splitmix_step(42ULL);
  const uint64_t h_sneg3 = splitmix_step(static_cast<uint64_t>(static_cast<int64_t>(-3)));
  // Sparse mask 0x155 (popcount 5 -> 32 values), witness 0x111 (subset of 0x155).
  const uint64_t w_mask = 0x111ULL;
  const uint64_t h_mask = ((w_mask * 0x9e3779b97f4a7c15ULL) ^ ((w_mask * 0x9e3779b97f4a7c15ULL) >> 17)) + 0x1234ULL;

  auto inner_byte_mix = [](uint64_t v) -> uint64_t {
    uint64_t m = v * 0x9e3779b97f4a7c15ULL;
    uint64_t b = (m >> 8) & 0xFFULL;
    return (m ^ b) + 7ULL;
  };
  const uint64_t h_inner = inner_byte_mix(77ULL);

  const std::string ir = R"(
declare i64 @llvm.fshl.i64(i64, i64, i64)

define i64 @narrow_domain_all(i8 %b, i8 %sb, i64 %x) {
entry:
  %z = zext i8 %b to i64
  %a0 = add i64 %z, -7046029254386353131
  %s0 = lshr i64 %a0, 30
  %x0 = xor i64 %a0, %s0
  %m0 = mul i64 %x0, -4658895280553007687
  %s1 = lshr i64 %m0, 27
  %x1 = xor i64 %m0, %s1
  %m1 = mul i64 %x1, -7723592293110705685
  %s2 = lshr i64 %m1, 31
  %hz = xor i64 %m1, %s2
  %cz = icmp eq i64 %hz, )" +
                         std::to_string(static_cast<int64_t>(h_z42)) + R"(

  %even = mul i64 %z, 2
  %never = icmp eq i64 %even, 3
  %never_ne = icmp ne i64 %even, 3
  %zrot = call i64 @llvm.fshl.i64(i64 %z, i64 %z, i64 5)
  %always_zero = xor i64 %zrot, %zrot
  %taut = icmp eq i64 %always_zero, 0

  %s = sext i8 %sb to i64
  %sa0 = add i64 %s, -7046029254386353131
  %sr0 = lshr i64 %sa0, 30
  %sx0 = xor i64 %sa0, %sr0
  %sm0 = mul i64 %sx0, -4658895280553007687
  %sr1 = lshr i64 %sm0, 27
  %sx1 = xor i64 %sm0, %sr1
  %sm1 = mul i64 %sx1, -7723592293110705685
  %sr2 = lshr i64 %sm1, 31
  %hs = xor i64 %sm1, %sr2
  %cs = icmp ne i64 )" + std::to_string(static_cast<int64_t>(h_sneg3)) +
                         R"(, %hs

  %m = and i64 %x, 341
  %p = mul i64 %m, -7046029254386353131
  %sh = lshr i64 %p, 17
  %xr = xor i64 %p, %sh
  %hm = add i64 %xr, 4660
  %cm = icmp eq i64 %hm, )" +
                         std::to_string(static_cast<int64_t>(h_mask)) + R"(

  %im = mul i64 %z, -7046029254386353131
  %ish = lshr i64 %im, 8
  %ib = and i64 %ish, 255
  %ixr = xor i64 %im, %ib
  %ih = add i64 %ixr, 7
  %ci = icmp eq i64 %ih, )" +
                         std::to_string(static_cast<int64_t>(h_inner)) + R"(

  %r0 = zext i1 %cz to i64
  %r1 = zext i1 %never to i64
  %r2 = zext i1 %never_ne to i64
  %r3 = zext i1 %taut to i64
  %r4 = zext i1 %cs to i64
  %r5 = zext i1 %cm to i64
  %r6 = zext i1 %ci to i64
  %o0 = add i64 %r0, %r1
  %o1 = add i64 %o0, %r2
  %o2 = add i64 %o1, %r3
  %o3 = add i64 %o2, %r4
  %o4 = add i64 %o3, %r5
  %o5 = add i64 %o4, %r6
  ret i64 %o5
}
)";

  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  EXPECT_GE(karyo::passes::propagate_branch_conditions(mod->module()), 7u);
  std::string err;
  ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

  const std::string out = mod->to_ir_string();
  EXPECT_NE(out.find("icmp eq i64 %z, 42"), std::string::npos) << out;
  EXPECT_NE(out.find("icmp ne i64 %s, -3"), std::string::npos) << out;
  EXPECT_NE(out.find("icmp eq i64 %m, 273"), std::string::npos) << out;
  EXPECT_NE(out.find("icmp eq i64 %z, 77"), std::string::npos) << out;
  EXPECT_EQ(out.find("icmp eq i64 %even, 3"), std::string::npos) << out;
  EXPECT_EQ(out.find("icmp ne i64 %even, 3"), std::string::npos) << out;
  EXPECT_EQ(out.find("icmp eq i64 %always_zero, 0"), std::string::npos) << out;

  // Idempotent on second run.
  EXPECT_EQ(karyo::passes::propagate_branch_conditions(mod->module()), 0u);
  expect_smt_equiv(ir, *mod);
}

TEST(GeneralPassUpgradesTest, NarrowDomainIcmpInversionNegativeSoundnessGuards) {
  const std::string ir_neg = R"(
declare i64 @llvm.ctlz.i64(i64, i1 immarg)

define i1 @multi_leaf(i8 %a, i8 %b) {
entry:
  %za = zext i8 %a to i64
  %zb = zext i8 %b to i64
  %s = add i64 %za, %zb
  %c = icmp eq i64 %s, 999
  ret i1 %c
}

define i1 @udiv_rejected(i8 %a) {
entry:
  %z = zext i8 %a to i64
  %d = udiv i64 %z, 3
  %c = icmp eq i64 %d, 999
  ret i1 %c
}

define i1 @freeze_rejected(i8 %a) {
entry:
  %z = zext i8 %a to i64
  %fz = freeze i64 %z
  %m = mul i64 %fz, 3
  %c = icmp eq i64 %m, 999
  ret i1 %c
}

define i1 @popcount_gt_8_rejected(i64 %x) {
entry:
  %m = and i64 %x, 511
  %p = mul i64 %m, 2
  %c = icmp eq i64 %p, 3
  ret i1 %c
}

define i1 @poison_flag_overflow_rejected(i8 %a) {
entry:
  %z = zext i8 %a to i64
  %sub = sub nuw i64 %z, 1
  %c = icmp eq i64 %sub, 10
  ret i1 %c
}

define i1 @ctlz_poison_flag_rejected(i8 %a) {
entry:
  %z = zext i8 %a to i64
  %lz = call i64 @llvm.ctlz.i64(i64 %z, i1 true)
  %c = icmp eq i64 %lz, 60
  ret i1 %c
}

define i1 @select_const_cond_rejected(i8 %a) {
entry:
  %z = zext i8 %a to i64
  %bad = sub nuw i64 %z, 1
  %const_c = icmp eq i64 0, 1
  %s = select i1 %const_c, i64 %bad, i64 %z
  %c = icmp eq i64 %s, 10
  ret i1 %c
}
)";

  auto mod = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  EXPECT_EQ(karyo::passes::propagate_branch_conditions(mod->module()), 0u) << mod->to_ir_string();
  std::string err;
  ASSERT_TRUE(mod->verify(&err)) << err;
}

TEST(GeneralPassUpgradesTest, EqualitySelectPartialFoldingAndImpliedEqLogic) {
  // 1. Depth-3 partial select arm folding without mutating shared IR or copying poison flags.
  {
    const std::string ir_flags = R"(
define i64 @select_depth3_partial_and_shared(i64 noundef %x, i64 %base, i64 %y, i64 %z) {
entry:
  %eq = icmp eq i64 %x, 5
  %fx = mul i64 %x, 11
  %t1 = add nsw i64 %base, %fx
  %t2 = sub nuw i64 %t1, %y
  %t3 = xor i64 %t2, %z
  %sel = select i1 %eq, i64 %t3, i64 999
  %sel_full = select i1 %eq, i64 %fx, i64 33
  %o0 = add i64 %sel, %sel_full
  %o1 = add i64 %o0, %t1
  ret i64 %o1
}
)";
    auto mod_f = karyo::LiftedModule::from_ir(ir_flags, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_f, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(mod_f->module()), 0u);
    std::string err;
    ASSERT_TRUE(mod_f->verify(&err)) << err << "\n" << mod_f->to_ir_string();
    const std::string out = mod_f->to_ir_string();
    EXPECT_NE(out.find("%t1 = add nsw i64 %base, %fx"), std::string::npos) << out;
    EXPECT_NE(out.find("add i64 %base, 55"), std::string::npos) << out;
    EXPECT_EQ(out.find("bcp.part = add nsw"), std::string::npos) << out;
    EXPECT_EQ(out.find("bcp.part = sub nuw"), std::string::npos) << out;
    EXPECT_NE(out.find("select i1 %eq, i64 55, i64 33"), std::string::npos) << out;
    EXPECT_EQ(karyo::passes::propagate_branch_conditions(mod_f->module()), 0u);

    const std::string ir_eq = R"(
define i64 @select_depth3_equiv(i64 noundef %x, i64 %base, i64 %y, i64 %z) {
entry:
  %eq = icmp eq i64 %x, 5
  %fx = mul i64 %x, 11
  %t1 = add i64 %base, %fx
  %t2 = sub i64 %t1, %y
  %t3 = xor i64 %t2, %z
  %sel = select i1 %eq, i64 %t3, i64 999
  %sel_full = select i1 %eq, i64 %fx, i64 33
  %o0 = add i64 %sel, %sel_full
  %o1 = add i64 %o0, %t1
  ret i64 %o1
}
)";
    auto mod_e = karyo::LiftedModule::from_ir(ir_eq, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_e, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(mod_e->module()), 0u);
    ASSERT_TRUE(mod_e->verify(&err)) << err;
    expect_smt_equiv(ir_eq, *mod_e);
  }

  // 2. All 3 implied-equality forms: and/or i1 (including non-noundef feeding branch), logical select, widened zext.
  {
    const std::string ir_br = R"(
define i64 @implied_eq_branch(i64 %x) {
entry:
  %ca1 = icmp eq i64 %x, 7
  %m1 = mul i64 %x, 13
  %h1 = add i64 %m1, 5
  %cb1 = icmp eq i64 %h1, 96
  %and1 = and i1 %cb1, %ca1
  br i1 %and1, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 0
}
)";
    auto mod_br = karyo::LiftedModule::from_ir(ir_br, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_br, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(mod_br->module()), 0u);
    std::string err;
    ASSERT_TRUE(mod_br->verify(&err)) << err << "\n" << mod_br->to_ir_string();
    EXPECT_EQ(mod_br->to_ir_string().find("%and1 = and"), std::string::npos) << mod_br->to_ir_string();
    EXPECT_NE(mod_br->to_ir_string().find("br i1 %ca1"), std::string::npos) << mod_br->to_ir_string();
    EXPECT_EQ(karyo::passes::propagate_branch_conditions(mod_br->module()), 0u);
    expect_smt_equiv(ir_br, *mod_br);
  }

  {
    const std::string ir_sl = R"(
define i64 @implied_eq_straight_line(i64 noundef %nx, i64 %uy) {
entry:
  %une = icmp ne i64 %uy, 7
  %um = mul i64 %uy, 13
  %uh = add i64 %um, 5
  %unb = icmp ne i64 %uh, 96
  %or1 = or i1 %une, %unb

  %ca2 = icmp eq i64 %nx, 9
  %m2 = mul i64 %nx, 17
  %h2 = xor i64 %m2, 3
  %cb2 = icmp eq i64 %h2, 154
  %ls_s0 = select i1 %ca2, i1 %cb2, i1 false
  %ls_s1 = select i1 %cb2, i1 %ca2, i1 false

  %ne2 = icmp ne i64 %nx, 9
  %nb2 = icmp ne i64 %h2, 154
  %lo_s1 = select i1 %nb2, i1 true, i1 %ne2

  %z_ca = zext i1 %ca2 to i64
  %z_cb = zext i1 %cb2 to i64
  %wand = and i64 %z_cb, %z_ca

  %z_ne = zext i1 %ne2 to i64
  %z_nb = zext i1 %nb2 to i64
  %wor = or i64 %z_nb, %z_ne

  %a0 = zext i1 %or1 to i64
  %a1 = zext i1 %ls_s0 to i64
  %a2 = zext i1 %ls_s1 to i64
  %a3 = zext i1 %lo_s1 to i64
  %s0 = add i64 %a0, %a1
  %s1 = add i64 %s0, %a2
  %s2 = add i64 %s1, %a3
  %s3 = add i64 %s2, %wand
  %s4 = add i64 %s3, %wor
  ret i64 %s4
}
)";
    auto mod_sl = karyo::LiftedModule::from_ir(ir_sl, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_sl, nullptr);
    EXPECT_GE(karyo::passes::propagate_branch_conditions(mod_sl->module()), 6u);
    std::string err;
    ASSERT_TRUE(mod_sl->verify(&err)) << err << "\n" << mod_sl->to_ir_string();
    const std::string out = mod_sl->to_ir_string();
    EXPECT_EQ(out.find("%or1 = or"), std::string::npos) << out;
    EXPECT_EQ(out.find("%ls_s0 = select"), std::string::npos) << out;
    EXPECT_EQ(out.find("%ls_s1 = select"), std::string::npos) << out;
    EXPECT_EQ(out.find("%lo_s1 = select"), std::string::npos) << out;
    EXPECT_EQ(out.find("%wand = and"), std::string::npos) << out;
    EXPECT_EQ(out.find("%wor = or"), std::string::npos) << out;
    EXPECT_EQ(karyo::passes::propagate_branch_conditions(mod_sl->module()), 0u);
    expect_smt_equiv(ir_sl, *mod_sl);
  }

  // 3. Negative Alive2 guards: logical select with freeze/poison, external undef observers.
  const std::string ir_neg = R"(
declare void @obs_i1(i1)
declare void @obs_i64(i64)

define i1 @logical_select_side1_freeze_poison_and(i64 %x) {
entry:
  %fx = freeze i64 %x
  %cb = icmp eq i64 %fx, 5
  %ca = icmp eq i64 %x, 5
  %r = select i1 %cb, i1 %ca, i1 false
  ret i1 %r
}

define i1 @logical_select_side1_freeze_poison_or(i64 %x) {
entry:
  %fx = freeze i64 %x
  %cb = icmp ne i64 %fx, 5
  %ca = icmp ne i64 %x, 5
  %r = select i1 %cb, i1 true, i1 %ca
  ret i1 %r
}

define i1 @and_ext_observed_undef_guard(i64 %x) {
entry:
  %ca = icmp eq i64 %x, 5
  %h = mul i64 %x, 3
  %cb = icmp eq i64 %h, 15
  call void @obs_i1(i1 %cb)
  %r = and i1 %ca, %cb
  ret i1 %r
}

define i64 @partial_fold_ext_observed_undef_guard(i64 %x, i64 %base) {
entry:
  %eq = icmp eq i64 %x, 5
  %h = add i64 %x, 10
  call void @obs_i64(i64 %h)
  %t = add i64 %base, %h
  %s = select i1 %eq, i64 %t, i64 99
  ret i64 %s
}
)";
  auto neg_mod = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(neg_mod, nullptr);
  EXPECT_EQ(karyo::passes::propagate_branch_conditions(neg_mod->module()), 0u) << neg_mod->to_ir_string();
  std::string err;
  ASSERT_TRUE(neg_mod->verify(&err)) << err;

  // Logical select Side 0 with potentially-undef condition and frozen arm MUST NOT replace
  // `%r` with `%ca` (arm folding `%cb` -> `true` while retaining `select` is sound).
  const std::string ir_s0_neg = R"(
define i1 @logical_select_side0_freeze_undef(i64 %x) {
entry:
  %ca = icmp eq i64 %x, 5
  %fx = freeze i64 %x
  %cb = icmp eq i64 %fx, 5
  %r = select i1 %ca, i1 %cb, i1 false
  ret i1 %r
}
)";
  auto s0_mod = karyo::LiftedModule::from_ir(ir_s0_neg, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(s0_mod, nullptr);
  karyo::passes::propagate_branch_conditions(s0_mod->module());
  ASSERT_TRUE(s0_mod->verify(&err)) << err;
  EXPECT_NE(s0_mod->to_ir_string().find("ret i1 %r"), std::string::npos) << s0_mod->to_ir_string();
  EXPECT_EQ(s0_mod->to_ir_string().find("ret i1 %ca"), std::string::npos) << s0_mod->to_ir_string();
}

TEST(GeneralPassUpgradesTest, LowerDeadSinkStoresPositiveAndNegativeGuards) {
  const std::string ir_pos = R"(
define i64 @sink_single_and_multislot(i1 %cond, i1 noundef %ncond, i64 %v1, i64 %v2, i64 %init) {
entry:
  %real = alloca i64, align 8
  %dead = alloca i64, align 8
  %multi = alloca [16 x i8], align 8
  store i64 %init, ptr %real, align 8
  store i64 %init, ptr %multi, align 8

  %p1 = select i1 %cond, ptr %real, ptr %dead
  store i64 %v1, ptr %p1, align 8

  %dead_slice = getelementptr inbounds i8, ptr %multi, i64 8
  %p2 = select i1 %ncond, ptr %dead_slice, ptr %real
  store i64 %v2, ptr %p2, align 8

  %p3 = select i1 %cond, ptr %dead, ptr %dead_slice
  store i64 %v1, ptr %p3, align 8

  %r_real = load i64, ptr %real, align 8
  %r_live = load i64, ptr %multi, align 8
  %sum = add i64 %r_real, %r_live
  ret i64 %sum
}
)";

  auto mod = karyo::LiftedModule::from_ir(ir_pos, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  EXPECT_EQ(karyo::passes::propagate_branch_conditions(mod->module()), 3u);
  std::string err;
  ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

  const std::string out = mod->to_ir_string();
  EXPECT_NE(out.find("freeze i1 %cond"), std::string::npos) << out;
  EXPECT_EQ(out.find("freeze i1 %ncond"), std::string::npos) << out;
  EXPECT_EQ(out.find("select i1 %cond, ptr %real, ptr %dead"), std::string::npos) << out;
  EXPECT_EQ(out.find("select i1 %ncond, ptr %dead_slice, ptr %real"), std::string::npos) << out;
  EXPECT_EQ(out.find("select i1 %cond, ptr %dead, ptr %dead_slice"), std::string::npos) << out;
  EXPECT_NE(out.find("store i64 %v1, ptr %real, align 8"), std::string::npos) << out;
  EXPECT_NE(out.find("store i64 %v2, ptr %real, align 8"), std::string::npos) << out;
  EXPECT_EQ(karyo::passes::propagate_branch_conditions(mod->module()), 0u);
  expect_smt_equiv(ir_pos, *mod);

  // x86-32 multi-slot GEP offset test.
  const std::string ir_pos32 = R"(
define i32 @sink_x86_32(i1 noundef %c, i32 %v, i32 %init) {
entry:
  %real = alloca i32, align 4
  %multi = alloca [8 x i8], align 4
  store i32 %init, ptr %real, align 4
  store i32 %init, ptr %multi, align 4
  %dead_hi = getelementptr inbounds i8, ptr %multi, i32 4
  %p = select i1 %c, ptr %real, ptr %dead_hi
  store i32 %v, ptr %p, align 4
  %a = load i32, ptr %real, align 4
  %b = load i32, ptr %multi, align 4
  %s = add i32 %a, %b
  ret i32 %s
}
)";
  auto mod32 = karyo::LiftedModule::from_ir(ir_pos32, karyo::Arch::X86, 0x00401000ULL);
  ASSERT_NE(mod32, nullptr);
  EXPECT_EQ(karyo::passes::propagate_branch_conditions(mod32->module()), 1u);
  ASSERT_TRUE(mod32->verify(&err)) << err;
  expect_smt_equiv(ir_pos32, *mod32, karyo::Arch::X86);

  // Negative soundness guards.
  const std::string ir_neg = R"(
declare void @ext_use(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
declare void @karyo.intrinsic.clobber_range(ptr, i64)

define i64 @neg_escaped_call(i1 noundef %c, ptr %real, i64 %v) {
entry:
  %dead = alloca i64, align 8
  call void @ext_use(ptr %dead)
  %p = select i1 %c, ptr %real, ptr %dead
  store i64 %v, ptr %p, align 8
  ret i64 0
}

define i64 @neg_escaped_ptrtoint(i1 noundef %c, ptr %real, i64 %v) {
entry:
  %dead = alloca i64, align 8
  %pi = ptrtoint ptr %dead to i64
  %p = select i1 %c, ptr %real, ptr %dead
  store i64 %v, ptr %p, align 8
  ret i64 %pi
}

define i64 @neg_overlapping_load(i1 noundef %c, ptr %real, i64 %v) {
entry:
  %buf = alloca [16 x i8], align 8
  %off4 = getelementptr inbounds i8, ptr %buf, i64 4
  %p = select i1 %c, ptr %real, ptr %off4
  store i64 %v, ptr %p, align 4
  %ld = load i64, ptr %buf, align 8
  ret i64 %ld
}

define i8 @neg_dynamic_load(i1 noundef %c, ptr %real, i64 %v, i64 %idx) {
entry:
  %buf = alloca [16 x i8], align 8
  %off8 = getelementptr inbounds i8, ptr %buf, i64 8
  %p = select i1 %c, ptr %real, ptr %off8
  store i64 %v, ptr %p, align 8
  %dptr = getelementptr i8, ptr %buf, i64 %idx
  %ld = load i8, ptr %dptr, align 1
  ret i8 %ld
}

define void @neg_volatile_and_atomic(i1 noundef %c, ptr %real, i64 %v) {
entry:
  %dead1 = alloca i64, align 8
  %dead2 = alloca i64, align 8
  %p1 = select i1 %c, ptr %real, ptr %dead1
  store volatile i64 %v, ptr %p1, align 8
  %p2 = select i1 %c, ptr %real, ptr %dead2
  store atomic i64 %v, ptr %p2 seq_cst, align 8
  ret void
}

define void @neg_memcpy_reader(i1 noundef %c, ptr %real, ptr %dst, i64 %v) {
entry:
  %dead = alloca i64, align 8
  %p = select i1 %c, ptr %real, ptr %dead
  store i64 %v, ptr %p, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %dead, i64 8, i1 false)
  ret void
}

define void @neg_oob_and_clobber_range(i1 noundef %c, ptr %real, i64 %v) {
entry:
  %small = alloca i32, align 4
  %p1 = select i1 %c, ptr %real, ptr %small
  store i64 %v, ptr %p1, align 4

  %cbuf = alloca [16 x i8], align 8
  %off8 = getelementptr inbounds i8, ptr %cbuf, i64 8
  %p2 = select i1 %c, ptr %real, ptr %off8
  store i64 %v, ptr %p2, align 8
  call void @karyo.intrinsic.clobber_range(ptr %cbuf, i64 16)
  ret void
}

define i64 @neg_read_through_select(i1 noundef %c, ptr %real, i64 %v) {
entry:
  %dead = alloca i64, align 8
  %p = select i1 %c, ptr %real, ptr %dead
  store i64 %v, ptr %p, align 8
  %ld = load i64, ptr %p, align 8
  ret i64 %ld
}
)";
  auto neg_mod = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(neg_mod, nullptr);
  EXPECT_EQ(karyo::passes::propagate_branch_conditions(neg_mod->module()), 0u) << neg_mod->to_ir_string();
  ASSERT_TRUE(neg_mod->verify(&err)) << err;

  // Post-dominating conditional branch freeze-elision: pure tail skips freeze; intervening call retains freeze.
  const std::string ir_postdom_pure = R"(
define i64 @sink_postdom_branch_pure(i1 %cond, i64 %v, i64 %init) {
entry:
  %real = alloca i64, align 8
  %dead = alloca i64, align 8
  store i64 %init, ptr %real, align 8
  %p = select i1 %cond, ptr %real, ptr %dead
  store i64 %v, ptr %p, align 8
  br i1 %cond, label %tbb, label %fbb
tbb:
  %a = load i64, ptr %real, align 8
  ret i64 %a
fbb:
  %b = load i64, ptr %real, align 8
  %c = add i64 %b, 1
  ret i64 %c
}
)";
  auto pd_mod = karyo::LiftedModule::from_ir(ir_postdom_pure, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(pd_mod, nullptr);
  EXPECT_GT(karyo::passes::propagate_branch_conditions(pd_mod->module()), 0u);
  ASSERT_TRUE(pd_mod->verify(&err)) << err << "\n" << pd_mod->to_ir_string();
  EXPECT_EQ(pd_mod->to_ir_string().find("freeze i1 %cond"), std::string::npos) << pd_mod->to_ir_string();
  expect_smt_equiv(ir_postdom_pure, *pd_mod);

  const std::string ir_postdom_sidefx = R"(
declare void @ext_barrier()
define i64 @sink_postdom_branch_with_call(i1 %cond, ptr %real, i64 %v) {
entry:
  %dead = alloca i64, align 8
  %p = select i1 %cond, ptr %real, ptr %dead
  store i64 %v, ptr %p, align 8
  call void @ext_barrier()
  br i1 %cond, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 0
}
)";
  auto sfx_mod = karyo::LiftedModule::from_ir(ir_postdom_sidefx, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(sfx_mod, nullptr);
  EXPECT_GT(karyo::passes::propagate_branch_conditions(sfx_mod->module()), 0u);
  ASSERT_TRUE(sfx_mod->verify(&err)) << err << "\n" << sfx_mod->to_ir_string();
  EXPECT_NE(sfx_mod->to_ir_string().find("freeze i1 %cond"), std::string::npos) << sfx_mod->to_ir_string();

  // Splitting the entry block must keep trailing static allocas in `entry` (isStaticAlloca() == true).
  const std::string ir_entry_trailing_alloca = R"(
define i64 @entry_split_keeps_trailing_static_alloca(i1 noundef %c, i64 %v, i64 %init) {
entry:
  %real = alloca i64, align 8
  %dead = alloca i64, align 8
  store i64 %init, ptr %real, align 8
  %p = select i1 %c, ptr %real, ptr %dead
  store i64 %v, ptr %p, align 8
  %later = alloca i64, align 8
  store i64 42, ptr %later, align 8
  %r1 = load i64, ptr %real, align 8
  %r2 = load i64, ptr %later, align 8
  %s = add i64 %r1, %r2
  ret i64 %s
}
)";
  auto tr_mod = karyo::LiftedModule::from_ir(ir_entry_trailing_alloca, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(tr_mod, nullptr);
  EXPECT_EQ(karyo::passes::propagate_branch_conditions(tr_mod->module()), 1u);
  ASSERT_TRUE(tr_mod->verify(&err)) << err << "\n" << tr_mod->to_ir_string();
  llvm::Function* tr_f = tr_mod->module().getFunction("entry_split_keeps_trailing_static_alloca");
  ASSERT_NE(tr_f, nullptr);
  unsigned static_allocas_in_entry = 0;
  for (llvm::BasicBlock& BB : *tr_f) {
    for (llvm::Instruction& I : BB) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
        EXPECT_EQ(&BB, &tr_f->getEntryBlock()) << tr_mod->to_ir_string();
        EXPECT_TRUE(ai->isStaticAlloca()) << tr_mod->to_ir_string();
        ++static_allocas_in_entry;
      }
    }
  }
  EXPECT_EQ(static_allocas_in_entry, 3u);
  expect_smt_equiv(ir_entry_trailing_alloca, *tr_mod);
}

TEST(GeneralPassUpgradesTest, MbaExactAlgebraicIdentitiesPositiveAndNegative) {
  // 1. x86-64 positive identities: flag-stripping check + Bitwuzla verify_equiv (with in-range shift).
  const std::string ir_pos64_flags = R"(
define i64 @mba_all_identities_64_flags(i64 %x, i64 %y, i8 %b, i64 %dyn) {
entry:
  %z = zext i64 %x to i128
  %mz = mul nuw nsw i128 %z, 18446744073709551629
  %tz = trunc i128 %mz to i64

  %l1 = lshr i64 %x, 32
  %l2 = lshr i64 %l1, %dyn
  %c1 = icmp eq i64 %l2, %x
  %c1z = zext i1 %c1 to i64
  %r = add i64 %tz, %c1z
  ret i64 %r
}
)";
  auto mod64_f = karyo::LiftedModule::from_ir(ir_pos64_flags, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod64_f, nullptr);
  EXPECT_EQ(karyo::passes::simplify_mba(mod64_f->module()), 2u);
  std::string err;
  ASSERT_TRUE(mod64_f->verify(&err)) << err << "\n" << mod64_f->to_ir_string();
  EXPECT_NE(mod64_f->to_ir_string().find("freeze i64 %x"), std::string::npos) << mod64_f->to_ir_string();
  EXPECT_NE(mod64_f->to_ir_string().find("mul i64 %mba.frz, 13"), std::string::npos) << mod64_f->to_ir_string();
  EXPECT_EQ(mod64_f->to_ir_string().find("mul nuw i64"), std::string::npos) << mod64_f->to_ir_string();
  EXPECT_EQ(mod64_f->to_ir_string().find("mul nsw i64"), std::string::npos) << mod64_f->to_ir_string();
  EXPECT_NE(mod64_f->to_ir_string().find("icmp eq i64 %x, 0"), std::string::npos) << mod64_f->to_ir_string();

  // 1a. Narrowed widened multiply (`zext` + `sext` from i64 -> i128, truncated to i64 / i32).
  //     Non-noundef odd multiplier inserts `freeze`; non-noundef even multiplier and noundef odd omit `freeze`.
  {
    const std::string ir_wmul = R"(
define i64 @mba_widened_mul_64(i64 %x, i64 noundef %nx) {
entry:
  %z = zext i64 %x to i128
  %mz = mul i128 %z, 18446744073709551629
  %tz = trunc i128 %mz to i64

  %zn = zext i64 %nx to i128
  %mzn = mul i128 %zn, 18446744073709551629
  %tzn = trunc i128 %mzn to i64

  %s = sext i64 %x to i128
  %ms = mul i128 305419896, %s
  %ts = trunc i128 %ms to i32
  %ts64 = zext i32 %ts to i64

  %r0 = add i64 %tz, %tzn
  %r = add i64 %r0, %ts64
  ret i64 %r
}
)";
    auto mod_w = karyo::LiftedModule::from_ir(ir_wmul, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_w, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(mod_w->module()), 3u);
    ASSERT_TRUE(mod_w->verify(&err)) << err << "\n" << mod_w->to_ir_string();
    const std::string out_w = mod_w->to_ir_string();
    EXPECT_NE(out_w.find("freeze i64 %x"), std::string::npos) << out_w;
    EXPECT_NE(out_w.find("mul i64 %mba.frz, 13"), std::string::npos) << out_w;
    EXPECT_EQ(out_w.find("freeze i64 %nx"), std::string::npos) << out_w;
    EXPECT_NE(out_w.find("mul i64 %nx, 13"), std::string::npos) << out_w;
    EXPECT_NE(out_w.find("trunc i64 %x to i32"), std::string::npos) << out_w;
    EXPECT_EQ(karyo::passes::simplify_mba(mod_w->module()), 0u);
    expect_smt_equiv(ir_wmul, *mod_w);
  }

  // 1b. 2-limb split constant multiply (Case 1 even/odd & Case 2 with KnownBits).
  {
    const std::string ir_sp1 = R"(
define i64 @mba_split_mul_case1_64(i64 %x) {
entry:
  %hi1 = lshr i64 %x, 32
  %mhi1 = mul i64 %hi1, 429496729600
  %lo1 = and i64 %x, 4294967295
  %mlo1 = mul i64 %lo1, 100
  %sp1 = add i64 %mhi1, %mlo1
  ret i64 %sp1
}
)";
    auto mod_s1 = karyo::LiftedModule::from_ir(ir_sp1, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_s1, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(mod_s1->module()), 1u);
    ASSERT_TRUE(mod_s1->verify(&err)) << err << "\n" << mod_s1->to_ir_string();
    EXPECT_EQ(mod_s1->to_ir_string().find("freeze"), std::string::npos) << mod_s1->to_ir_string();
    EXPECT_NE(mod_s1->to_ir_string().find("mul i64 %x, 100"), std::string::npos) << mod_s1->to_ir_string();
    EXPECT_EQ(karyo::passes::simplify_mba(mod_s1->module()), 0u);
    expect_smt_equiv(ir_sp1, *mod_s1);

    const std::string ir_sp2 = R"(
define i64 @mba_split_mul_case2_64(i64 %y, i8 %b) {
entry:
  %xsh = shl i64 %y, 8
  %hi2 = lshr i64 %xsh, 32
  %mhi2 = mul i64 %hi2, 30064771072
  %xmask = and i64 %xsh, 4294967040
  %lowp = zext i8 %b to i64
  %lov = or i64 %xmask, %lowp
  %mlo2 = mul i64 %lov, 7
  %sp2 = add i64 %mlo2, %mhi2
  ret i64 %sp2
}
)";
    auto mod_s2 = karyo::LiftedModule::from_ir(ir_sp2, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_s2, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(mod_s2->module()), 1u);
    ASSERT_TRUE(mod_s2->verify(&err)) << err << "\n" << mod_s2->to_ir_string();
    EXPECT_NE(mod_s2->to_ir_string().find("or i64 %xsh, %lowp"), std::string::npos) << mod_s2->to_ir_string();
    EXPECT_EQ(karyo::passes::simplify_mba(mod_s2->module()), 0u);
    expect_smt_equiv(ir_sp2, *mod_s2);
  }

  // 1c. Positive-shift zero-predicate reduction (`icmp eq/ne (lshr ... x, ...), x -> icmp eq/ne x, 0`).
  {
    const std::string ir_lshr = R"(
define i64 @mba_lshr_zero_pred_64(i64 %x, i64 %y, i64 %dyn) {
entry:
  %dyn_ok = and i64 %dyn, 31
  %l1 = lshr i64 %x, 32
  %l2 = lshr i64 %l1, %dyn_ok
  %c1 = icmp eq i64 %l2, %x
  %l3 = lshr i64 %y, %dyn_ok
  %l4 = lshr i64 %l3, 1
  %c2 = icmp ne i64 %y, %l4
  %c1z = zext i1 %c1 to i64
  %c2z = zext i1 %c2 to i64
  %r = add i64 %c1z, %c2z
  ret i64 %r
}
)";
    auto mod_l = karyo::LiftedModule::from_ir(ir_lshr, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_l, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(mod_l->module()), 2u);
    ASSERT_TRUE(mod_l->verify(&err)) << err << "\n" << mod_l->to_ir_string();
    const std::string out_l = mod_l->to_ir_string();
    EXPECT_NE(out_l.find("icmp eq i64 %x, 0"), std::string::npos) << out_l;
    EXPECT_NE(out_l.find("icmp ne i64 %y, 0"), std::string::npos) << out_l;
    EXPECT_EQ(karyo::passes::simplify_mba(mod_l->module()), 0u);
    expect_smt_equiv(ir_lshr, *mod_l);
  }

  // 2. x86-32 positive identities (split mul Case 1 & Case 2 + widened mul).
  const std::string ir_pos32 = R"(
define i32 @mba_all_identities_32(i32 %x, i32 %y, i8 %b) {
entry:
  %hi1 = lshr i32 %x, 16
  %mhi1 = mul i32 %hi1, 196608
  %lo1 = and i32 %x, 65535
  %mlo1 = mul i32 %lo1, 3
  %r1 = add i32 %mhi1, %mlo1

  %xsh = shl i32 %y, 8
  %hi2 = lshr i32 %xsh, 16
  %mhi2 = mul i32 %hi2, 327680
  %xmask = and i32 %xsh, 65280
  %lowp = zext i8 %b to i32
  %lov = or i32 %lowp, %xmask
  %mlo2 = mul i32 %lov, 5
  %r2 = add i32 %mhi2, %mlo2

  %out = add i32 %r1, %r2
  ret i32 %out
}
)";
  auto mod32 = karyo::LiftedModule::from_ir(ir_pos32, karyo::Arch::X86, 0x00401000ULL);
  ASSERT_NE(mod32, nullptr);
  EXPECT_EQ(karyo::passes::simplify_mba(mod32->module()), 2u);
  ASSERT_TRUE(mod32->verify(&err)) << err << "\n" << mod32->to_ir_string();
  EXPECT_NE(mod32->to_ir_string().find("freeze i32 %x"), std::string::npos) << mod32->to_ir_string();
  EXPECT_NE(mod32->to_ir_string().find("mul i32 %mba.frz, 3"), std::string::npos) << mod32->to_ir_string();
  EXPECT_NE(mod32->to_ir_string().find("or i32 %xsh, %lowp"), std::string::npos) << mod32->to_ir_string();
  expect_smt_equiv(ir_pos32, *mod32, karyo::Arch::X86);

  // 3. Negative soundness guards.
  const std::string ir_neg = R"(
define i32 @neg_trunc_wider_than_k(i16 %x) {
entry:
  %z = zext i16 %x to i64
  %m = mul i64 %z, 7
  %t = trunc i64 %m to i32
  ret i32 %t
}

define i64 @neg_split_mul_bad_chi(i64 %x) {
entry:
  %hi = lshr i64 %x, 32
  %mhi = mul i64 %hi, 429496729601
  %lo = and i64 %x, 4294967295
  %mlo = mul i64 %lo, 100
  %r = add i64 %mhi, %mlo
  ret i64 %r
}

define i64 @neg_split_mul_case2_unbounded_low(i64 %y, i64 %lowp) {
entry:
  %x = shl i64 %y, 8
  %hi = lshr i64 %x, 32
  %mhi = mul i64 %hi, 30064771072
  %xmask = and i64 %x, 4294967040
  %bad_low = and i64 %lowp, 511
  %lov = or i64 %xmask, %bad_low
  %mlo = mul i64 %lov, 7
  %r = add i64 %mhi, %mlo
  ret i64 %r
}

define i64 @neg_split_mul_undef_ext_obs(i64 %x) {
entry:
  %hi = lshr i64 %x, 32
  %mhi = mul i64 %hi, 429496729600
  %lo = and i64 %x, 4294967295
  %mlo = mul i64 %lo, 100
  %r = add i64 %mhi, %mlo
  %out = xor i64 %r, %mlo
  ret i64 %out
}

define i1 @neg_lshr_zero_shift_and_dyn_only(i64 %x, i64 %dyn) {
entry:
  %s0 = lshr i64 %x, 0
  %c0 = icmp eq i64 %s0, %x
  %sd = lshr i64 %x, %dyn
  %cd = icmp eq i64 %sd, %x
  %so = lshr i64 %x, 64
  %co = icmp eq i64 %so, %x
  %t = and i1 %c0, %cd
  %r = and i1 %t, %co
  ret i1 %r
}

define i64 @neg_widened_mul_undef_shared_zext(i64 %x) {
entry:
  %z = zext i64 %x to i128
  %m = mul i128 %z, 18446744073709551629
  %t = trunc i128 %m to i64
  %z_lo = trunc i128 %z to i64
  %ref = mul i64 %z_lo, 13
  %diff = sub i64 %t, %ref
  ret i64 %diff
}

define i1 @neg_widened_mul_undef_shared_mul(i64 %x) {
entry:
  %z = zext i64 %x to i128
  %m = mul i128 %z, 18446744073709551629
  %t = trunc i128 %m to i64
  %hi128 = lshr i128 %m, 64
  %hi = trunc i128 %hi128 to i64
  %eq = icmp eq i64 %t, %hi
  ret i1 %eq
}

define i64 @neg_split_mul_case1_undef_const() {
entry:
  %hi = lshr i64 undef, 32
  %mhi = mul i64 %hi, 429496729600
  %lo = and i64 undef, 4294967295
  %mlo = mul i64 %lo, 100
  %sp = add i64 %mhi, %mlo
  ret i64 %sp
}
)";
  auto neg_mod = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(neg_mod, nullptr);
  EXPECT_EQ(karyo::passes::simplify_mba(neg_mod->module()), 0u) << neg_mod->to_ir_string();
  ASSERT_TRUE(neg_mod->verify(&err)) << err;

  // Non-noundef odd multipliers (including `c == 1`, `c == 3`, `c == 13`) must emit `freeze`
  // so downstream `instsimplify` cannot fold `mul undef, odd -> undef`.
  const std::string ir_odd_undef_freeze = R"(
define i64 @odd_undef_freeze_guarded(i64 %x, i64 %y) {
entry:
  %z = zext i64 %x to i128
  %m = mul i128 %z, 18446744073709551617
  %t = trunc i128 %m to i64
  %ts = lshr i64 %t, 1
  %rx = xor i64 %t, %ts

  %hi = lshr i64 %y, 32
  %mhi = mul i64 %hi, 12884901888
  %lo = and i64 %y, 4294967295
  %mlo = mul i64 %lo, 3
  %sp = add i64 %mhi, %mlo
  %sps = lshr i64 %sp, 1
  %ry = xor i64 %sp, %sps

  %out = add i64 %rx, %ry
  ret i64 %out
}
)";
  auto frz_mod = karyo::LiftedModule::from_ir(ir_odd_undef_freeze, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(frz_mod, nullptr);
  EXPECT_GE(karyo::passes::simplify_mba(frz_mod->module()), 2u);
  ASSERT_TRUE(frz_mod->verify(&err)) << err << "\n" << frz_mod->to_ir_string();
  const std::string frz_out = frz_mod->to_ir_string();
  EXPECT_NE(frz_out.find("freeze i64 %x"), std::string::npos) << frz_out;
  EXPECT_NE(frz_out.find("freeze i64 %y"), std::string::npos) << frz_out;
  expect_smt_equiv(ir_odd_undef_freeze, *frz_mod);

  // Positive control: `noundef` omits `freeze` and allows multi-use widened mul + `c == 1`.
  const std::string ir_noundef_c1 = R"(
define i64 @pos_noundef_c1_and_shared(i64 noundef %x) {
entry:
  %z = zext i64 %x to i128
  %m = mul i128 %z, 18446744073709551617
  %t = trunc i128 %m to i64
  %z_lo = trunc i128 %z to i64
  %d1 = sub i64 %t, %z_lo

  %hi = lshr i64 %x, 32
  %mhi = mul i64 %hi, 4294967296
  %lo = and i64 %x, 4294967295
  %mlo = mul i64 %lo, 1
  %sp = add i64 %mhi, %mlo

  %r = add i64 %d1, %sp
  ret i64 %r
}
)";
  auto nu_mod = karyo::LiftedModule::from_ir(ir_noundef_c1, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(nu_mod, nullptr);
  EXPECT_GE(karyo::passes::simplify_mba(nu_mod->module()), 2u);
  ASSERT_TRUE(nu_mod->verify(&err)) << err << "\n" << nu_mod->to_ir_string();
  EXPECT_EQ(nu_mod->to_ir_string().find("freeze"), std::string::npos) << nu_mod->to_ir_string();
  expect_smt_equiv(ir_noundef_c1, *nu_mod);
}

TEST(GeneralPassUpgradesTest, CleanupSplitPhisArbitraryComplementaryMasks) {
  // 1. i64 byte-lane (0xFF / ~0xFF), i32 word-lane (0xFFFF / 0xFFFF0000), and non-contiguous
  //    complementary masks (0x00FF00FF / 0xFF00FF00) collapse cleanly; SMT-verified.
  const std::string ir_pos = R"(
define i64 @paired_byte_lane_i64(i1 %c, i64 %a, i64 %b) {
entry:
  br i1 %c, label %t, label %f
t:
  %ah = and i64 %a, -256
  br label %m
f:
  %bh = and i64 %b, -256
  br label %m
m:
  %plo = phi i64 [ %a, %t ], [ %b, %f ]
  %phi = phi i64 [ %ah, %t ], [ %bh, %f ]
  %lo = and i64 %plo, 255
  %r = or i64 %lo, %phi
  ret i64 %r
}

define i32 @paired_noncontig_i32(i1 %c, i32 %a, i32 %b) {
entry:
  br i1 %c, label %t, label %f
t:
  %ah = and i32 %a, -16711936
  br label %m
f:
  %bh = and i32 %b, -16711936
  br label %m
m:
  %plo = phi i32 [ %a, %t ], [ %b, %f ]
  %phi = phi i32 [ %ah, %t ], [ %bh, %f ]
  %lo = and i32 %plo, 16711935
  %r = or i32 %phi, %lo
  ret i32 %r
}

define i32 @loop_select_word_lane_i32(i1 %c, i32 %a, i32 %n) {
entry:
  %ah = and i32 %a, -65536
  %slo = select i1 %c, i32 %a, i32 4660
  %shi = select i1 %c, i32 %ah, i32 305397760
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %p = phi i32 [ %slo, %entry ], [ %comb, %loop ]
  %lo = and i32 %p, 65535
  %comb = or i32 %lo, %shi
  %inc = add i32 %i, 1
  %done = icmp eq i32 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i32 %comb
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir_pos, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  EXPECT_GE(karyo::passes::cleanup_split_phis(mod->module()), 3u);
  std::string err;
  ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
  EXPECT_EQ(mod->to_ir_string().find("or i64 %lo"), std::string::npos) << mod->to_ir_string();
  EXPECT_EQ(mod->to_ir_string().find("or i32 %phi"), std::string::npos) << mod->to_ir_string();
  EXPECT_EQ(mod->to_ir_string().find("or i32 %lo"), std::string::npos) << mod->to_ir_string();
  EXPECT_NE(mod->to_ir_string().find("305402420"), std::string::npos) << mod->to_ir_string();

  // Negative: non-complementary masks (0xFF and 0xFF00 on i32 — missing bits 16..31) MUST NOT collapse.
  const std::string ir_neg = R"(
define i32 @non_complementary(i1 %c, i32 %a, i32 %b) {
entry:
  br i1 %c, label %t, label %f
t:
  %ah = and i32 %a, 65280
  br label %m
f:
  %bh = and i32 %b, 65280
  br label %m
m:
  %plo = phi i32 [ %a, %t ], [ %b, %f ]
  %phi = phi i32 [ %ah, %t ], [ %bh, %f ]
  %lo = and i32 %plo, 255
  %r = or i32 %lo, %phi
  ret i32 %r
}
)";
  auto neg = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(neg, nullptr);
  EXPECT_EQ(karyo::passes::cleanup_split_phis(neg->module()), 0u);
}

TEST(GeneralPassUpgradesTest, PromoteMemoryArenaLocalizeArenaInts) {
  // Base VA 0x500000000000 = 87960930222080, size = 4096 (0x1000).
  const std::string ir = R"(
declare void @karyo.jump_indirect(i64, i64, i64)

define i64 @arena_int_const_fn(i1 %c, i64 %idx) {
entry:
  br i1 %c, label %t, label %f
t:
  br label %m
f:
  %off_disj = or disjoint i64 87960930222080, 16
  br label %m
m:
  %p_int = phi i64 [ 87960930222088, %t ], [ %off_disj, %f ]
  %idx_m = and i64 %idx, 63
  %addr = add nuw nsw i64 %p_int, %idx_m
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  store i64 777, ptr addrspace(1) %ptr, align 8
  %v = load i64, ptr addrspace(1) %ptr, align 8
  switch i64 %idx, label %exit [ i64 87960930222080, label %sw_arm ]
sw_arm:
  call void @karyo.jump_indirect(i64 87960930222080, i64 5368713216, i64 1) [ "karyo.rsp"(i64 87960930222080) ]
  unreachable
exit:
  ret i64 %v
}
)";
  // Default (`localize_arena_ints=false`) leaves raw `phi`/`or disjoint` arena constants intact.
  auto mod_def = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_def, nullptr);
  karyo::passes::promote_memory_arena(mod_def->module(), karyo::Arch::X86_64, 0x500000000000ULL, 4096, "vm_arena",
                                      false, true, false, false);
  EXPECT_NE(mod_def->to_ir_string().find("or disjoint i64 87960930222080"), std::string::npos);

  // Opt-in (`localize_arena_ints=true`) rewrites `phi`/`or disjoint` constants, transitively strips
  // `nuw`/`nsw` (including downstream `%addr`), converts `or disjoint` to `add`, promotes `inttoptr`
  // load/store to `addrspace(0)`, and leaves `switch` cases, `@karyo.jump_indirect`, and `"karyo.rsp"` untouched!
  auto mod_loc = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_loc, nullptr);
  EXPECT_GT(karyo::passes::promote_memory_arena(mod_loc->module(), karyo::Arch::X86_64, 0x500000000000ULL, 4096,
                                                "vm_arena", false, true, false, true),
            0u);
  std::string err;
  ASSERT_TRUE(mod_loc->verify(&err)) << err << "\n" << mod_loc->to_ir_string();
  const std::string out = mod_loc->to_ir_string();
  EXPECT_NE(out.find("%vm_arena = alloca [4096 x i8]"), std::string::npos) << out;
  EXPECT_EQ(out.find("or disjoint"), std::string::npos) << out;
  EXPECT_EQ(out.find("add nuw"), std::string::npos) << out;
  EXPECT_EQ(out.find("nsw"), std::string::npos) << out;
  EXPECT_EQ(out.find("store i64 777, ptr addrspace(1)"), std::string::npos) << out;
  EXPECT_EQ(out.find("load i64, ptr addrspace(1)"), std::string::npos) << out;
  EXPECT_NE(out.find("i64 87960930222080, label %sw_arm"), std::string::npos) << out;
  EXPECT_NE(out.find("\"karyo.rsp\"(i64 87960930222080)"), std::string::npos) << out;

  // Adversarial negative: escaping `ret`, `icmp`, non-disjoint `or`, and `readonly` call args must NOT rewrite
  // and must NOT allocate a dead `%vm_arena` alloca!
  const std::string ir_neg = R"(
declare i64 @readonly_fn(i64) memory(read)
define i64 @arena_int_neg(i64 %x) {
entry:
  %c = call i64 @readonly_fn(i64 87960930222080)
  %o = or i64 %x, 87960930222080
  %cmp = icmp ult i64 %x, 87960930222080
  %z = zext i1 %cmp to i64
  %s = add i64 %c, %o
  %r = add i64 %s, %z
  ret i64 87960930222080
}

define ptr addrspace(1) @ret_dangling_arena_ptr() {
entry:
  %p = add i64 87960930222080, 0
  %ptr = inttoptr i64 %p to ptr addrspace(1)
  ret ptr addrspace(1) %ptr
}
)";
  auto mod_neg = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_neg, nullptr);
  EXPECT_EQ(karyo::passes::promote_memory_arena(mod_neg->module(), karyo::Arch::X86_64, 0x500000000000ULL, 4096,
                                                "vm_arena", true, false, false, true),
            0u);
  EXPECT_EQ(mod_neg->to_ir_string().find("alloca"), std::string::npos) << mod_neg->to_ir_string();

  // Regression: Phase-2 promoted `sub %addr, base_va -> gep %arena` must NOT be double-localized,
  // while `assume_isolated=true` localizes direct and dynamic external CallBase arguments cleanly.
  const std::string ir_call_and_no_double = R"(
declare i64 @WriteFile(i64, i64, i64, i64, i64)

define void @repro_natstk_no_double(i64 %idx) {
entry:
  %a = add i64 %idx, 87960931270304
  %lo = and i64 %a, 127
  %addr = add i64 %lo, 87960931270272
  %p = inttoptr i64 %addr to ptr addrspace(1)
  store i8 48, ptr addrspace(1) %p, align 1
  %w = call i64 @WriteFile(i64 1, i64 87960931270408, i64 1, i64 0, i64 0)
  ret void
}

define void @repro_natstk_dyn_and_call(i64 %idx) {
entry:
  %a = add i64 %idx, 87960931270304
  %p = inttoptr i64 %a to ptr addrspace(1)
  store i8 48, ptr addrspace(1) %p, align 1
  %w = call i64 @WriteFile(i64 1, i64 %a, i64 1, i64 87960931270408, i64 0)
  ret void
}
)";
  auto mod_fix = karyo::LiftedModule::from_ir(ir_call_and_no_double, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_fix, nullptr);
  EXPECT_GT(karyo::passes::promote_memory_arena(mod_fix->module(), karyo::Arch::X86_64, 0x5000000FFB00ULL, 0x600,
                                                "natstk", false, true, true, true),
            0u);
  ASSERT_TRUE(mod_fix->verify(&err)) << err << "\n" << mod_fix->to_ir_string();
  const std::string fix_ir = mod_fix->to_ir_string();
  // In `repro_natstk_no_double`, `%addr` is localized BEFORE Phase-2b and attached via provenance
  // (zero `sub ..., 87960931269376` double-ptrtoint corruption!), while `87960931270408` in `@WriteFile` IS localized!
  EXPECT_EQ(fix_ir.find("sub i64 %addr, 87960931269376"), std::string::npos) << fix_ir;
  EXPECT_EQ(fix_ir.find("87960931270408"), std::string::npos) << fix_ir;
  // In `repro_natstk_dyn_and_call`, `%a` feeds both dynamic `store i8` and `@WriteFile` -> localized & attached!
  EXPECT_EQ(fix_ir.find("store i8 48, ptr addrspace(1)"), std::string::npos) << fix_ir;

  // Adversarial regressions (B3/B4/B5):
  // - `sub %end_va, arena_va` (op1) must NOT localize `%end_va - arena_va` pointer-difference math.
  // - Defined internal callee and `InlineAsm` must NOT localize arena ints.
  // - `AtomicRMWInst` and mixed dynamic `SelectPtrSplit` must stay promoted cleanly via Phase 2b.
  const std::string ir_adv_loc = R"(
declare i64 @WriteFile(i64, i64, i64, i64, i64)

define i64 @internal_helper(i64 %p) {
entry:
  ret i64 %p
}

define i64 @sub_op1_and_internal_neg(i64 %end_va) {
entry:
  %len = sub i64 %end_va, 87960931270272
  %w = call i64 @WriteFile(i64 1, i64 %len, i64 1, i64 0, i64 0)
  %h = call i64 @internal_helper(i64 87960931270272)
  %sum = add i64 %w, %h
  ret i64 %sum
}

define i64 @rmw_and_mixed_sel(i1 %cond, i64 %idx, i64 %other_va) {
entry:
  %lo = and i64 %idx, 120
  %addr = add i64 %lo, 87960931270272
  %p = inttoptr i64 %addr to ptr addrspace(1)
  %old = atomicrmw add ptr addrspace(1) %p, i64 1 seq_cst, align 8
  %sel = select i1 %cond, i64 %addr, i64 %other_va
  %sp = inttoptr i64 %sel to ptr addrspace(1)
  %sv = load i8, ptr addrspace(1) %sp, align 1
  %zv = zext i8 %sv to i64
  %r = add i64 %old, %zv
  ret i64 %r
}
)";
  auto mod_adv_loc = karyo::LiftedModule::from_ir(ir_adv_loc, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_adv_loc, nullptr);
  karyo::passes::promote_memory_arena(mod_adv_loc->module(), karyo::Arch::X86_64, 0x5000000FFB00ULL, 0x600, "natstk",
                                      false, true, true, true);
  ASSERT_TRUE(mod_adv_loc->verify(&err)) << err << "\n" << mod_adv_loc->to_ir_string();
  const std::string adv_loc_ir = mod_adv_loc->to_ir_string();
  EXPECT_NE(adv_loc_ir.find("%len = sub i64 %end_va, 87960931270272"), std::string::npos) << adv_loc_ir;
  EXPECT_NE(adv_loc_ir.find("call i64 @internal_helper(i64 87960931270272)"), std::string::npos) << adv_loc_ir;
  EXPECT_EQ(adv_loc_ir.find("atomicrmw add ptr addrspace(1)"), std::string::npos) << adv_loc_ir;
  EXPECT_NE(adv_loc_ir.find("asel.t:"), std::string::npos) << adv_loc_ir;
}

TEST(GeneralPassUpgradesTest, PromoteSymbolicStackWindowPositiveAndAdversarialNegatives) {
  EXPECT_TRUE(karyo::is_karyo_pass_name("promote_symbolic_stack_window"));
  EXPECT_TRUE(karyo::is_karyo_pass_name("promote_symbolic_stack_window<max_window_bytes=512;min_accesses=2>"));

  // 1. Positive: entry spill/reload + diamond both-arms write + live-in load with coalesced writeback.
  const std::string ir_pos = R"(
define i64 @sym_win_pos(i64 %sp, i64 %x, i1 %c) {
entry:
  %p0 = add i64 %sp, -16
  %ptr0 = inttoptr i64 %p0 to ptr addrspace(1)
  %init_v = load i64, ptr addrspace(1) %ptr0, align 1
  %p1 = add i64 %sp, -8
  %ptr1 = inttoptr i64 %p1 to ptr addrspace(1)
  store i64 %x, ptr addrspace(1) %ptr1, align 1
  br i1 %c, label %t, label %f
t:
  %s1 = add i64 %init_v, 1
  store i64 %s1, ptr addrspace(1) %ptr0, align 1
  br label %exit
f:
  %s2 = add i64 %init_v, 2
  store i64 %s2, ptr addrspace(1) %ptr0, align 1
  br label %exit
exit:
  %r0 = load i64, ptr addrspace(1) %ptr0, align 1
  %r1 = load i64, ptr addrspace(1) %ptr1, align 1
  %sum = add i64 %r0, %r1
  ret i64 %sum
}
)";
  auto mod_pos = karyo::LiftedModule::from_ir(ir_pos, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod_pos, nullptr);
  EXPECT_EQ(karyo::passes::promote_symbolic_stack_window(mod_pos->module(), karyo::Arch::X86_64), 6u);
  std::string err;
  ASSERT_TRUE(mod_pos->verify(&err)) << err << "\n" << mod_pos->to_ir_string();
  EXPECT_NE(mod_pos->to_ir_string().find("%karyo_symwin = alloca [16 x i8]"), std::string::npos)
      << mod_pos->to_ir_string();
  // Run `sroa` + `instcombine` + `dce` and verify the local alloca completely disappears into SSA!
  mod_pos->run_passes("function(sroa,instcombine<max-iterations=8>,dce)");
  ASSERT_TRUE(mod_pos->verify(&err)) << err;
  EXPECT_EQ(mod_pos->to_ir_string().find("alloca"), std::string::npos) << mod_pos->to_ir_string();
  expect_smt_equiv(ir_pos, *mod_pos);

  // 2. Adversarial negatives: speculative load, conditional write (may != must), aliasing store,
  //    external call, and x86-32 wraparound MUST all fail closed (`0` promoted).
  const char* neg_x64[] = {
      // Speculative load: `[sp + 8]` only read if `%c` is true (never dereferenced when `%c == false`).
      R"(
define i64 @neg_spec_load(i64 %sp, i1 %c) {
entry:
  %p0 = inttoptr i64 %sp to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  br i1 %c, label %t, label %exit
t:
  %p8 = add i64 %sp, 8
  %ptr8 = inttoptr i64 %p8 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %ptr8, align 1
  br label %exit
exit:
  %r = phi i64 [ 0, %entry ], [ %v, %t ]
  ret i64 %r
})",
      // Conditional write: `[sp + 8]` written on only one arm (`may_out != must_out` at `ret`).
      R"(
define i64 @neg_cond_write(i64 %sp, i1 %c) {
entry:
  %p0 = inttoptr i64 %sp to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  br i1 %c, label %t, label %exit
t:
  %p8 = add i64 %sp, 8
  %ptr8 = inttoptr i64 %p8 to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %ptr8, align 1
  br label %exit
exit:
  %r = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %r
})",
      // Aliasing store through distinct `%other` pointer.
      R"(
define i64 @neg_alias_store(i64 %sp, i64 %other) {
entry:
  %p0 = inttoptr i64 %sp to ptr addrspace(1)
  %po = inttoptr i64 %other to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  store i64 9, ptr addrspace(1) %po, align 1
  %r = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %r
})",
      // External memory-accessing call between store and load.
      R"(
declare void @ext_fn()
define i64 @neg_ext_call(i64 %sp) {
entry:
  %p0 = inttoptr i64 %sp to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  call void @ext_fn()
  %r = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %r
})",
      // `clobber_range` targeting `addrspace(1)` must NOT be bypassed.
      R"(
declare void @karyo.intrinsic.clobber_range(ptr addrspace(1), i64)
define i64 @neg_clobber_as1(i64 %sp) {
entry:
  %p0 = inttoptr i64 %sp to ptr addrspace(1)
  store i64 42, ptr addrspace(1) %p0, align 1
  call void @karyo.intrinsic.clobber_range(ptr addrspace(1) %p0, i64 8)
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Alloca-GEP `ptrtoint` base must fail closed (prevents `as(0)`/`as(1)` aliasing corruption).
      R"(
define i64 @neg_alloca_gep_alias() {
entry:
  %a = alloca [16 x i8], align 16
  %gep = getelementptr inbounds i8, ptr %a, i64 8
  %base = ptrtoint ptr %gep to i64
  store i64 10, ptr %gep, align 8
  %p1 = inttoptr i64 %base to ptr addrspace(1)
  %v1 = load i64, ptr addrspace(1) %p1, align 1
  store i64 99, ptr addrspace(1) %p1, align 1
  %v2 = load i64, ptr %gep, align 8
  %sum = add i64 %v1, %v2
  ret i64 %sum
})",
      // Potentially-trapping `addrspace(0)` load before first access blocks hoisting entry init load.
      R"(
define i64 @neg_trapping_as0_load(i64 %sp, ptr %nullable) {
entry:
  %g = load i64, ptr %nullable, align 8
  %p0 = inttoptr i64 %sp to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %p0, align 1
  store i64 %g, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Aggregate type with padding must fail closed (prevents writing uninitialized padding bytes).
      R"(
define i64 @neg_aggregate_padding(i64 %sp) {
entry:
  %p0 = inttoptr i64 %sp to ptr addrspace(1)
  store { i8, i32 } { i8 1, i32 2 }, ptr addrspace(1) %p0, align 1
  %v = load { i8, i32 }, ptr addrspace(1) %p0, align 1
  %e = extractvalue { i8, i32 } %v, 1
  %z = zext i32 %e to i64
  ret i64 %z
})",
      // Alloca escaped via aggregate `insertvalue`/`extractvalue` -> `ptrtoint` must fail closed.
      R"(
define i64 @neg_agg_alloca_p2i() {
entry:
  %a = alloca [16 x i8], align 16
  %agg = insertvalue { ptr } poison, ptr %a, 0
  %pa = extractvalue { ptr } %agg, 0
  %base = ptrtoint ptr %pa to i64
  %p1 = inttoptr i64 %base to ptr addrspace(1)
  store i64 99, ptr addrspace(1) %p1, align 1
  %v2 = load i64, ptr %a, align 8
  %v1 = load i64, ptr addrspace(1) %p1, align 1
  %sum = add i64 %v1, %v2
  ret i64 %sum
})",
  };
  for (const char* nir : neg_x64) {
    auto m = karyo::LiftedModule::from_ir(nir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m, nullptr);
    EXPECT_EQ(karyo::passes::promote_symbolic_stack_window(m->module(), karyo::Arch::X86_64), 0u) << m->to_ir_string();
  }

  // x86-32 signed offset overflow (`0x7FFFFFFC + 8` overflows `int32_t`).
  auto m32_ov = karyo::LiftedModule::from_ir(R"(
define i32 @neg_x86_wrap(i32 %sp) {
entry:
  %p0 = add i32 %sp, 2147483644
  %ptr0 = inttoptr i32 %p0 to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %ptr0, align 1
  %r = load i32, ptr addrspace(1) %ptr0, align 1
  ret i32 %r
}
)",
                                             karyo::Arch::X86, 0x00401000ULL);
  ASSERT_NE(m32_ov, nullptr);
  EXPECT_EQ(karyo::passes::promote_symbolic_stack_window(m32_ov->module(), karyo::Arch::X86), 0u);

  // 3. Opt-in `assume_disjoint_bases=true` promotes a two-base VM handler (`%rcx` vmctx vs `%rdx` vmstk)
  //    while default (`false`) fails closed, and unknown/dynamic bases still fail closed even when enabled.
  const std::string ir_two_base = R"(
define i64 @hdl_two_base(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  %imm = load i64, ptr addrspace(1) %p0, align 1
  %m8 = add i64 %rdx, -8
  %pm8 = inttoptr i64 %m8 to ptr addrspace(1)
  store i64 %imm, ptr addrspace(1) %pm8, align 1
  %ctx_a = add i64 %rcx, 176
  %ctx_p = inttoptr i64 %ctx_a to ptr addrspace(1)
  %val = load i64, ptr addrspace(1) %ctx_p, align 1
  %sp_val = load i64, ptr addrspace(1) %pm8, align 1
  %res = xor i64 %val, %sp_val
  store i64 %res, ptr addrspace(1) %p0, align 1
  ret i64 %rdx
}
)";
  auto m_tb_def = karyo::LiftedModule::from_ir(ir_two_base, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(m_tb_def, nullptr);
  EXPECT_EQ(karyo::passes::promote_symbolic_stack_window(m_tb_def->module(), karyo::Arch::X86_64), 0u);

  auto m_tb_opt = karyo::LiftedModule::from_ir(ir_two_base, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(m_tb_opt, nullptr);
  EXPECT_EQ(karyo::passes::promote_symbolic_stack_window(m_tb_opt->module(), karyo::Arch::X86_64, 4096, 2, true), 4u);
  ASSERT_TRUE(m_tb_opt->verify(&err)) << err << "\n" << m_tb_opt->to_ir_string();

  auto m_tb_pipe = karyo::LiftedModule::from_ir(ir_two_base, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(m_tb_pipe, nullptr);
  EXPECT_NO_THROW(m_tb_pipe->run_passes("promote_symbolic_stack_window<assume_disjoint_bases=1>"));
  EXPECT_NE(m_tb_pipe->to_ir_string().find("%karyo_symwin"), std::string::npos);
  EXPECT_THROW(m_tb_pipe->run_passes("promote_symbolic_stack_window<assume_disjoint_bases=2>"), std::runtime_error);

  // Even with `assume_disjoint_bases=true`, a dynamic/non-Argument offset write still fails closed.
  const std::string ir_two_base_dyn = R"(
define i64 @hdl_two_base_dyn(i64 %rcx, i64 %rdx, i64 %idx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  %dyn = add i64 %rcx, %idx
  %dp = inttoptr i64 %dyn to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
}
)";
  auto m_tb_dyn = karyo::LiftedModule::from_ir(ir_two_base_dyn, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(m_tb_dyn, nullptr);
  EXPECT_EQ(karyo::passes::promote_symbolic_stack_window(m_tb_dyn->module(), karyo::Arch::X86_64, 4096, 2, true), 0u);

  // Even with `assume_disjoint_bases=true`, atomic/volatile accesses on another Argument base impose
  // memory ordering barriers and MUST fail closed.
  const std::string ir_two_base_atomic = R"(
define i64 @hdl_two_base_atomic(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  %pc = inttoptr i64 %rcx to ptr addrspace(1)
  store atomic i64 2, ptr addrspace(1) %pc release, align 8
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
}
)";
  auto m_tb_atom = karyo::LiftedModule::from_ir(ir_two_base_atomic, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(m_tb_atom, nullptr);
  EXPECT_EQ(karyo::passes::promote_symbolic_stack_window(m_tb_atom->module(), karyo::Arch::X86_64, 4096, 2, true), 0u);

  // Dynamic offset rooted uniquely at another Argument (`%rcx - load(%rcx + 8) + 87`) promotes
  // under `assume_disjoint_bases=true` (while default `false` and adversarial polarity/cancel fail closed).
  const std::string ir_two_base_dyn_unique = R"(
define i64 @hdl_two_base_dyn_unique(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  %off_a = add i64 %rcx, 8
  %off_p = inttoptr i64 %off_a to ptr addrspace(1)
  %off_v = load i64, ptr addrspace(1) %off_p, align 1
  %sub_a = sub i64 %rcx, %off_v
  %dyn_a = add i64 %sub_a, 87
  %dp = inttoptr i64 %dyn_a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
}
)";
  auto m_du_def = karyo::LiftedModule::from_ir(ir_two_base_dyn_unique, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(m_du_def, nullptr);
  EXPECT_EQ(karyo::passes::promote_symbolic_stack_window(m_du_def->module(), karyo::Arch::X86_64), 0u);

  auto m_du_opt = karyo::LiftedModule::from_ir(ir_two_base_dyn_unique, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(m_du_opt, nullptr);
  EXPECT_EQ(karyo::passes::promote_symbolic_stack_window(m_du_opt->module(), karyo::Arch::X86_64, 4096, 2, true), 2u);
  ASSERT_TRUE(m_du_opt->verify(&err)) << err << "\n" << m_du_opt->to_ir_string();

  const char* neg_disjoint_dyn[] = {
      // Cancels `%rcx` via `%rdx - %rcx` -> aliases `%rdx`!
      R"(
define i64 @neg_cancel_base(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  br label %bb1
bb1:
  %d = sub i64 %rdx, %rcx
  %a = add i64 %rcx, %d
  %dp = inttoptr i64 %a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Negative polarity `sub 100, %rcx`!
      R"(
define i64 @neg_polarity(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  br label %bb1
bb1:
  %a = sub i64 100, %rcx
  %dp = inttoptr i64 %a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Multiplicity 2 (`add %rcx, %rcx`) in non-entry block!
      R"(
define i64 @neg_mult2(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  br label %bb1
bb1:
  %a = add i64 %rcx, %rcx
  %dp = inttoptr i64 %a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Shared DAG multiplicity 2 (`%t = add %rcx, 0; add %t, %t`)!
      R"(
define i64 @neg_dag_mult2(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  br label %bb1
bb1:
  %t = add i64 %rcx, 0
  %a = add i64 %t, %t
  %dp = inttoptr i64 %a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Non-additive cancellation (`mul %rcx, -1`)!
      R"(
define i64 @neg_mul_cancel(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  br label %bb1
bb1:
  %neg = mul i64 %rcx, -1
  %z = add i64 %rcx, %neg
  %a = add i64 %z, 536870912
  %dp = inttoptr i64 %a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Non-additive cancellation (`xor %rcx, -1`)!
      R"(
define i64 @neg_xor_cancel(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  br label %bb1
bb1:
  %n = xor i64 %rcx, -1
  %z = add i64 %rcx, %n
  %a = add i64 %z, 536870913
  %dp = inttoptr i64 %a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Non-additive scaling (`shl %rcx, 1`)!
      R"(
define i64 @neg_shl_scale(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  br label %bb1
bb1:
  %s = shl i64 %rcx, 1
  %a = add i64 %rcx, %s
  %dp = inttoptr i64 %a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Non-additive scaling (`select %c, %rcx, 0`)!
      R"(
define i64 @neg_select_scale(i64 %rcx, i64 %rdx, i1 %c) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  br label %bb1
bb1:
  %s = select i1 %c, i64 %rcx, i64 0
  %a = add i64 %rcx, %s
  %dp = inttoptr i64 %a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Poison/undef in residual offset!
      R"(
define i64 @neg_poison_off(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  %a = add i64 %rcx, poison
  %dp = inttoptr i64 %a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Escaped `win_base` stored to `*other_arg` and loaded back as dynamic offset!
      R"(
define i64 @neg_escaped_win_base(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  %diff = sub i64 %rcx, %rdx
  %slot_a = add i64 %rcx, 8
  %slot_p = inttoptr i64 %slot_a to ptr addrspace(1)
  store i64 %diff, ptr addrspace(1) %slot_p, align 1
  br label %bb1
bb1:
  %off_v = load i64, ptr addrspace(1) %slot_p, align 1
  %dyn_a = sub i64 %rcx, %off_v
  %dp = inttoptr i64 %dyn_a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Arbitrary constant-VA global load in residual offset cone!
      R"(
define i64 @neg_global_load_off(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  %gp = inttoptr i64 5368717312 to ptr addrspace(1)
  %gv = load i64, ptr addrspace(1) %gp, align 1
  %a = add i64 %rcx, %gv
  %dp = inttoptr i64 %a to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // `win_arg` compared against non-constant `%rcx` must fail closed!
      R"(
define i64 @neg_icmp_non_const(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  %cmp = icmp eq i64 %rdx, %rcx
  br i1 %cmp, label %t, label %exit
t:
  %off_p = inttoptr i64 %rcx to ptr addrspace(1)
  %off_v = load i64, ptr addrspace(1) %off_p, align 1
  %dyn = add i64 %rcx, %off_v
  %dp = inttoptr i64 %dyn to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  br label %exit
exit:
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // 1-bit compare flag escaping via `zext` to `*other_arg` store must fail closed!
      R"(
define i64 @neg_flag_zext_escape(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  %cmp = icmp ult i64 %rdx, 4096
  %z = zext i1 %cmp to i64
  %cp = inttoptr i64 %rcx to ptr addrspace(1)
  store i64 %z, ptr addrspace(1) %cp, align 1
  %off_v = load i64, ptr addrspace(1) %cp, align 1
  %dyn = add i64 %rcx, %off_v
  %dp = inttoptr i64 %dyn to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Real x86 `cmp rdx, rcx` lowered as `sub %rdx, %rcx; icmp eq %diff, C; br` + PHI offset!
      R"(
define i64 @neg_sub_icmp_br(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  %diff = sub i64 %rdx, %rcx
  %cmp = icmp eq i64 %diff, 1048576
  br i1 %cmp, label %hit, label %miss
hit:
  br label %join
miss:
  br label %join
join:
  %off = phi i64 [ 1048576, %hit ], [ 0, %miss ]
  %dyn = add i64 %rcx, %off
  %dp = inttoptr i64 %dyn to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
      // Real x86 `sub %rdx, %rcx; icmp eq %diff, C; select` stored into window and reloaded!
      R"(
define i64 @neg_sub_icmp_select_store(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %p0, align 1
  %diff = sub i64 %rdx, %rcx
  %cmp = icmp eq i64 %diff, 1048576
  %off_s = select i1 %cmp, i64 1048576, i64 0
  store i64 %off_s, ptr addrspace(1) %p0, align 1
  %off = load i64, ptr addrspace(1) %p0, align 1
  %dyn = add i64 %rcx, %off
  %dp = inttoptr i64 %dyn to ptr addrspace(1)
  store i64 2, ptr addrspace(1) %dp, align 1
  %v = load i64, ptr addrspace(1) %p0, align 1
  ret i64 %v
})",
  };
  for (const char* nir : neg_disjoint_dyn) {
    auto mn = karyo::LiftedModule::from_ir(nir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mn, nullptr);
    EXPECT_EQ(karyo::passes::promote_symbolic_stack_window(mn->module(), karyo::Arch::X86_64, 4096, 2, true), 0u)
        << mn->to_ir_string();
  }

  // Positive: pure `bswap`/`fshl` intrinsics + window load in dynamic `%rcx` offset + wrap-flag
  // `icmp ult %rdx, -8` + read-only `[%rdx+8]` + post-`%rcx`-load disjoint `[%rdx+16]` shrinking.
  {
    const std::string ir_enigma_like = R"(
declare i64 @llvm.bswap.i64(i64) #0
declare i64 @llvm.fshl.i64(i64, i64, i64) #0
define i64 @hdl_enigma_like(i64 %rcx, i64 %rdx) {
entry:
  %p0 = inttoptr i64 %rdx to ptr addrspace(1)
  %imm = load i64, ptr addrspace(1) %p0, align 1
  store i64 100, ptr addrspace(1) %p0, align 1
  %wrap = icmp ult i64 %rdx, -8
  br i1 %wrap, label %join, label %alt
alt:
  %c_a = add i64 %rcx, 176
  %c_p = inttoptr i64 %c_a to ptr addrspace(1)
  %cv = load i64, ptr addrspace(1) %c_p, align 1
  br label %join
join:
  %s = phi i64 [ 7, %entry ], [ %cv, %alt ]
  %b = call i64 @llvm.bswap.i64(i64 %imm)
  %r = call i64 @llvm.fshl.i64(i64 %b, i64 %b, i64 11)
  %dyn = add i64 %rcx, %r
  %dp = inttoptr i64 %dyn to ptr addrspace(1)
  %dv = load i64, ptr addrspace(1) %dp, align 1
  %p8_a = add i64 %rdx, 8
  %p8 = inttoptr i64 %p8_a to ptr addrspace(1)
  %ro = load i64, ptr addrspace(1) %p8, align 1
  %p16_a = add i64 %rdx, 16
  %p16 = inttoptr i64 %p16_a to ptr addrspace(1)
  %v16 = load i64, ptr addrspace(1) %p16, align 1
  %nv16 = add i64 %v16, %ro
  store i64 %nv16, ptr addrspace(1) %p16, align 1
  %cur = load i64, ptr addrspace(1) %p0, align 1
  %out = add i64 %cur, %dv
  %out2 = add i64 %out, %s
  store i64 %out2, ptr addrspace(1) %p0, align 1
  ret i64 %out2
}
attributes #0 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
)";
    auto me = karyo::LiftedModule::from_ir(ir_enigma_like, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(me, nullptr);
    // `[%rdx+0]` (4 accesses) promotes cleanly while read-only `[%rdx+8]` and post-load `[%rdx+16]` stay in place.
    EXPECT_EQ(karyo::passes::promote_symbolic_stack_window(me->module(), karyo::Arch::X86_64, 4096, 2, true), 4u);
    ASSERT_TRUE(me->verify(&err)) << err << "\n" << me->to_ir_string();
  }

  // `localize_stack_frame`: unsigned comparisons between strictly in-bounds
  // `(ptrtoint %static_alloca) + C` (`C < alloc_sz`) fold directly, while `C == alloc_sz` stays untouched.
  {
    const std::string ir_nuw = R"(
define i1 @cstack_bounds_cmp(i1 %sel) {
entry:
  %karyo_cstack = alloca [65576 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %a = add i64 %base, 65120
  %b = add i64 %base, 65376
  %oob = add i64 %base, 65576
  %c1 = icmp ult i64 %b, %a
  %c2 = icmp ult i64 %oob, %a
  %res = select i1 %sel, i1 %c1, i1 %c2
  ret i1 %res
}
)";
    auto mn = karyo::LiftedModule::from_ir(ir_nuw, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mn, nullptr);
    EXPECT_EQ(karyo::passes::localize_stack_frame(mn->module(), karyo::Arch::X86_64), 1u);
    const std::string ir_after = mn->to_ir_string();
    EXPECT_NE(ir_after.find("select i1 %sel, i1 false, i1 %c2"), std::string::npos) << ir_after;
    EXPECT_NE(ir_after.find("%c2 = icmp ult i64 %oob, %a"), std::string::npos) << ir_after;

    // Adversarial negative: Arch::X86 (`ptr_bits=32`) on 64-bit DataLayout truncating `ptrtoint`
    // MUST fail closed because truncated low 32 bits can wrap even for `off < alloc_sz`.
    const std::string ir_trunc = R"(
define i1 @cstack_trunc_ptrtoint() {
entry:
  %karyo_cstack = alloca [65576 x i8], align 16
  %base32 = ptrtoint ptr %karyo_cstack to i32
  %a = add i32 %base32, 65120
  %b = add i32 %base32, 65376
  %c = icmp ult i32 %b, %a
  ret i1 %c
}
)";
    auto mt = karyo::LiftedModule::from_ir(ir_trunc, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mt, nullptr);
    EXPECT_EQ(karyo::passes::localize_stack_frame(mt->module(), karyo::Arch::X86), 0u) << mt->to_ir_string();
  }
}

TEST(GeneralPassUpgradesTest, FoldConstOverlayLoopsPositiveAndNegative) {
  karyo::OverlayMap ov;
  // 0x140002028: "FizzBuzz\0" (len 8)
  // 0x140002040: "Fizz\0" (len 4)
  // 0x14000205c: " \0" (len 1), 0x140002060: "\n\0" (len 1)
  // 0x140002080: UTF-16LE L"AB\0" (6 bytes, wcslen == 2)
  // 0x1400020A0: 4-byte table {10, 20, 30, 40} (sum == 100)
  // 0x1400020B0: "ABCD", 0x1400020C0: "ABXD" (first diff at idx 2)
  const std::string fb = std::string("FizzBuzz\0", 9);
  const std::string fz = std::string("Fizz\0", 5);
  const std::string sp = std::string(" \0", 2);
  const std::string nl = std::string("\n\0", 2);
  ov.add_region(0x140002028ULL, std::vector<uint8_t>(fb.begin(), fb.end()), karyo::MemoryMutability::Constant);
  ov.add_region(0x140002040ULL, std::vector<uint8_t>(fz.begin(), fz.end()), karyo::MemoryMutability::Constant);
  ov.add_region(0x14000205CULL, std::vector<uint8_t>(sp.begin(), sp.end()), karyo::MemoryMutability::Constant);
  ov.add_region(0x140002060ULL, std::vector<uint8_t>(nl.begin(), nl.end()), karyo::MemoryMutability::Constant);
  ov.add_region(0x140002080ULL, std::vector<uint8_t>{'A', 0, 'B', 0, 0, 0}, karyo::MemoryMutability::Constant);
  ov.add_region(0x1400020A0ULL, std::vector<uint8_t>{10, 20, 30, 40}, karyo::MemoryMutability::Constant);
  ov.add_region(0x1400020B0ULL, std::vector<uint8_t>{'A', 'B', 'C', 'D'}, karyo::MemoryMutability::Constant);
  ov.add_region(0x1400020C0ULL, std::vector<uint8_t>{'A', 'B', 'X', 'D'}, karyo::MemoryMutability::Constant);

  // 1. Positive: O3-reordered `%nxt = add %phi, 1`, 2-const `select + or disjoint 1`, and
  //    `zext i1` init on "Fizz\0"; confirm pure `overlay_fold` does NOT touch loops.
  {
    const std::string ir = R"(
define i64 @strlen_pos(i1 %c, i1 %b) {
entry:
  br label %l1
l1:
  %p1 = phi i64 [ 0, %entry ], [ %n1, %l1 ]
  %n1 = add i64 %p1, 1
  %a1 = add i64 %p1, 5368717352
  %ptr1 = inttoptr i64 %a1 to ptr addrspace(1)
  %ch1 = load i8, ptr addrspace(1) %ptr1, align 1
  %z1 = icmp eq i8 %ch1, 0
  br i1 %z1, label %mid1, label %l1
mid1:
  %sel = select i1 %c, i64 5368717404, i64 5368717408
  %sel1 = or disjoint i64 %sel, 1
  br label %l2
l2:
  %p2 = phi i64 [ 0, %mid1 ], [ %n2, %l2 ]
  %n2 = add i64 %p2, 1
  %a2 = add i64 %sel1, %p2
  %ptr2 = inttoptr i64 %a2 to ptr addrspace(1)
  %ch2 = load i8, ptr addrspace(1) %ptr2, align 1
  %z2 = icmp eq i8 %ch2, 0
  br i1 %z2, label %mid2, label %l2
mid2:
  %zinit = zext i1 %b to i64
  br label %l3
l3:
  %p3 = phi i64 [ %zinit, %mid2 ], [ %n3, %l3 ]
  %a3 = add i64 %p3, 5368717376
  %ptr3 = inttoptr i64 %a3 to ptr addrspace(1)
  %ch3 = load i8, ptr addrspace(1) %ptr3, align 1
  %z3 = icmp ne i8 %ch3, 0
  %n3 = add i64 %p3, 1
  br i1 %z3, label %l3, label %done
done:
  %s1 = add i64 %p1, %n2
  %s2 = add i64 %s1, %n3
  ret i64 %s2
}
)";
    auto m = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m, nullptr);
    bool ov_cfg = false;
    EXPECT_EQ(karyo::passes::fold_overlay_constants(m->module(), karyo::Arch::X86_64, ov, false, &ov_cfg), 0u);
    EXPECT_FALSE(ov_cfg);
    bool cfg_changed = false;
    EXPECT_EQ(karyo::passes::fold_const_overlay_loops(m->module(), karyo::Arch::X86_64, ov, 256, false, &cfg_changed),
              3u);
    EXPECT_TRUE(cfg_changed);
    m->run_passes("function(simplifycfg,instcombine<max-iterations=4;no-verify-fixpoint>)");
    std::string err;
    ASSERT_TRUE(m->verify(&err)) << err << "\n" << m->to_ir_string();
    // p1=8 + n2=1 + n3=5 == 14
    EXPECT_NE(m->to_ir_string().find("ret i64 14"), std::string::npos) << m->to_ir_string();
  }

  // 2. Positive general loops: unequal-length 2-const `select` (correlated safely even without `noundef`),
  //    UTF-16 `wcslen`, multi-PHI checksum accumulator, and dual-pointer `memcmp` loop.
  {
    const std::string ir_gen = R"(
define i64 @unequal_select_strlen(i1 %c) {
entry:
  %sel = select i1 %c, i64 5368717352, i64 5368717376
  br label %l1
l1:
  %p1 = phi i64 [ 0, %entry ], [ %n1, %l1 ]
  %n1 = add i64 %p1, 1
  %a1 = add i64 %sel, %p1
  %ptr1 = inttoptr i64 %a1 to ptr addrspace(1)
  %ch1 = load i8, ptr addrspace(1) %ptr1, align 1
  %z1 = icmp eq i8 %ch1, 0
  br i1 %z1, label %done, label %l1
done:
  ret i64 %p1
}

define i64 @wcslen_const() {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %ni, %loop ]
  %off = shl i64 %i, 1
  %addr = add i64 %off, 5368717440
  %p = inttoptr i64 %addr to ptr addrspace(1)
  %w = load i16, ptr addrspace(1) %p, align 2
  %z = icmp eq i16 %w, 0
  %ni = add i64 %i, 1
  br i1 %z, label %done, label %loop
done:
  ret i64 %i
}

define i32 @checksum_const() {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %ni, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %nacc, %loop ]
  %addr = add i64 %i, 5368717472
  %p = inttoptr i64 %addr to ptr addrspace(1)
  %b = load i8, ptr addrspace(1) %p, align 1
  %bz = zext i8 %b to i32
  %nacc = add i32 %acc, %bz
  %ni = add i64 %i, 1
  %donec = icmp eq i64 %ni, 4
  br i1 %donec, label %done, label %loop
done:
  ret i32 %nacc
}

define i64 @memcmp_const() {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %ni, %loop ]
  %pa = inttoptr i64 5368717488 to ptr addrspace(1)
  %pb = inttoptr i64 5368717504 to ptr addrspace(1)
  %ga = getelementptr i8, ptr addrspace(1) %pa, i64 %i
  %gb = getelementptr i8, ptr addrspace(1) %pb, i64 %i
  %va = load i8, ptr addrspace(1) %ga, align 1
  %vb = load i8, ptr addrspace(1) %gb, align 1
  %diff = icmp ne i8 %va, %vb
  %ni = add i64 %i, 1
  br i1 %diff, label %done, label %loop
done:
  ret i64 %i
}
)";
    auto mg = karyo::LiftedModule::from_ir(ir_gen, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mg, nullptr);
    mg->run_passes(
        "fold_const_overlay_loops<max_iters=64;trust_const=0>,function(simplifycfg,instcombine<max-iterations=4;no-"
        "verify-fixpoint>)",
        &ov);
    std::string err;
    ASSERT_TRUE(mg->verify(&err)) << err << "\n" << mg->to_ir_string();
    const std::string out = mg->to_ir_string();
    EXPECT_NE(out.find("select i1"), std::string::npos) << out;
    EXPECT_NE(out.find("i64 8, i64 4"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i64 2"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i32 100"), std::string::npos) << out;
    EXPECT_EQ(out.find("load i8"), std::string::npos) << out;
    EXPECT_EQ(out.find("load i16"), std::string::npos) << out;
    // Invalid parameter parsing must throw.
    EXPECT_THROW(mg->run_passes("fold_const_overlay_loops<max_iters=0>", &ov), std::runtime_error);
    EXPECT_THROW(mg->run_passes("fold_const_overlay_loops<bad=1>", &ov), std::runtime_error);
  }

  // 3. Adversarial negatives: `zext i1` init reading past NUL into unmapped memory, aliasing
  //    static store (even with `trust_const=true`), max_iters exceeded, and 2 independent `i1` leaves.
  const char* neg_cases[] = {
      // zext i1 init (max_init=1) reads unmapped byte after "\0"
      R"(
define i64 @neg_init_past_nul(i1 %b) {
entry:
  %zi = zext i1 %b to i64
  br label %l1
l1:
  %p1 = phi i64 [ %zi, %entry ], [ %n1, %l1 ]
  %n1 = add i64 %p1, 1
  %a1 = add i64 %p1, 5368717405
  %ptr1 = inttoptr i64 %a1 to ptr addrspace(1)
  %ch1 = load i8, ptr addrspace(1) %ptr1, align 1
  %z1 = icmp eq i8 %ch1, 0
  br i1 %z1, label %done, label %l1
done:
  ret i64 %p1
})",
      // Aliasing static store to "Fizz\0" + 2 must block even with `trust_const=true`
      R"(
define i64 @neg_alias_store() {
entry:
  %wp = inttoptr i64 5368717378 to ptr addrspace(1)
  store i8 0, ptr addrspace(1) %wp, align 1
  br label %l1
l1:
  %p1 = phi i64 [ 0, %entry ], [ %n1, %l1 ]
  %n1 = add i64 %p1, 1
  %a1 = add i64 %p1, 5368717376
  %ptr1 = inttoptr i64 %a1 to ptr addrspace(1)
  %ch1 = load i8, ptr addrspace(1) %ptr1, align 1
  %z1 = icmp eq i8 %ch1, 0
  br i1 %z1, label %done, label %l1
done:
  ret i64 %p1
})",
      // Two independent boolean leaves must fail closed
      R"(
define i64 @neg_two_leaves(i1 %c1, i1 %c2) {
entry:
  %sel = select i1 %c1, i64 5368717352, i64 5368717376
  %zi = zext i1 %c2 to i64
  br label %l1
l1:
  %p1 = phi i64 [ %zi, %entry ], [ %n1, %l1 ]
  %n1 = add i64 %p1, 1
  %a1 = add i64 %sel, %p1
  %ptr1 = inttoptr i64 %a1 to ptr addrspace(1)
  %ch1 = load i8, ptr addrspace(1) %ptr1, align 1
  %z1 = icmp eq i8 %ch1, 0
  br i1 %z1, label %done, label %l1
done:
  ret i64 %p1
})",
  };
  for (const char* nir : neg_cases) {
    auto mn = karyo::LiftedModule::from_ir(nir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mn, nullptr);
    EXPECT_EQ(karyo::passes::fold_const_overlay_loops(mn->module(), karyo::Arch::X86_64, ov, 256, /*trust_const=*/true),
              0u)
        << mn->to_ir_string();
  }
  // 4. Negative: `max_iters` cap exceeded ("FizzBuzz\0" needs 9 iterations, cap=4).
  {
    const std::string ir_cap = R"(
define i64 @neg_cap() {
entry:
  br label %l1
l1:
  %p1 = phi i64 [ 0, %entry ], [ %n1, %l1 ]
  %n1 = add i64 %p1, 1
  %a1 = add i64 %p1, 5368717352
  %ptr1 = inttoptr i64 %a1 to ptr addrspace(1)
  %ch1 = load i8, ptr addrspace(1) %ptr1, align 1
  %z1 = icmp eq i8 %ch1, 0
  br i1 %z1, label %done, label %l1
done:
  ret i64 %p1
})";
    auto mc = karyo::LiftedModule::from_ir(ir_cap, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mc, nullptr);
    EXPECT_EQ(karyo::passes::fold_const_overlay_loops(mc->module(), karyo::Arch::X86_64, ov, 4, true), 0u);
  }
  // 5. Adversarial negative: narrow `i32` `inttoptr` wrapping base in `gep` form must NOT
  //    evaluate arithmetic at 64-bit width (`0x1000` vs `0x100001000`).
  {
    karyo::OverlayMap ov_narrow;
    const std::string s1 = std::string("A\0", 2);
    const std::string s4 = std::string("ABCD\0", 5);
    ov_narrow.add_region(0x1000ULL, std::vector<uint8_t>(s1.begin(), s1.end()), karyo::MemoryMutability::Constant);
    ov_narrow.add_region(0x100001000ULL, std::vector<uint8_t>(s4.begin(), s4.end()), karyo::MemoryMutability::Constant);
    const std::string ir_narrow = R"(
define i64 @neg_narrow_inttoptr(i1 %c) {
entry:
  %sel32 = select i1 %c, i32 -16, i32 -16
  %b32 = add i32 %sel32, 4112
  %bp = inttoptr i32 %b32 to ptr addrspace(1)
  br label %l1
l1:
  %p1 = phi i64 [ 0, %entry ], [ %n1, %l1 ]
  %n1 = add i64 %p1, 1
  %gp = getelementptr i8, ptr addrspace(1) %bp, i64 %p1
  %ch1 = load i8, ptr addrspace(1) %gp, align 1
  %z1 = icmp eq i8 %ch1, 0
  br i1 %z1, label %done, label %l1
done:
  ret i64 %p1
}
)";
    auto mn = karyo::LiftedModule::from_ir(ir_narrow, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mn, nullptr);
    EXPECT_EQ(karyo::passes::fold_const_overlay_loops(mn->module(), karyo::Arch::X86_64, ov_narrow, 256, true), 0u)
        << mn->to_ir_string();
  }
  // 6. Adversarial soundness: potentially-`undef` `i1 %c` with 2 live-outs must freeze the
  //    correlation condition so both live-outs cannot diverge on `undef`.
  {
    const std::string ir_two_lo = R"(
define i64 @undef_two_liveouts(i1 %c) {
entry:
  %sel = select i1 %c, i64 5368717352, i64 5368717376
  br label %l1
l1:
  %p1 = phi i64 [ 0, %entry ], [ %n1, %l1 ]
  %n1 = add i64 %p1, 1
  %a1 = add i64 %sel, %p1
  %ptr1 = inttoptr i64 %a1 to ptr addrspace(1)
  %ch1 = load i8, ptr addrspace(1) %ptr1, align 1
  %z1 = icmp eq i8 %ch1, 0
  br i1 %z1, label %done, label %l1
done:
  %diff = sub i64 %n1, %p1
  ret i64 %diff
}
)";
    auto mu = karyo::LiftedModule::from_ir(ir_two_lo, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mu, nullptr);
    EXPECT_EQ(karyo::passes::fold_const_overlay_loops(mu->module(), karyo::Arch::X86_64, ov, 256, false), 1u);
    const std::string ir_out = mu->to_ir_string();
    EXPECT_NE(ir_out.find("freeze i1"), std::string::npos) << ir_out;
    std::string err;
    ASSERT_TRUE(mu->verify(&err)) << err << "\n" << ir_out;
  }
  // 7. Adversarial soundness: folding Loop 1 turns a dynamic store into a static overlapping store
  //    that must invalidate `TargetWriteSummary` and block Loop 2 even under `trust_const=true`.
  {
    const std::string ir_stale_tws = R"(
define i64 @stale_tws_two_loops() {
entry:
  br label %l1
l1:
  %p1 = phi i64 [ 0, %entry ], [ %n1, %l1 ]
  %n1 = add i64 %p1, 1
  %a1 = add i64 %p1, 5368717376
  %ptr1 = inttoptr i64 %a1 to ptr addrspace(1)
  %ch1 = load i8, ptr addrspace(1) %ptr1, align 1
  %z1 = icmp eq i8 %ch1, 0
  br i1 %z1, label %mid, label %l1
mid:
  store i8 65, ptr addrspace(1) %ptr1, align 1
  br label %l2
l2:
  %p2 = phi i64 [ 0, %mid ], [ %n2, %l2 ]
  %n2 = add i64 %p2, 1
  %a2 = add i64 %p2, 5368717376
  %ptr2 = inttoptr i64 %a2 to ptr addrspace(1)
  %ch2 = load i8, ptr addrspace(1) %ptr2, align 1
  %z2 = icmp eq i8 %ch2, 0
  br i1 %z2, label %done, label %l2
done:
  ret i64 %p2
}
)";
    auto ms = karyo::LiftedModule::from_ir(ir_stale_tws, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(ms, nullptr);
    EXPECT_EQ(karyo::passes::fold_const_overlay_loops(ms->module(), karyo::Arch::X86_64, ov, 256, /*trust_const=*/true),
              1u)
        << ms->to_ir_string();
    std::string err;
    ASSERT_TRUE(ms->verify(&err)) << err << "\n" << ms->to_ir_string();
  }
}

TEST(GeneralPassUpgradesTest, FunctionSummaryCallingConvThunkAndChkstk) {
  karyo::Disassembler dis32(karyo::Arch::X86);

  // 1. x86-32 `thiscall` (`mov eax, [ecx+4]; ret 4`)
  {
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, {0x8B, 0x41, 0x04, 0xC2, 0x04, 0x00}, karyo::MemoryMutability::Constant, ".text");
    auto s = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(s.analyzed);
    EXPECT_TRUE(s.complete);
    EXPECT_TRUE(s.has_consistent_ret_pop);
    EXPECT_EQ(s.stdcall_pop_bytes, 4u);
    EXPECT_EQ(s.observed_ret_pop, std::optional<uint32_t>(4u));
    EXPECT_EQ(s.inferred_calling_conv, "thiscall");
    EXPECT_EQ(s.abi_input_regs, (std::vector<std::string>{"ECX"}));
    EXPECT_FALSE(s.is_chkstk_probe);
    EXPECT_EQ(s.end_va, 0x00401006ULL);
  }

  // 2. x86-32 `fastcall` (`lea eax, [ecx+edx]; ret 8`) + leading direct `jmp` thunk
  {
    karyo::OverlayMap ov;
    // Thunk at 0x401000 -> jmp 0x401010 (rel32 = +11)
    ov.add_region(0x00401000ULL, {0xE9, 0x0B, 0x00, 0x00, 0x00}, karyo::MemoryMutability::Constant, ".text");
    // Target at 0x401010: lea eax, [ecx+edx]; ret 8
    ov.add_region(0x00401010ULL, {0x8D, 0x04, 0x11, 0xC2, 0x08, 0x00}, karyo::MemoryMutability::Constant, ".text");
    auto s = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(s.analyzed);
    EXPECT_TRUE(s.complete);
    EXPECT_EQ(s.thunk_target, std::optional<karyo::VA>(0x00401010ULL));
    EXPECT_EQ(s.stdcall_pop_bytes, 8u);
    EXPECT_EQ(s.inferred_calling_conv, "fastcall");
    EXPECT_EQ(s.abi_input_regs, (std::vector<std::string>{"ECX", "EDX"}));
  }

  // 3. Non-leaf x86-32 function with `call` + `ret 4`: `stdcall_pop_bytes` fails closed (0),
  //    while `observed_ret_pop` records `4` and `inferred_calling_conv` reports `stdcall`.
  {
    karyo::OverlayMap ov;
    // sub esp, 4; call 0x401020; add esp, 4; ret 4
    ov.add_region(0x00401000ULL, {0x83, 0xEC, 0x04, 0xE8, 0x18, 0x00, 0x00, 0x00, 0x83, 0xC4, 0x04, 0xC2, 0x04, 0x00},
                  karyo::MemoryMutability::Constant, ".text");
    auto s = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(s.analyzed);
    EXPECT_EQ(s.stdcall_pop_bytes, 0u);
    EXPECT_FALSE(s.has_consistent_ret_pop);
    EXPECT_EQ(s.observed_ret_pop, std::optional<uint32_t>(4u));
    EXPECT_EQ(s.inferred_calling_conv, "stdcall");
  }

  // 4. Classic MSVC x86-32 `__chkstk` probe helper
  {
    // push ecx; lea ecx, [esp+4]; sub ecx, eax; sbb eax, eax; not eax; and ecx, eax;
    // mov eax, esp; and eax, 0xfffff000;
    // loop: cmp ecx, eax; jb probe; mov eax, ecx; pop ecx; xchg eax, esp; mov eax, [eax]; mov [esp], eax; ret;
    // probe: sub eax, 0x1000; test [eax], eax; jmp loop
    const std::vector<uint8_t> chkstk = {
        0x51,                          // push ecx
        0x8D, 0x4C, 0x24, 0x04,        // lea ecx, [esp+4]
        0x2B, 0xC8,                    // sub ecx, eax
        0x1B, 0xC0,                    // sbb eax, eax
        0xF7, 0xD0,                    // not eax
        0x23, 0xC8,                    // and ecx, eax
        0x8B, 0xC4,                    // mov eax, esp
        0x25, 0x00, 0xF0, 0xFF, 0xFF,  // and eax, 0xfffff000
        // loop (offset 20):
        0x3B, 0xC8,        // cmp ecx, eax
        0x72, 0x0A,        // jb probe (+10 -> offset 34)
        0x8B, 0xC1,        // mov eax, ecx
        0x59,              // pop ecx
        0x94,              // xchg eax, esp
        0x8B, 0x00,        // mov eax, [eax]
        0x89, 0x04, 0x24,  // mov [esp], eax
        0xC3,              // ret
        // probe (offset 34):
        0x2D, 0x00, 0x10, 0x00, 0x00,  // sub eax, 0x1000
        0x85, 0x00,                    // test [eax], eax
        0xEB, 0xE9,                    // jmp loop (-23 -> offset 20)
    };
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, chkstk, karyo::MemoryMutability::Constant, ".text");
    auto s = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(s.analyzed);
    EXPECT_TRUE(s.is_chkstk_probe);
    EXPECT_TRUE(s.inferred_calling_conv.empty());
    EXPECT_EQ(s.end_va, 0x00401000ULL + chkstk.size());
  }

  // 5. EDX-only `fastcall` (`mov eax, edx; ret 4`) and non-`__chkstk` leaf with `cmp 0x1000` + `test [ecx], eax`
  {
    karyo::OverlayMap ov;
    // mov eax, edx; ret 4
    ov.add_region(0x00401000ULL, {0x89, 0xD0, 0xC2, 0x04, 0x00}, karyo::MemoryMutability::Constant, ".text");
    auto s = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(s.analyzed);
    EXPECT_EQ(s.inferred_calling_conv, "fastcall");
    EXPECT_EQ(s.abi_input_regs, (std::vector<std::string>{"EDX"}));
  }
  {
    karyo::OverlayMap ov;
    // push ebp; mov ebp, esp; cmp eax, 0x1000; test [ecx], eax; pop ebp; ret 4 (no SP pivot, ret 4 -> NOT __chkstk)
    ov.add_region(0x00401000ULL, {0x55, 0x89, 0xE5, 0x3D, 0x00, 0x10, 0x00, 0x00, 0x85, 0x01, 0x5D, 0xC2, 0x04, 0x00},
                  karyo::MemoryMutability::Constant, ".text");
    auto s = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(s.analyzed);
    EXPECT_FALSE(s.is_chkstk_probe);
  }
}

}  // namespace
