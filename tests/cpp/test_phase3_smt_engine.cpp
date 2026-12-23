#include <gtest/gtest.h>
#include <karyo/disasm.hpp>
#include <karyo/finite_domain.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/overlay.hpp>
#include <karyo/project.hpp>
#include <karyo/smt_engine.hpp>
#include <karyo/smt_ir_eval.hpp>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <karyo/smt.hpp>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <vector>

TEST(Phase3SmtTest, VerifyEquivProvesMBAAndCatches64BitMagicCornerCase) {
  // Function A: MBA `(rcx ^ rdx) + 2*(rcx & rdx)`
  std::vector<uint8_t> mba_code = {
      0x48, 0x89, 0xC8,  // mov rax, rcx
      0x48, 0x31, 0xD0,  // xor rax, rdx
      0x49, 0x89, 0xCA,  // mov r10, rcx
      0x49, 0x21, 0xD2,  // and r10, rdx
      0x49, 0xD1, 0xE2,  // shl r10, 1
      0x4C, 0x01, 0xD0,  // add rax, r10
      0xC3,              // ret
  };
  // Function B: Clean `lea rax, [rcx + rdx]; ret`
  std::vector<uint8_t> clean_code = {
      0x48, 0x8D, 0x04, 0x11,  // lea rax, [rcx + rdx]
      0xC3,
  };

  karyo::OverlayMap ov_a, ov_b;
  ov_a.add_region(0x140001000ULL, mba_code, karyo::MemoryMutability::Constant);
  ov_b.add_region(0x140001000ULL, clean_code, karyo::MemoryMutability::Constant);

  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);

  auto mod_a = lifter.lift_cfg(dis.build_cfg(ov_a, 0x140001000ULL), ov_a, "mba");
  auto mod_b = lifter.lift_cfg(dis.build_cfg(ov_b, 0x140001000ULL), ov_b, "clean");

  auto proof = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
  EXPECT_TRUE(proof.equivalent) << proof.reason;
  EXPECT_EQ(proof.status, karyo::EquivStatus::Proven);
  EXPECT_TRUE(proof.fuzz_passed);

  // Function C: Subtly buggy rewrite that only diverges when rcx == 0xDEADBEEF13370000ULL
  // (1-in-2^64 corner case that random fuzzing passes, proving Stage 2 Bitwuzla catches it!):
  //   movabs r10, 0xDEADBEEF13370000  (49 ba 00 00 37 13 ef be ad de)
  //   cmp rcx, r10                    (4c 39 d1)
  //   je bug                          (74 05)
  //   lea rax, [rcx + rdx]            (48 8d 04 11)
  //   ret                             (c3)
  // bug:
  //   xor eax, eax                    (31 c0)
  //   ret                             (c3)
  std::vector<uint8_t> buggy_code = {
      0x49, 0xBA, 0x00, 0x00, 0x37, 0x13, 0xEF, 0xBE, 0xAD, 0xDE, 0x4C, 0x39,
      0xD1, 0x74, 0x05, 0x48, 0x8D, 0x04, 0x11, 0xC3, 0x31, 0xC0, 0xC3,
  };
  karyo::OverlayMap ov_c;
  ov_c.add_region(0x140001000ULL, buggy_code, karyo::MemoryMutability::Constant);
  auto mod_c = lifter.lift_cfg(dis.build_cfg(ov_c, 0x140001000ULL), ov_c, "buggy");

  auto refute = karyo::SmtEngine::verify_equiv(*mod_b, *mod_c);
  EXPECT_FALSE(refute.equivalent);
  EXPECT_EQ(refute.status, karyo::EquivStatus::CounterexampleFound);
  EXPECT_TRUE(refute.fuzz_passed);  // Random fuzzing missed the 64-bit magic, Bitwuzla caught it!
  ASSERT_TRUE(refute.counterexample.contains("rcx"));
  EXPECT_EQ(refute.counterexample.at("rcx"), 0xDEADBEEF13370000ULL);
}

TEST(Phase3SmtTest, OpaquePredicatePassEliminatesConsecutiveProductParityBranch) {
  // Number-theoretic opaque predicate: `(rcx * (rcx + 1)) & 1 != 0` is ALWAYS FALSE!
  //   lea rax, [rcx + 1]        (48 8d 41 01)
  //   imul rax, rcx             (48 0f af c1)
  //   test al, 1                (a8 01)
  //   jnz bogus                 (75 05)
  //   lea rax, [rcx + 7]        (48 8d 41 07)
  //   ret                       (c3)
  // bogus:
  //   mov eax, 0xdead           (b8 ad de 00 00)
  //   ret                       (c3)
  std::vector<uint8_t> code = {
      0x48, 0x8D, 0x41, 0x01, 0x48, 0x0F, 0xAF, 0xC1, 0xA8, 0x01, 0x75, 0x05,
      0x48, 0x8D, 0x41, 0x07, 0xC3, 0xB8, 0xAD, 0xDE, 0x00, 0x00, 0xC3,
  };

  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant);
  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(ov, 0x140001000ULL);
  ASSERT_EQ(cfg.blocks.size(), 3u);

  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::LiftOptions baseline_opts;
  baseline_opts.opt_pipeline = "default<O2>";
  auto before = lifter.lift_cfg(cfg, ov, "opaque_before", baseline_opts);

  karyo::LiftOptions smt_opts;
  smt_opts.opt_pipeline = "mem2reg,instcombine,smt_opaque_pred,simplifycfg,adce,instcombine";
  auto after = lifter.lift_cfg(cfg, ov, "opaque_after", smt_opts);

  std::string err;
  ASSERT_TRUE(after->verify(&err)) << err;
  // Dead 0xdead (57005) block is completely eliminated!
  EXPECT_EQ(after->to_ir_string().find("57005"), std::string::npos) << after->to_ir_string();
  EXPECT_EQ(after->metrics().block_count, 1u) << after->to_ir_string();

  // Prove before and after are bit-exact equivalent!
  auto proof = karyo::SmtEngine::verify_equiv(*before, *after);
  EXPECT_TRUE(proof.equivalent) << proof.reason;
}

TEST(Phase3SmtTest, InterleavedIndirectJumpTableCFGRecovery) {
  // Jump-table dispatch at 0x140001000 with 4 targets stored at 0x140002000:
  //   0x140001000: and ecx, 3                     (83 e1 03)
  //   0x140001003: movabs r10, 0x140002000        (49 ba 00 20 00 40 01 00 00 00)
  //   0x14000100d: mov rax, [r10 + rcx*8]         (49 8b 04 ca)
  //   0x140001011: jmp rax                        (ff e0)
  // Targets at 0x140001030, 0x140001040, 0x140001050, 0x140001060:
  std::vector<uint8_t> text(0x80, 0xCC);
  std::vector<uint8_t> dispatch = {
      0x83, 0xE1, 0x03, 0x49, 0xBA, 0x00, 0x20, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00, 0x49, 0x8B, 0x04, 0xCA, 0xFF, 0xE0,
  };
  std::memcpy(text.data(), dispatch.data(), dispatch.size());

  auto put_case = [&](size_t off, uint8_t val) {
    uint8_t c[6] = {0xB8, val, 0x00, 0x00, 0x00, 0xC3};  // mov eax, val; ret
    std::memcpy(text.data() + off, c, 6);
  };
  put_case(0x30, 11);
  put_case(0x40, 22);
  put_case(0x50, 33);
  put_case(0x60, 44);

  std::vector<uint8_t> jtable(32, 0);
  uint64_t targets[4] = {0x140001030ULL, 0x140001040ULL, 0x140001050ULL, 0x140001060ULL};
  std::memcpy(jtable.data(), targets, sizeof(targets));

  auto ws_dir = std::filesystem::temp_directory_path() / "karyo_test_smt_jtable.karyo";
  std::filesystem::remove_all(ws_dir);

  auto proj = karyo::Project::from_raw_code(karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL, text, ws_dir.string());
  karyo::OverlayMap ov = proj->image().clone_overlay();
  ov.add_region(0x140002000ULL, jtable, karyo::MemoryMutability::Constant, "jump_table");

  // Static CFG has only 1 block with an unresolved indirect jump
  auto static_cfg = proj->build_cfg(0x140001000ULL, &ov);
  EXPECT_EQ(static_cfg.blocks.size(), 1u);
  EXPECT_EQ(static_cfg.unresolved_indirect_blocks.size(), 1u);

  // Interleaved Bitwuzla recovery discovers all 4 targets and re-lifts into SwitchInst!
  auto rep = proj->resolve_indirect_jumps(0x140001000ULL, &ov);
  EXPECT_EQ(rep.cfg.blocks.size(), 5u);
  EXPECT_TRUE(rep.cfg.unresolved_indirect_blocks.empty());
  ASSERT_TRUE(rep.resolved_edges.contains(0x140001011ULL));
  EXPECT_EQ(rep.resolved_edges.at(0x140001011ULL).size(), 4u);

  std::string err;
  ASSERT_TRUE(rep.module->verify(&err)) << err;
  EXPECT_NE(rep.module->to_ir_string().find("switch"), std::string::npos) << rep.module->to_ir_string();

  proj.reset();
  std::filesystem::remove_all(ws_dir);
}

TEST(Phase3SmtTest, VerifyEquivRejectsUndefAndPoisonConcretization) {
  auto mod_undef = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  ret i32 undef
}
)",
                                                karyo::Arch::X86_64);
  auto mod_zero = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  ret i32 0
}
)",
                                               karyo::Arch::X86_64);
  ASSERT_NE(mod_undef, nullptr);
  ASSERT_NE(mod_zero, nullptr);

  // `ret i32 undef` vs `ret i32 0` must NOT be proven equivalent, and concrete fuzzing must bail.
  auto res_undef = karyo::SmtEngine::verify_equiv(*mod_undef, *mod_zero);
  EXPECT_FALSE(res_undef.equivalent) << res_undef.reason;
  EXPECT_NE(res_undef.status, karyo::EquivStatus::Proven) << res_undef.reason;
  EXPECT_FALSE(res_undef.fuzz_passed);

  // `ret i32 poison` vs `ret i32 0` must fail-closed as Unknown (not Proven).
  auto mod_poison = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  ret i32 poison
}
)",
                                                 karyo::Arch::X86_64);
  ASSERT_NE(mod_poison, nullptr);
  auto res_poison = karyo::SmtEngine::verify_equiv(*mod_poison, *mod_zero);
  EXPECT_FALSE(res_poison.equivalent) << res_poison.reason;
  EXPECT_EQ(res_poison.status, karyo::EquivStatus::Unknown) << res_poison.reason;
  EXPECT_FALSE(res_poison.fuzz_passed);

  // `add i32 %x, undef` vs `add i32 %x, 0` must NOT be proven equivalent.
  auto mod_add_undef = karyo::LiftedModule::from_ir(R"(
define i32 @f(i32 %x) {
entry:
  %r = add i32 %x, undef
  ret i32 %r
}
)",
                                                    karyo::Arch::X86_64);
  auto mod_add_zero = karyo::LiftedModule::from_ir(R"(
define i32 @f(i32 %x) {
entry:
  %r = add i32 %x, 0
  ret i32 %r
}
)",
                                                   karyo::Arch::X86_64);
  ASSERT_NE(mod_add_undef, nullptr);
  ASSERT_NE(mod_add_zero, nullptr);
  auto res_add = karyo::SmtEngine::verify_equiv(*mod_add_undef, *mod_add_zero);
  EXPECT_FALSE(res_add.equivalent) << res_add.reason;
  EXPECT_NE(res_add.status, karyo::EquivStatus::Proven) << res_add.reason;
  EXPECT_FALSE(res_add.fuzz_passed);

  // Two independent `ret i32 undef` functions must also NOT share a single undef symbol.
  auto mod_undef2 = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  ret i32 undef
}
)",
                                                 karyo::Arch::X86_64);
  ASSERT_NE(mod_undef2, nullptr);
  auto res_undef_both = karyo::SmtEngine::verify_equiv(*mod_undef, *mod_undef2);
  EXPECT_FALSE(res_undef_both.equivalent) << res_undef_both.reason;
  EXPECT_NE(res_undef_both.status, karyo::EquivStatus::Proven) << res_undef_both.reason;
}

TEST(Phase3SmtTest, FoldOpaquePredicatesDoesNotFoldUndefOrPoisonComparisons) {
  // `icmp eq i32 undef, undef` must use fresh unconstrained symbols per use site
  // and must NOT fold to constant true.
  auto mod_undef_cmp = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  %c = icmp eq i32 undef, undef
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)",
                                                    karyo::Arch::X86_64);
  ASSERT_NE(mod_undef_cmp, nullptr);
  uint32_t folded_undef = karyo::passes::fold_opaque_predicates(mod_undef_cmp->module(), mod_undef_cmp->arch());
  EXPECT_EQ(folded_undef, 0u) << mod_undef_cmp->to_ir_string();

  // Branch depending on `poison` must NOT fold even if bitvector algebra would collapse it.
  auto mod_poison_cmp = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  %p = and i32 poison, 0
  %c = icmp eq i32 %p, 0
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)",
                                                     karyo::Arch::X86_64);
  ASSERT_NE(mod_poison_cmp, nullptr);
  uint32_t folded_poison = karyo::passes::fold_opaque_predicates(mod_poison_cmp->module(), mod_poison_cmp->arch());
  EXPECT_EQ(folded_poison, 0u) << mod_poison_cmp->to_ir_string();
}

TEST(Phase3SmtTest, VerifyEquivRejectsUBDivRemAndOversizedShiftSemantics) {
  auto make_mod = [](const char* ir) {
    auto m = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(m, nullptr) << ir;
    return m;
  };

  // 1. udiv %x, 0 vs ret -1 (Bitwuzla total udiv returns all-ones on div-by-zero)
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  %q = udiv i32 %x, 0
  ret i32 %q
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  ret i32 -1
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 2. urem %x, 0 vs ret %x (Bitwuzla total urem returns %x on div-by-zero)
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  %r = urem i32 %x, 0
  ret i32 %r
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  ret i32 %x
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 3. sdiv %rcx, -1 vs sub 0, %rcx (diverges on INT_MIN / -1 UB in both concrete and Bitwuzla)
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %rcx) {
entry:
  %q = sdiv i32 %rcx, -1
  ret i32 %q
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %rcx) {
entry:
  %n = sub i32 0, %rcx
  ret i32 %n
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 4. srem %rcx, -1 vs ret 0 (diverges on INT_MIN % -1 UB in both concrete and Bitwuzla)
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %rcx) {
entry:
  %r = srem i32 %rcx, -1
  ret i32 %r
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %rcx) {
entry:
  ret i32 0
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 4b. sdiv with non-register arg name (fuzzing skips edge values, Bitwuzla still catches INT_MIN / -1)
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  %q = sdiv i32 %x, -1
  ret i32 %q
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  %n = sub i32 0, %x
  ret i32 %n
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
  }

  // 5. shl %x, 32 vs ret 0
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  %s = shl i32 %x, 32
  ret i32 %s
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  ret i32 0
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 6. lshr %x, 32 vs ret 0
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  %s = lshr i32 %x, 32
  ret i32 %s
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  ret i32 0
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 7. ashr %x, 32 vs ashr %x, 31
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  %s = ashr i32 %x, 32
  ret i32 %s
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  %s = ashr i32 %x, 31
  ret i32 %s
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 8. Dead/unused udiv-by-zero is still immediate UB in LLVM IR
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  %dead = udiv i32 %x, 0
  ret i32 0
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  ret i32 0
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }
}

TEST(Phase3SmtTest, VerifyEquivProvesGuardedDivAndMaskedShift) {
  auto make_mod = [](const char* ir) {
    auto m = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(m, nullptr) << ir;
    return m;
  };

  // Guarded unsigned division: `if (y != 0) return x / y; else return 0;`
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x, i32 %y) {
entry:
  %nz = icmp ne i32 %y, 0
  br i1 %nz, label %div_bb, label %zero_bb
div_bb:
  %q = udiv i32 %x, %y
  ret i32 %q
zero_bb:
  ret i32 0
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x, i32 %y) {
entry:
  %z = icmp eq i32 %y, 0
  br i1 %z, label %zero_bb, label %div_bb
div_bb:
  %q = udiv i32 %x, %y
  ret i32 %q
zero_bb:
  ret i32 0
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_TRUE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_TRUE(res.fuzz_passed);
  }

  // Guarded signed division excluding both `y == 0` and `INT_MIN / -1`
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x, i32 %y) {
entry:
  %nz = icmp ne i32 %y, 0
  %is_min = icmp eq i32 %x, -2147483648
  %is_neg1 = icmp eq i32 %y, -1
  %ov = and i1 %is_min, %is_neg1
  %no_ov = xor i1 %ov, true
  %ok = and i1 %nz, %no_ov
  br i1 %ok, label %div_bb, label %zero_bb
div_bb:
  %q = sdiv i32 %x, %y
  ret i32 %q
zero_bb:
  ret i32 0
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x, i32 %y) {
entry:
  %nz = icmp ne i32 %y, 0
  br i1 %nz, label %check_ov, label %zero_bb
check_ov:
  %is_min = icmp eq i32 %x, -2147483648
  %is_neg1 = icmp eq i32 %y, -1
  %ov = and i1 %is_min, %is_neg1
  br i1 %ov, label %zero_bb, label %div_bb
div_bb:
  %q = sdiv i32 %x, %y
  ret i32 %q
zero_bb:
  ret i32 0
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_TRUE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_TRUE(res.fuzz_passed);
  }

  // Masked shift: `shl i32 %x, (and i32 %s, 31)` is always in [0, 31]
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x, i32 %s) {
entry:
  %m = and i32 %s, 31
  %r = shl i32 %x, %m
  ret i32 %r
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x, i32 %s) {
entry:
  %m = urem i32 %s, 32
  %r = shl i32 %x, %m
  ret i32 %r
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_TRUE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_TRUE(res.fuzz_passed);
  }
}

TEST(Phase3SmtTest, FoldOpaquePredicatesRejectsUBDivRemAndOversizedShifts) {
  auto check_no_fold = [](const char* ir) {
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr) << ir;
    uint32_t folded = karyo::passes::fold_opaque_predicates(mod->module(), mod->arch());
    EXPECT_EQ(folded, 0u) << mod->to_ir_string();
  };

  // udiv by 0 == -1 must NOT fold to true
  check_no_fold(R"(
define i32 @f(i32 %x) {
entry:
  %q = udiv i32 %x, 0
  %c = icmp eq i32 %q, -1
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)");

  // sdiv %x, -1 == -%x must NOT fold to true (INT_MIN / -1 is UB)
  check_no_fold(R"(
define i32 @f(i32 %x) {
entry:
  %q = sdiv i32 %x, -1
  %n = sub i32 0, %x
  %c = icmp eq i32 %q, %n
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)");

  // shl %x, 32 == 0 must NOT fold to true
  check_no_fold(R"(
define i32 @f(i32 %x) {
entry:
  %s = shl i32 %x, 32
  %c = icmp eq i32 %s, 0
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)");

  // lshr %x, 32 == 0 must NOT fold to true
  check_no_fold(R"(
define i32 @f(i32 %x) {
entry:
  %s = lshr i32 %x, 32
  %c = icmp eq i32 %s, 0
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)");

  // ashr %x, 32 == ashr %x, 31 must NOT fold to true
  check_no_fold(R"(
define i32 @f(i32 %x) {
entry:
  %s1 = ashr i32 %x, 32
  %s2 = ashr i32 %x, 31
  %c = icmp eq i32 %s1, %s2
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)");

  // Poison from oversized shift masked with `& 0` must still NOT fold to true
  check_no_fold(R"(
define i32 @f(i32 %x) {
entry:
  %s = shl i32 %x, 32
  %z = and i32 %s, 0
  %c = icmp eq i32 %z, 0
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)");

  // Guarded division inside `y != 0` branch MUST still fold valid opaque predicates
  auto mod_guarded = karyo::LiftedModule::from_ir(R"(
define i32 @f(i32 %x, i32 %y) {
entry:
  %nz = icmp ne i32 %y, 0
  br i1 %nz, label %div_bb, label %zero_bb
div_bb:
  %q = udiv i32 %x, %y
  %z = xor i32 %q, %q
  %c = icmp eq i32 %z, 0
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
zero_bb:
  ret i32 0
}
)",
                                                  karyo::Arch::X86_64);
  ASSERT_NE(mod_guarded, nullptr);
  uint32_t folded_guarded = karyo::passes::fold_opaque_predicates(mod_guarded->module(), mod_guarded->arch());
  EXPECT_EQ(folded_guarded, 1u) << mod_guarded->to_ir_string();
}

TEST(Phase3SmtTest, VerifyEquivRespectsStoreOverConstantOverlay) {
  karyo::OverlayMap ov;
  // Constant region at 0x140002000 containing 0x11223344 (little-endian).
  ov.add_region(0x140002000ULL, {0x44, 0x33, 0x22, 0x11}, karyo::MemoryMutability::Constant, "const_table");

  auto mod_store_load = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  store i32 -559038737, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  %v = load i32, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  ret i32 %v
}
)",
                                                     karyo::Arch::X86_64);
  auto mod_store_init = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  store i32 -559038737, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  ret i32 287454020
}
)",
                                                     karyo::Arch::X86_64);
  auto mod_store_new = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  store i32 -559038737, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  ret i32 -559038737
}
)",
                                                    karyo::Arch::X86_64);
  ASSERT_NE(mod_store_load, nullptr);
  ASSERT_NE(mod_store_init, nullptr);
  ASSERT_NE(mod_store_new, nullptr);

  // Test Stage 2 Bitwuzla directly (fuzz_rounds = 0) so symbolic memory modeling is exercised.
  karyo::EquivOptions smt_only;
  smt_only.fuzz_rounds = 0;
  smt_only.overlay = &ov;

  auto vs_init = karyo::SmtEngine::verify_equiv(*mod_store_load, *mod_store_init, smt_only);
  EXPECT_FALSE(vs_init.equivalent) << vs_init.reason;
  EXPECT_EQ(vs_init.status, karyo::EquivStatus::CounterexampleFound) << vs_init.reason;

  auto vs_new = karyo::SmtEngine::verify_equiv(*mod_store_load, *mod_store_new, smt_only);
  EXPECT_TRUE(vs_new.equivalent) << vs_new.reason;
  EXPECT_EQ(vs_new.status, karyo::EquivStatus::Proven) << vs_new.reason;

  // Partial-byte overwrite: overwrite byte 1 (0x33 -> 0xAA) at 0x140002001, then load i32 at 0x140002000.
  // Result must be 0x1122AA44 (287484484), proving unmodified bytes come from seeded ram0.
  auto mod_partial_load = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  store i8 -86, ptr addrspace(1) inttoptr (i64 5368717313 to ptr addrspace(1))
  %v = load i32, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  ret i32 %v
}
)",
                                                       karyo::Arch::X86_64);
  auto mod_partial_expected = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  store i8 -86, ptr addrspace(1) inttoptr (i64 5368717313 to ptr addrspace(1))
  ret i32 287484484
}
)",
                                                           karyo::Arch::X86_64);
  auto mod_partial_stale = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  store i8 -86, ptr addrspace(1) inttoptr (i64 5368717313 to ptr addrspace(1))
  ret i32 287454020
}
)",
                                                        karyo::Arch::X86_64);
  ASSERT_NE(mod_partial_load, nullptr);
  ASSERT_NE(mod_partial_expected, nullptr);
  ASSERT_NE(mod_partial_stale, nullptr);

  auto partial_ok = karyo::SmtEngine::verify_equiv(*mod_partial_load, *mod_partial_expected, smt_only);
  EXPECT_TRUE(partial_ok.equivalent) << partial_ok.reason;
  EXPECT_EQ(partial_ok.status, karyo::EquivStatus::Proven) << partial_ok.reason;

  auto partial_bad = karyo::SmtEngine::verify_equiv(*mod_partial_load, *mod_partial_stale, smt_only);
  EXPECT_FALSE(partial_bad.equivalent) << partial_bad.reason;
  EXPECT_EQ(partial_bad.status, karyo::EquivStatus::CounterexampleFound) << partial_bad.reason;
}

TEST(Phase3SmtTest, VerifyEquivSymbolicStoreAliasesConstantOverlay) {
  karyo::OverlayMap ov;
  ov.add_region(0x140002000ULL, {0x44, 0x33, 0x22, 0x11}, karyo::MemoryMutability::Constant, "const_table");

  auto mod_sym_store_load = karyo::LiftedModule::from_ir(R"(
define i32 @f(i64 %rcx, i32 %rdx) {
entry:
  %p = inttoptr i64 %rcx to ptr addrspace(1)
  store i32 %rdx, ptr addrspace(1) %p
  %v = load i32, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  ret i32 %v
}
)",
                                                         karyo::Arch::X86_64);
  auto mod_sym_store_const = karyo::LiftedModule::from_ir(R"(
define i32 @f(i64 %rcx, i32 %rdx) {
entry:
  %p = inttoptr i64 %rcx to ptr addrspace(1)
  store i32 %rdx, ptr addrspace(1) %p
  ret i32 287454020
}
)",
                                                          karyo::Arch::X86_64);
  ASSERT_NE(mod_sym_store_load, nullptr);
  ASSERT_NE(mod_sym_store_const, nullptr);

  karyo::EquivOptions opts;
  opts.fuzz_rounds = 0;
  opts.overlay = &ov;

  auto res = karyo::SmtEngine::verify_equiv(*mod_sym_store_load, *mod_sym_store_const, opts);
  EXPECT_FALSE(res.equivalent) << res.reason;
  EXPECT_EQ(res.status, karyo::EquivStatus::CounterexampleFound) << res.reason;
}

TEST(Phase3SmtTest, VerifyEquivRejectsVolatileLoadAndNonConstantOverlayRegions) {
  karyo::OverlayMap ov;
  ov.add_region(0x140002000ULL, {0x44, 0x33, 0x22, 0x11}, karyo::MemoryMutability::Constant, "const_table");
  ov.add_region(0x140003000ULL, {0x88, 0x77, 0x66, 0x55}, karyo::MemoryMutability::Mutable, "mutable_table");
  ov.add_region(0x140004000ULL, {0xCC, 0xBB, 0xAA, 0x99}, karyo::MemoryMutability::Volatile, "volatile_table");

  auto mod_volatile_load = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  %v = load volatile i32, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  ret i32 %v
}
)",
                                                        karyo::Arch::X86_64);
  auto mod_const_ret = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  ret i32 287454020
}
)",
                                                    karyo::Arch::X86_64);
  ASSERT_NE(mod_volatile_load, nullptr);
  ASSERT_NE(mod_const_ret, nullptr);

  karyo::EquivOptions opts;
  opts.overlay = &ov;
  auto vol_res = karyo::SmtEngine::verify_equiv(*mod_volatile_load, *mod_const_ret, opts);
  EXPECT_FALSE(vol_res.equivalent) << vol_res.reason;
  EXPECT_EQ(vol_res.status, karyo::EquivStatus::Unknown) << vol_res.reason;

  // Mutable and Volatile overlay regions must NOT be folded to their initial bytes.
  auto mod_mut_load = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  %v = load i32, ptr addrspace(1) inttoptr (i64 5368721408 to ptr addrspace(1))
  ret i32 %v
}
)",
                                                   karyo::Arch::X86_64);
  auto mod_mut_ret = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  ret i32 1432778632
}
)",
                                                  karyo::Arch::X86_64);
  ASSERT_NE(mod_mut_load, nullptr);
  ASSERT_NE(mod_mut_ret, nullptr);
  auto mut_res = karyo::SmtEngine::verify_equiv(*mod_mut_load, *mod_mut_ret, opts);
  EXPECT_FALSE(mut_res.equivalent) << mut_res.reason;
  EXPECT_NE(mut_res.status, karyo::EquivStatus::Proven) << mut_res.reason;

  auto mod_vol_region_load = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  %v = load i32, ptr addrspace(1) inttoptr (i64 5368725504 to ptr addrspace(1))
  ret i32 %v
}
)",
                                                          karyo::Arch::X86_64);
  auto mod_vol_region_ret = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  ret i32 -1716864052
}
)",
                                                         karyo::Arch::X86_64);
  ASSERT_NE(mod_vol_region_load, nullptr);
  ASSERT_NE(mod_vol_region_ret, nullptr);
  auto vol_reg_res = karyo::SmtEngine::verify_equiv(*mod_vol_region_load, *mod_vol_region_ret, opts);
  EXPECT_FALSE(vol_reg_res.equivalent) << vol_reg_res.reason;
  EXPECT_NE(vol_reg_res.status, karyo::EquivStatus::Proven) << vol_reg_res.reason;
}

TEST(Phase3SmtTest, FoldOpaquePredicatesDoesNotFoldAfterStoreOrVolatileLoad) {
  karyo::OverlayMap ov;
  ov.add_region(0x140002000ULL, {0x44, 0x33, 0x22, 0x11}, karyo::MemoryMutability::Constant, "const_table");

  // Concrete store to Constant overlay address before load: must NOT fold to initial constant.
  auto mod_store = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  store i32 -559038737, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  %v = load i32, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  %c = icmp eq i32 %v, 287454020
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)",
                                                karyo::Arch::X86_64);
  ASSERT_NE(mod_store, nullptr);
  EXPECT_EQ(karyo::passes::fold_opaque_predicates(mod_store->module(), mod_store->arch(), &ov), 0u)
      << mod_store->to_ir_string();

  // Symbolic store before load: must NOT fold to initial constant.
  auto mod_sym_store = karyo::LiftedModule::from_ir(R"(
define i32 @f(i64 %p, i32 %x) {
entry:
  %ptr = inttoptr i64 %p to ptr addrspace(1)
  store i32 %x, ptr addrspace(1) %ptr
  %v = load i32, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  %c = icmp eq i32 %v, 287454020
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)",
                                                    karyo::Arch::X86_64);
  ASSERT_NE(mod_sym_store, nullptr);
  EXPECT_EQ(karyo::passes::fold_opaque_predicates(mod_sym_store->module(), mod_sym_store->arch(), &ov), 0u)
      << mod_sym_store->to_ir_string();

  // Volatile load from Constant overlay: must NOT fold.
  auto mod_volatile = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  %v = load volatile i32, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  %c = icmp eq i32 %v, 287454020
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)",
                                                   karyo::Arch::X86_64);
  ASSERT_NE(mod_volatile, nullptr);
  EXPECT_EQ(karyo::passes::fold_opaque_predicates(mod_volatile->module(), mod_volatile->arch(), &ov), 0u)
      << mod_volatile->to_ir_string();

  // Positive control: unmodified non-volatile load from Constant overlay MUST still fold.
  auto mod_clean = karyo::LiftedModule::from_ir(R"(
define i32 @f() {
entry:
  %v = load i32, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  %c = icmp eq i32 %v, 287454020
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)",
                                                karyo::Arch::X86_64);
  ASSERT_NE(mod_clean, nullptr);
  EXPECT_EQ(karyo::passes::fold_opaque_predicates(mod_clean->module(), mod_clean->arch(), &ov), 1u)
      << mod_clean->to_ir_string();
}

TEST(Phase3SmtTest, EnumerateIndirectTargetsSeesStoreOverConstantOverlay) {
  karyo::OverlayMap ov;
  uint64_t initial_target = 0x140001050ULL;
  std::vector<uint8_t> init_bytes(8);
  std::memcpy(init_bytes.data(), &initial_target, 8);
  ov.add_region(0x140002000ULL, init_bytes, karyo::MemoryMutability::Constant, "jtable");

  // Store 0x140001090 (5368713360) to 0x140002000 (5368717312), then load and jump_indirect.
  auto mod = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64)

define void @f() {
bb_140001000:
  store i64 5368713360, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  %t = load i64, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  ret void
}
)",
                                          karyo::Arch::X86_64);
  ASSERT_NE(mod, nullptr);

  auto sets = karyo::SmtEngine::enumerate_indirect_targets(*mod, &ov);
  ASSERT_EQ(sets.size(), 1u);
  ASSERT_EQ(sets[0].targets.size(), 1u);
  EXPECT_EQ(sets[0].targets[0], 0x140001090ULL);
}

TEST(Phase3SmtTest, VerifyEquivRejectsFloatingPointOpsAndCasts) {
  auto make_mod = [](const char* ir) {
    auto m = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(m, nullptr) << ir;
    return m;
  };

  // 1. fadd float %a, %b vs fsub float %a, %b must be Unknown (never Proven)
  {
    auto mod_add = make_mod(R"(
define float @f(float %a, float %b) {
entry:
  %r = fadd float %a, %b
  ret float %r
}
)");
    auto mod_sub = make_mod(R"(
define float @f(float %a, float %b) {
entry:
  %r = fsub float %a, %b
  ret float %r
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_add, *mod_sub);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 2. fptosi float %a to i32 vs fptoui float %a to i32 must be Unknown (never Proven)
  {
    auto mod_si = make_mod(R"(
define i32 @f(float %a) {
entry:
  %r = fptosi float %a to i32
  ret i32 %r
}
)");
    auto mod_ui = make_mod(R"(
define i32 @f(float %a) {
entry:
  %r = fptoui float %a to i32
  ret i32 %r
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_si, *mod_ui);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 3. sitofp i32 %a to float vs uitofp i32 %a to float must be Unknown
  {
    auto mod_si = make_mod(R"(
define float @f(i32 %a) {
entry:
  %r = sitofp i32 %a to float
  ret float %r
}
)");
    auto mod_ui = make_mod(R"(
define float @f(i32 %a) {
entry:
  %r = uitofp i32 %a to float
  ret float %r
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_si, *mod_ui);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 4. fneg float %a vs fsub float -0.0, %a and fcmp oeq vs fcmp une must be Unknown
  {
    auto mod_neg = make_mod(R"(
define i1 @f(float %a, float %b) {
entry:
  %n = fneg float %a
  %c = fcmp oeq float %n, %b
  ret i1 %c
}
)");
    auto mod_cmp = make_mod(R"(
define i1 @f(float %a, float %b) {
entry:
  %c = fcmp une float %a, %b
  ret i1 %c
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_neg, *mod_cmp);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 5. bitcast i32 %x to float followed by fadd must bail concrete fuzzing and return Unknown
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x, i32 %y) {
entry:
  %fx = bitcast i32 %x to float
  %fy = bitcast i32 %y to float
  %sum = fadd float %fx, %fy
  %r = bitcast float %sum to i32
  ret i32 %r
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x, i32 %y) {
entry:
  %fx = bitcast i32 %x to float
  %fy = bitcast i32 %y to float
  %diff = fsub float %fx, %fy
  %r = bitcast float %diff to i32
  ret i32 %r
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }
}

TEST(Phase3SmtTest, VerifyEquivRejectsVectorOpsAndElementExtraction) {
  auto make_mod = [](const char* ir) {
    auto m = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(m, nullptr) << ir;
    return m;
  };

  // 1. add <4 x i32> %a, %b vs xor <4 x i32> %a, %b must be Unknown (not Proven)
  {
    auto mod_add = make_mod(R"(
define <4 x i32> @f(<4 x i32> %a, <4 x i32> %b) {
entry:
  %r = add <4 x i32> %a, %b
  ret <4 x i32> %r
}
)");
    auto mod_xor = make_mod(R"(
define <4 x i32> @f(<4 x i32> %a, <4 x i32> %b) {
entry:
  %r = xor <4 x i32> %a, %b
  ret <4 x i32> %r
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_add, *mod_xor);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 2. Identical vector add must also be Unknown because vector lane arithmetic is not modeled
  {
    auto mod_add1 = make_mod(R"(
define <4 x i32> @f(<4 x i32> %a, <4 x i32> %b) {
entry:
  %r = add <4 x i32> %a, %b
  ret <4 x i32> %r
}
)");
    auto mod_add2 = make_mod(R"(
define <4 x i32> @f(<4 x i32> %a, <4 x i32> %b) {
entry:
  %r = add <4 x i32> %a, %b
  ret <4 x i32> %r
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_add1, *mod_add2);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 3. extractelement lane 0 vs lane 1 must be Unknown (not Proven)
  {
    auto mod_e0 = make_mod(R"(
define i32 @f(<4 x i32> %a) {
entry:
  %r = extractelement <4 x i32> %a, i32 0
  ret i32 %r
}
)");
    auto mod_e1 = make_mod(R"(
define i32 @f(<4 x i32> %a) {
entry:
  %r = extractelement <4 x i32> %a, i32 1
  ret i32 %r
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_e0, *mod_e1);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }
}

TEST(Phase3SmtTest, FoldOpaquePredicatesDoesNotFoldFPOrVectorOps) {
  auto check_no_fold = [](const char* ir) {
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr) << ir;
    uint32_t folded = karyo::passes::fold_opaque_predicates(mod->module(), mod->arch());
    EXPECT_EQ(folded, 0u) << mod->to_ir_string();
  };

  // 1. Branch comparing fadd float %a, %b to 0.0 must NOT fold
  check_no_fold(R"(
define i32 @f(float %a, float %b) {
entry:
  %s = fadd float %a, %b
  %c = fcmp oeq float %s, 0.0
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)");

  // 2. Branch comparing fptosi(fadd float %a, %b) to 0 must NOT fold
  check_no_fold(R"(
define i32 @f(float %a, float %b) {
entry:
  %s = fadd float %a, %b
  %i = fptosi float %s to i32
  %c = icmp eq i32 %i, 0
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)");

  // 3. Branch comparing fcmp oeq float %a, %a (false for NaN) must NOT fold
  check_no_fold(R"(
define i32 @f(float %a) {
entry:
  %c = fcmp oeq float %a, %a
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
)");

  // 4. Branch depending on vector trunc + bitcast must NOT fold
  check_no_fold(R"(
define i32 @f(<2 x i32> %a) {
entry:
  %t = trunc <2 x i32> %a to <2 x i16>
  %i = bitcast <2 x i16> %t to i32
  %c = icmp eq i32 %i, 0
  br i1 %c, label %t_bb, label %f_bb
t_bb:
  ret i32 1
f_bb:
  ret i32 2
}
)");
}

TEST(Phase3SmtTest, ResolveIndirectBranchesRefusesIncompleteAndMissingTargets) {
  // 1. Incomplete target set (`max_targets = 1` when 2 targets exist):
  //    must NOT erase `@karyo.jump_indirect` or build a closed switch.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64)

define i32 @f(i64 %rcx) {
bb_140001000:
  %m = and i64 %rcx, 1
  %off = shl i64 %m, 4
  %t = add i64 5368713264, %off
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  ret i32 0
bb_140001030:
  ret i32 11, !karyo.va !1
bb_140001040:
  ret i32 22, !karyo.va !2
}
!1 = !{i64 5368713264}
!2 = !{i64 5368713280}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);

    auto sets_inc = karyo::SmtEngine::enumerate_indirect_targets(*mod, nullptr, /*max_targets=*/1);
    ASSERT_EQ(sets_inc.size(), 1u);
    EXPECT_FALSE(sets_inc[0].complete);

    uint32_t resolved_inc =
        karyo::passes::resolve_indirect_branches(mod->module(), mod->arch(), nullptr, /*max_targets=*/1);
    EXPECT_EQ(resolved_inc, 0u) << mod->to_ir_string();
    EXPECT_NE(mod->to_ir_string().find("call void @karyo.jump_indirect"), std::string::npos) << mod->to_ir_string();
    EXPECT_EQ(mod->to_ir_string().find("switch "), std::string::npos) << mod->to_ir_string();
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;

    // Positive control: with `max_targets = 4`, enumeration is complete and resolves to a switch.
    auto sets_ok = karyo::SmtEngine::enumerate_indirect_targets(*mod, nullptr, /*max_targets=*/4);
    ASSERT_EQ(sets_ok.size(), 1u);
    EXPECT_TRUE(sets_ok[0].complete);
    EXPECT_EQ(sets_ok[0].targets, (std::vector<karyo::VA>{0x140001030ULL, 0x140001040ULL}));

    uint32_t resolved_ok =
        karyo::passes::resolve_indirect_branches(mod->module(), mod->arch(), nullptr, /*max_targets=*/4);
    EXPECT_EQ(resolved_ok, 1u) << mod->to_ir_string();
    EXPECT_EQ(mod->to_ir_string().find("call void @karyo.jump_indirect"), std::string::npos) << mod->to_ir_string();
    EXPECT_NE(mod->to_ir_string().find("switch "), std::string::npos) << mod->to_ir_string();
    EXPECT_TRUE(mod->verify(&err)) << err;
  }

  // 2. Complete target set where one target VA (`0x140001040`) has NO `bb_140001040` block in F:
  //    must NOT silently drop `0x140001040` and rewrite into a closed switch.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64)

define i32 @f(i1 %c) {
bb_140001000:
  %t = select i1 %c, i64 5368713264, i64 5368713280
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  ret i32 0
bb_140001030:
  ret i32 11, !karyo.va !1
}
!1 = !{i64 5368713264}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);

    auto sets = karyo::SmtEngine::enumerate_indirect_targets(*mod);
    ASSERT_EQ(sets.size(), 1u);
    EXPECT_TRUE(sets[0].complete);
    EXPECT_EQ(sets[0].targets, (std::vector<karyo::VA>{0x140001030ULL, 0x140001040ULL}));

    uint32_t resolved = karyo::passes::resolve_indirect_branches(mod->module(), mod->arch());
    EXPECT_EQ(resolved, 0u) << mod->to_ir_string();
    EXPECT_NE(mod->to_ir_string().find("call void @karyo.jump_indirect"), std::string::npos) << mod->to_ir_string();
    EXPECT_EQ(mod->to_ir_string().find("switch "), std::string::npos) << mod->to_ir_string();
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
  }

  // 3. Complete switch must use a dedicated unreachable default arm, NOT redirect unlisted
  //    values to an arbitrary old successor (`bb_fallthrough`).
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64)

define i32 @f(i1 %c) {
bb_140001000:
  %t = select i1 %c, i64 5368713264, i64 5368713280
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  br label %bb_fallthrough
bb_fallthrough:
  ret i32 99
bb_140001030:
  ret i32 11, !karyo.va !1
bb_140001040:
  ret i32 22, !karyo.va !2
}
!1 = !{i64 5368713264}
!2 = !{i64 5368713280}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);

    uint32_t resolved = karyo::passes::resolve_indirect_branches(mod->module(), mod->arch());
    EXPECT_EQ(resolved, 1u) << mod->to_ir_string();
    std::string ir = mod->to_ir_string();
    EXPECT_EQ(ir.find("call void @karyo.jump_indirect"), std::string::npos) << ir;
    EXPECT_NE(ir.find("switch i64 %t, label %bb_140001000.ind_default"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("switch i64 %t, label %bb_fallthrough"), std::string::npos) << ir;
    EXPECT_NE(ir.find("unreachable"), std::string::npos) << ir;
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
  }
}

TEST(Phase3SmtTest, EnumerateAndResolveReconcilesStaticPartialWithSmtAndMultipleSitesInSameBlock) {
  // 1. Static collector finds a partial candidate (`0x140001030`) from one arm of a `select`,
  //    while Bitwuzla refines the full set (`0x140001030`, `0x140001040`, `0x140001050`).
  //    `enumerate_indirect_targets` must return ONE authoritative entry (not a duplicate where
  //    the partial static entry shadows Bitwuzla), and `passes::resolve_indirect_branches` must
  //    emit all 3 cases.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64)

define i32 @f(i1 %flag, i64 %rcx) {
bb_140001000:
  %m = and i64 %rcx, 1
  %off = shl i64 %m, 4
  %dyn = add i64 5368713280, %off
  %t = select i1 %flag, i64 5368713264, i64 %dyn
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  ret i32 0
bb_140001030:
  ret i32 11, !karyo.va !1
bb_140001040:
  ret i32 22, !karyo.va !2
bb_140001050:
  ret i32 33, !karyo.va !3
}
!1 = !{i64 5368713264}
!2 = !{i64 5368713280}
!3 = !{i64 5368713296}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);

    auto sets = karyo::SmtEngine::enumerate_indirect_targets(*mod);
    ASSERT_EQ(sets.size(), 1u);
    EXPECT_TRUE(sets[0].complete);
    EXPECT_EQ(sets[0].insn_va, 0x140001010ULL);
    EXPECT_EQ(sets[0].targets, (std::vector<karyo::VA>{0x140001030ULL, 0x140001040ULL, 0x140001050ULL}));

    uint32_t resolved = karyo::passes::resolve_indirect_branches(mod->module(), mod->arch());
    EXPECT_EQ(resolved, 1u) << mod->to_ir_string();
    std::string ir = mod->to_ir_string();
    EXPECT_EQ(ir.find("call void @karyo.jump_indirect"), std::string::npos) << ir;
    EXPECT_NE(ir.find("label %bb_140001030"), std::string::npos) << ir;
    EXPECT_NE(ir.find("label %bb_140001040"), std::string::npos) << ir;
    EXPECT_NE(ir.find("label %bb_140001050"), std::string::npos) << ir;
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
  }

  // 2. Two `@karyo.jump_indirect` sites in the SAME basic block:
  //    Site 0 is statically complete (`select`), Site 1 requires Bitwuzla (`add`/`shl`/`and`).
  //    Keying by call instruction (not block name) must enumerate BOTH sites without suppressing Site 1.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64)

define i32 @f(i1 %c0, i64 %rcx) {
bb_140001000:
  %t0 = select i1 %c0, i64 5368713264, i64 5368713280
  call void @karyo.jump_indirect(i64 %t0, i64 5368713232)
  %m = and i64 %rcx, 1
  %off = shl i64 %m, 4
  %t1 = add i64 5368713296, %off
  call void @karyo.jump_indirect(i64 %t1, i64 5368713248)
  ret i32 0
bb_140001030:
  ret i32 11
bb_140001040:
  ret i32 22
bb_140001050:
  ret i32 33
bb_140001060:
  ret i32 44
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);

    auto sets = karyo::SmtEngine::enumerate_indirect_targets(*mod);
    ASSERT_EQ(sets.size(), 2u);
    EXPECT_EQ(sets[0].insn_va, 0x140001010ULL);
    EXPECT_TRUE(sets[0].complete);
    EXPECT_EQ(sets[0].targets, (std::vector<karyo::VA>{0x140001030ULL, 0x140001040ULL}));
    EXPECT_EQ(sets[1].insn_va, 0x140001020ULL);
    EXPECT_TRUE(sets[1].complete);
    EXPECT_EQ(sets[1].targets, (std::vector<karyo::VA>{0x140001050ULL, 0x140001060ULL}));
  }

  // 3. Two `@karyo.jump_indirect` sites in the SAME basic block where Site 0 is incomplete
  //    (unconstrained `%x`) and Site 1 is complete: Site 0 remains intact and Site 1 resolves cleanly.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64)

define i32 @f(i64 %x, i1 %c) {
bb_140001000:
  call void @karyo.jump_indirect(i64 %x, i64 5368713232)
  %t1 = select i1 %c, i64 5368713264, i64 5368713280
  call void @karyo.jump_indirect(i64 %t1, i64 5368713248)
  ret i32 0
bb_140001030:
  ret i32 11, !karyo.va !1
bb_140001040:
  ret i32 22, !karyo.va !2
}
!1 = !{i64 5368713264}
!2 = !{i64 5368713280}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);

    uint32_t resolved =
        karyo::passes::resolve_indirect_branches(mod->module(), mod->arch(), nullptr, /*max_targets=*/4);
    EXPECT_EQ(resolved, 1u) << mod->to_ir_string();
    std::string ir = mod->to_ir_string();
    EXPECT_NE(ir.find("call void @karyo.jump_indirect(i64 %x, i64 5368713232)"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("5368713248"), std::string::npos) << ir;
    EXPECT_NE(ir.find("switch i64 %t1"), std::string::npos) << ir;
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
  }
}

TEST(Phase3SmtTest, VerifyEquivMatchesEntryFunctionIgnoringPrependedHelpers) {
  // 1. Module B has a helper function prepended before `@target`:
  //    `verify_equiv` must compare `@target` vs `@target`, NOT `@target` vs `@helper`.
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
define i32 @target(i32 %a, i32 %b) {
entry:
  %r = add i32 %a, %b
  ret i32 %r
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
define internal i32 @helper(i32 %x, i32 %y) {
entry:
  %r = xor i32 %x, %y
  ret i32 %r
}

define i32 @target(i32 %a, i32 %b) {
entry:
  %r = add i32 %b, %a
  ret i32 %r
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_TRUE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Proven) << res.reason;
  }

  // 2. Module B has an external helper prepended before `@target`:
  //    exact name matching must still select `@target`.
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
define i32 @target(i32 %a) {
entry:
  %r = add i32 %a, 5
  ret i32 %r
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
define i32 @unrelated_helper(i32 %a) {
entry:
  %r = mul i32 %a, 3
  ret i32 %r
}

define i32 @target(i32 %a) {
entry:
  %r = add i32 %a, 5
  ret i32 %r
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_TRUE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Proven) << res.reason;
  }

  // 3. Ambiguous multi-function module B with no matching name and no unique entry:
  //    must fail closed with Unknown rather than silently picking the first function.
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
define i32 @target(i32 %a) {
entry:
  %r = add i32 %a, 1
  ret i32 %r
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
define i32 @foo(i32 %a) {
entry:
  %r = add i32 %a, 1
  ret i32 %r
}

define i32 @bar(i32 %a) {
entry:
  %r = add i32 %a, 2
  ret i32 %r
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
  }
}

TEST(Phase3SmtTest, VerifyEquivRejectsMismatchedSignaturesAndCallingConventions) {
  auto make_mod = [](const char* ir) {
    auto m = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(m, nullptr) << ir;
    return m;
  };

  // 1. Mismatched argument width: i32 (i32) vs i32 (i64)
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  ret i32 %x
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i64 %x) {
entry:
  %t = trunc i64 %x to i32
  ret i32 %t
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
  }

  // 2. Mismatched argument count: i32 (i32) vs i32 (i32, i32)
  {
    auto mod_a = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  ret i32 0
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x, i32 %y) {
entry:
  ret i32 0
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
  }

  // 3. Mismatched calling convention: fastcc vs ccc
  {
    auto mod_a = make_mod(R"(
define fastcc i32 @f(i32 %x) {
entry:
  ret i32 %x
}
)");
    auto mod_b = make_mod(R"(
define i32 @f(i32 %x) {
entry:
  ret i32 %x
}
)");
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
  }
}

TEST(Phase3SmtTest, VerifyEquivFuzzesNonRawArgsAndExtractsReplayableCounterexample) {
  auto mod_add = karyo::LiftedModule::from_ir(R"(
define i32 @f(i32 %a, i32 %b) {
entry:
  %r = add i32 %a, %b
  ret i32 %r
}
)",
                                              karyo::Arch::X86_64);
  auto mod_sub = karyo::LiftedModule::from_ir(R"(
define i32 @g(i32 %a, i32 %b) {
entry:
  %r = sub i32 %a, %b
  ret i32 %r
}
)",
                                              karyo::Arch::X86_64);
  ASSERT_NE(mod_add, nullptr);
  ASSERT_NE(mod_sub, nullptr);

  // Stage 1 concrete fuzzer must seed non-zero values for non-raw args and catch the mismatch.
  {
    auto res = karyo::SmtEngine::verify_equiv(*mod_add, *mod_sub);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::CounterexampleFound) << res.reason;
    EXPECT_FALSE(res.fuzz_passed) << "Concrete fuzzer should have caught add vs sub with non-zero args";
    ASSERT_TRUE(res.counterexample.contains("arg_0"));
    ASSERT_TRUE(res.counterexample.contains("arg_1"));
    uint32_t a = static_cast<uint32_t>(res.counterexample.at("arg_0"));
    uint32_t b = static_cast<uint32_t>(res.counterexample.at("arg_1"));
    EXPECT_NE(static_cast<uint32_t>(a + b), static_cast<uint32_t>(a - b));
  }

  // Stage 2 Bitwuzla (fuzz_rounds = 0) must also extract replayable non-raw arg values.
  {
    karyo::EquivOptions smt_only;
    smt_only.fuzz_rounds = 0;
    auto res = karyo::SmtEngine::verify_equiv(*mod_add, *mod_sub, smt_only);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::CounterexampleFound) << res.reason;
    ASSERT_TRUE(res.counterexample.contains("arg_0"));
    ASSERT_TRUE(res.counterexample.contains("arg_1"));
    uint32_t a = static_cast<uint32_t>(res.counterexample.at("arg_0"));
    uint32_t b = static_cast<uint32_t>(res.counterexample.at("arg_1"));
    EXPECT_NE(static_cast<uint32_t>(a + b), static_cast<uint32_t>(a - b));
  }
}

TEST(Phase3SmtTest, VerifyEquivDoesNotMisclassifySinglePointerFunctionsAsRawState) {
  // 1. `ptrtoint ptr %p to i64` vs constant `0x10000000` (the internal kStateBase constant!):
  //    If `%p` is misclassified as raw_state_abi, `%p` gets hardcoded to 0x10000000 and falsely proven!
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
define i64 @ptr_to_int(ptr %p) {
entry:
  %v = ptrtoint ptr %p to i64
  ret i64 %v
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
define i64 @const_addr(ptr %p) {
entry:
  ret i64 268435456
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::CounterexampleFound) << res.reason;
    ASSERT_TRUE(res.counterexample.contains("arg_0"));
    EXPECT_NE(res.counterexample.at("arg_0"), 0x10000000ULL);
  }

  // 2. `define i32 @deref_ptr(ptr addrspace(1) %p)` must NOT be treated as a raw state function.
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
define i32 @deref_ptr(ptr addrspace(1) %p) {
entry:
  %v = load i32, ptr addrspace(1) %p
  ret i32 %v
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
define i32 @deref_zero(ptr addrspace(1) %p) {
entry:
  ret i32 0
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::CounterexampleFound) << res.reason;
  }

  // 3. Positive control: legitimate `raw_state_abi` lifted functions still verify cleanly.
  {
    std::vector<uint8_t> code_a = {0x48, 0x8D, 0x04, 0x11, 0xC3};              // lea rax, [rcx + rdx]; ret
    std::vector<uint8_t> code_b = {0x48, 0x89, 0xC8, 0x48, 0x01, 0xD0, 0xC3};  // mov rax, rcx; add rax, rdx; ret
    karyo::OverlayMap ov_a, ov_b;
    ov_a.add_region(0x140001000ULL, code_a, karyo::MemoryMutability::Constant);
    ov_b.add_region(0x140001000ULL, code_b, karyo::MemoryMutability::Constant);
    karyo::Disassembler dis(karyo::Arch::X86_64);
    karyo::LLVMLifter lifter(karyo::Arch::X86_64);
    karyo::LiftOptions opts;
    opts.raw_state_abi = true;
    auto mod_a = lifter.lift_cfg(dis.build_cfg(ov_a, 0x140001000ULL), ov_a, "raw_a", opts);
    auto mod_b = lifter.lift_cfg(dis.build_cfg(ov_b, 0x140001000ULL), ov_b, "raw_b", opts);
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_TRUE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Proven) << res.reason;
  }
}

TEST(Phase3SmtTest, VerifyEquivDoesNotSharePureUFForDefinedHelpersWithDifferentBodies) {
  // 1. Same-named defined pure helper `@helper` with different bodies (`ret i32 1` vs `ret i32 2`):
  //    `@main` is defined first so entry selection picks `@main`, which calls `@helper`.
  //    `verify_equiv` must NOT treat `@helper` as a shared pure UF and must NOT return Proven!
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
define i32 @main(i32 %x) {
entry:
  %r = call i32 @helper(i32 %x)
  ret i32 %r
}

define internal i32 @helper(i32 %x) readnone {
entry:
  ret i32 1
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
define i32 @main(i32 %x) {
entry:
  %r = call i32 @helper(i32 %x)
  ret i32 %r
}

define internal i32 @helper(i32 %x) readnone {
entry:
  ret i32 2
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
  }

  // 2. Positive control: identical pure EXTERNAL declarations (`declare ... readnone`)
  //    may still share an uninterpreted function and prove equivalence.
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
declare i32 @ext_pure(i32) readnone nounwind

define i32 @main(i32 %x) {
entry:
  %r = call i32 @ext_pure(i32 %x)
  %s = add i32 %r, 1
  ret i32 %s
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
declare i32 @ext_pure(i32) readnone nounwind

define i32 @main(i32 %x) {
entry:
  %r = call i32 @ext_pure(i32 %x)
  %s = add i32 1, %r
  ret i32 %s
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_TRUE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Proven) << res.reason;
  }
}

TEST(Phase3SmtTest, VerifyEquivFuzzPassedTruthfulWhenFuzzDisabledOrBailed) {
  // 1. `fuzz_rounds = 0`: Bitwuzla proves equivalence, but Stage 1 fuzzing never ran -> `fuzz_passed` MUST be false.
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
define i32 @f(i32 %x, i32 %y) {
entry:
  %r = add i32 %x, %y
  ret i32 %r
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
define i32 @g(i32 %x, i32 %y) {
entry:
  %r = add i32 %y, %x
  ret i32 %r
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    karyo::EquivOptions opts;
    opts.fuzz_rounds = 0;
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b, opts);
    EXPECT_TRUE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed) << "fuzz_passed must be false when fuzz_rounds == 0";

    // Positive control: when fuzz_rounds > 0 and concrete fuzzing completes, fuzz_passed is true.
    karyo::EquivOptions opts_fuzz;
    opts_fuzz.fuzz_rounds = 8;
    auto res_fuzz = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b, opts_fuzz);
    EXPECT_TRUE(res_fuzz.equivalent) << res_fuzz.reason;
    EXPECT_EQ(res_fuzz.status, karyo::EquivStatus::Proven) << res_fuzz.reason;
    EXPECT_TRUE(res_fuzz.fuzz_passed) << "fuzz_passed must be true when concrete fuzzing ran and passed";
  }

  // 2. Stage 1 concrete fuzzing bails (pure external declaration cannot be concretely evaluated),
  //    but Stage 2 Bitwuzla proves equivalence via shared UF -> `fuzz_passed` MUST remain false.
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
declare i32 @ext_pure(i32) readnone nounwind

define i32 @main(i32 %x) {
entry:
  %r = call i32 @ext_pure(i32 %x)
  %s = add i32 %r, 1
  ret i32 %s
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
declare i32 @ext_pure(i32) readnone nounwind

define i32 @main(i32 %x) {
entry:
  %r = call i32 @ext_pure(i32 %x)
  %s = add i32 1, %r
  ret i32 %s
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    karyo::EquivOptions opts;
    opts.fuzz_rounds = 8;
    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b, opts);
    EXPECT_TRUE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed) << "fuzz_passed must be false when Stage 1 concrete fuzzing bailed";
  }
}

TEST(Phase3SmtTest, FoldOpaquePredicatesRespectsMaxLoopIters) {
  auto make_mod = [](const char* ir) {
    auto m = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(m, nullptr) << ir;
    return m;
  };

  // 1. Pure-constant loop-carried PHI (`1` from entry, `2` from back-edge):
  //    `max_loop_iters = 0` must NOT analyze loop back-edges (`0` folded);
  //    `max_loop_iters = 1` proves `{1, 2}` is closed and folds `icmp eq %s, 3` (`1` folded).
  const char* const_loop_ir = R"(
define i32 @const_loop(i1 %keep) {
entry:
  br label %loop
loop:
  %s = phi i32 [ 1, %entry ], [ 2, %body ]
  %opaque = icmp eq i32 %s, 3
  br i1 %opaque, label %dead, label %body
body:
  br i1 %keep, label %loop, label %exit
dead:
  ret i32 999
exit:
  ret i32 %s
}
)";
  {
    auto m0 = make_mod(const_loop_ir);
    EXPECT_EQ(karyo::passes::fold_opaque_predicates(m0->module(), m0->arch(), nullptr, 1000, /*max_loop_iters=*/0), 0u)
        << m0->to_ir_string();

    auto m1 = make_mod(const_loop_ir);
    EXPECT_EQ(karyo::passes::fold_opaque_predicates(m1->module(), m1->arch(), nullptr, 1000, /*max_loop_iters=*/1), 1u)
        << m1->to_ir_string();
  }

  // 2. 3-state cyclic loop PHI (`0 -> 1 -> 2 -> 0`):
  //    Needs 2 iterations to discover {0, 1, 2} and close under transition.
  //    `max_loop_iters = 0` and `1` must NOT fold; `max_loop_iters = 2` MUST fold.
  const char* cyclic3_ir = R"(
define i32 @cyclic3(i1 %keep) {
entry:
  br label %loop
loop:
  %s = phi i32 [ 0, %entry ], [ %next, %body ]
  %opaque = icmp eq i32 %s, 7
  br i1 %opaque, label %dead, label %body
body:
  %inc = add i32 %s, 1
  %lt = icmp ult i32 %inc, 3
  %next = select i1 %lt, i32 %inc, i32 0
  br i1 %keep, label %loop, label %exit
dead:
  ret i32 999
exit:
  ret i32 %s
}
)";
  {
    auto m0 = make_mod(cyclic3_ir);
    EXPECT_EQ(karyo::passes::fold_opaque_predicates(m0->module(), m0->arch(), nullptr, 1000, /*max_loop_iters=*/0), 0u)
        << m0->to_ir_string();

    auto m1 = make_mod(cyclic3_ir);
    EXPECT_EQ(karyo::passes::fold_opaque_predicates(m1->module(), m1->arch(), nullptr, 1000, /*max_loop_iters=*/1), 0u)
        << m1->to_ir_string();

    auto m2 = make_mod(cyclic3_ir);
    EXPECT_EQ(karyo::passes::fold_opaque_predicates(m2->module(), m2->arch(), nullptr, 1000, /*max_loop_iters=*/2), 1u)
        << m2->to_ir_string();
  }

  // 3. Soundness check: unbounded counter `%i = phi [0, %entry], [%i + 1, %body]`
  //    must NEVER fold `icmp eq %i, 100` for any `max_loop_iters` (never reaches fixed point).
  const char* unbounded_ir = R"(
define i32 @unbounded(i1 %keep) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %body ]
  %hit = icmp eq i32 %i, 100
  br i1 %hit, label %target, label %body
body:
  %inc = add i32 %i, 1
  br i1 %keep, label %loop, label %exit
target:
  ret i32 42
exit:
  ret i32 %i
}
)";
  {
    auto mu = make_mod(unbounded_ir);
    EXPECT_EQ(karyo::passes::fold_opaque_predicates(mu->module(), mu->arch(), nullptr, 1000, /*max_loop_iters=*/4), 0u)
        << mu->to_ir_string();
  }

  // 4. Non-loop diamond PHI (`1` from %then, `2` from %else) has NO loop back-edges:
  //    Still folds even with `max_loop_iters = 0`.
  const char* diamond_ir = R"(
define i32 @diamond(i1 %c) {
entry:
  br i1 %c, label %then, label %else
then:
  br label %merge
else:
  br label %merge
merge:
  %p = phi i32 [ 1, %then ], [ 2, %else ]
  %opaque = icmp eq i32 %p, 3
  br i1 %opaque, label %dead, label %exit
dead:
  ret i32 999
exit:
  ret i32 %p
}
)";
  {
    auto md = make_mod(diamond_ir);
    EXPECT_EQ(karyo::passes::fold_opaque_predicates(md->module(), md->arch(), nullptr, 1000, /*max_loop_iters=*/0), 1u)
        << md->to_ir_string();
  }
}

TEST(Phase3SmtTest, TranslatorAndOpaquePredicateBehavioralParityCorpus) {
  enum class ExpectedTruth {
    AlwaysTrue,
    AlwaysFalse,
    NotProvable,
  };

  struct ParityCase {
    const char* name;
    const char* decls;
    const char* params;
    const char* body;  // must define `i1 %pred`
    ExpectedTruth expected;
  };

  const std::vector<ParityCase> corpus = {
      // --- BinaryOperator: add/sub/mul/and/or/xor ---
      {
          "binop_mba_add_xor_and",
          "",
          "i32 %x, i32 %y",
          R"(
  %s1 = add i32 %x, %y
  %xo = xor i32 %x, %y
  %an = and i32 %x, %y
  %sh = shl i32 %an, 1
  %s2 = add i32 %xo, %sh
  %pred = icmp eq i32 %s1, %s2
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "binop_sub_mul_or_identity",
          "",
          "i32 %x",
          R"(
  %xp1 = add i32 %x, 1
  %prod = mul i32 %x, %xp1
  %bit = and i32 %prod, 1
  %o = or i32 %bit, 0
  %d = sub i32 %o, 0
  %pred = icmp ne i32 %d, 0
)",
          ExpectedTruth::AlwaysFalse,
      },
      // --- BinaryOperator: guarded udiv/urem/sdiv/srem ---
      {
          "binop_guarded_udiv_urem",
          "",
          "i8 %x, i8 %y",
          R"(
  %d = or i8 %y, 1
  %q = udiv i8 %x, %d
  %r = urem i8 %x, %d
  %qd = mul i8 %q, %d
  %rec = add i8 %qd, %r
  %pred = icmp eq i8 %rec, %x
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "binop_guarded_sdiv_srem",
          "",
          "i8 %x",
          R"(
  %q = sdiv i8 %x, 3
  %r = srem i8 %x, 3
  %q3 = mul i8 %q, 3
  %rec = add i8 %q3, %r
  %pred = icmp eq i8 %rec, %x
)",
          ExpectedTruth::AlwaysTrue,
      },
      // --- BinaryOperator: masked shl/lshr/ashr ---
      {
          "binop_masked_shifts",
          "",
          "i32 %x, i32 %s",
          R"(
  %sh1 = shl i32 %x, 1
  %ls1 = lshr i32 %sh1, 1
  %m = and i32 %x, 2147483647
  %eq1 = icmp eq i32 %ls1, %m
  %as = ashr i32 -8, 1
  %eq2 = icmp eq i32 %as, -4
  %pred = and i1 %eq1, %eq2
)",
          ExpectedTruth::AlwaysTrue,
      },
      // --- CastInst: trunc/zext/sext/bitcast/ptrtoint/inttoptr ---
      {
          "cast_trunc_zext_sext_bitcast",
          "",
          "i32 %x",
          R"(
  %t = trunc i32 %x to i8
  %z = zext i8 %t to i32
  %m = and i32 %x, 255
  %eq1 = icmp eq i32 %z, %m
  %s = sext i8 -1 to i32
  %eq2 = icmp eq i32 %s, -1
  %bc = bitcast i32 %x to float
  %bc2 = bitcast float %bc to i32
  %eq3 = icmp eq i32 %bc2, %x
  %a1 = and i1 %eq1, %eq2
  %pred = and i1 %a1, %eq3
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "cast_ptrtoint_inttoptr",
          "",
          "i64 %x",
          R"(
  %p = inttoptr i64 %x to ptr
  %i = ptrtoint ptr %p to i64
  %pred = icmp eq i64 %i, %x
)",
          ExpectedTruth::AlwaysTrue,
      },
      // --- ICmp signed/unsigned & Select ---
      {
          "icmp_signed_unsigned_select",
          "",
          "i32 %x, i32 %y",
          R"(
  %slt = icmp slt i32 %x, %y
  %sge = icmp sge i32 %x, %y
  %s_ok = xor i1 %slt, %sge
  %ugt = icmp ugt i32 %x, %y
  %ule = icmp ule i32 %x, %y
  %u_ok = xor i1 %ugt, %ule
  %sel = select i1 %slt, i32 1, i32 1
  %sel_ok = icmp eq i32 %sel, 1
  %a1 = and i1 %s_ok, %u_ok
  %pred = and i1 %a1, %sel_ok
)",
          ExpectedTruth::AlwaysTrue,
      },
      // --- FreezeInst ---
      {
          "freeze_defined_value",
          "",
          "i32 %x",
          R"(
  %fx = freeze i32 %x
  %pred = icmp eq i32 %fx, %x
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "freeze_undef_self_equal",
          "",
          "i32 %x",
          R"(
  %fu = freeze i32 undef
  %pred = icmp eq i32 %fu, %fu
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "freeze_poison_self_equal",
          "",
          "i32 %x",
          R"(
  %fp = freeze i32 poison
  %pred = icmp eq i32 %fp, %fp
)",
          ExpectedTruth::AlwaysTrue,
      },
      // --- Scalar Intrinsics: bswap, bitreverse, ctlz, cttz, ctpop, fshl, fshr, smin, smax, umin, umax, abs ---
      {
          "intrinsic_bswap_involution",
          "declare i32 @llvm.bswap.i32(i32)",
          "i32 %x",
          R"(
  %b1 = call i32 @llvm.bswap.i32(i32 %x)
  %b2 = call i32 @llvm.bswap.i32(i32 %b1)
  %pred = icmp eq i32 %b2, %x
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "intrinsic_bitreverse_involution",
          "declare i16 @llvm.bitreverse.i16(i16)",
          "i16 %x",
          R"(
  %r1 = call i16 @llvm.bitreverse.i16(i16 %x)
  %r2 = call i16 @llvm.bitreverse.i16(i16 %r1)
  %pred = icmp eq i16 %r2, %x
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "intrinsic_ctlz_cttz_reverse_relation",
          "declare i8 @llvm.ctlz.i8(i8, i1)\ndeclare i8 @llvm.cttz.i8(i8, i1)\ndeclare i8 @llvm.bitreverse.i8(i8)",
          "i8 %x",
          R"(
  %rev = call i8 @llvm.bitreverse.i8(i8 %x)
  %lz = call i8 @llvm.ctlz.i8(i8 %x, i1 false)
  %tz = call i8 @llvm.cttz.i8(i8 %rev, i1 false)
  %pred = icmp eq i8 %lz, %tz
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "intrinsic_ctpop_complement",
          "declare i8 @llvm.ctpop.i8(i8)",
          "i8 %x",
          R"(
  %nx = xor i8 %x, -1
  %p1 = call i8 @llvm.ctpop.i8(i8 %x)
  %p2 = call i8 @llvm.ctpop.i8(i8 %nx)
  %sum = add i8 %p1, %p2
  %pred = icmp eq i8 %sum, 8
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "intrinsic_fshl_fshr_rotate_inverse",
          "declare i16 @llvm.fshl.i16(i16, i16, i16)\ndeclare i16 @llvm.fshr.i16(i16, i16, i16)",
          "i16 %x, i16 %k",
          R"(
  %rl = call i16 @llvm.fshl.i16(i16 %x, i16 %x, i16 %k)
  %rr = call i16 @llvm.fshr.i16(i16 %rl, i16 %rl, i16 %k)
  %pred = icmp eq i16 %rr, %x
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "intrinsic_smin_smax_umin_umax",
          "declare i32 @llvm.smin.i32(i32, i32)\ndeclare i32 @llvm.smax.i32(i32, i32)\n"
          "declare i32 @llvm.umin.i32(i32, i32)\ndeclare i32 @llvm.umax.i32(i32, i32)",
          "i32 %x, i32 %y",
          R"(
  %sn = call i32 @llvm.smin.i32(i32 %x, i32 %y)
  %sx = call i32 @llvm.smax.i32(i32 %x, i32 %y)
  %s_le = icmp sle i32 %sn, %sx
  %un = call i32 @llvm.umin.i32(i32 %x, i32 %y)
  %ux = call i32 @llvm.umax.i32(i32 %x, i32 %y)
  %u_le = icmp ule i32 %un, %ux
  %pred = and i1 %s_le, %u_le
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "intrinsic_abs_nonneg_when_not_intmin",
          "declare i32 @llvm.abs.i32(i32, i1)",
          "i32 %x",
          R"(
  %a = call i32 @llvm.abs.i32(i32 %x, i1 false)
  %na = sub i32 0, %x
  %a2 = call i32 @llvm.abs.i32(i32 %na, i1 false)
  %pred = icmp eq i32 %a, %a2
)",
          ExpectedTruth::AlwaysTrue,
      },
      // --- Overflow intrinsics + ExtractValueInst ---
      {
          "intrinsic_uadd_with_overflow_flag",
          "declare {i32, i1} @llvm.uadd.with.overflow.i32(i32, i32)",
          "i32 %x",
          R"(
  %m = and i32 %x, 65535
  %ov = call {i32, i1} @llvm.uadd.with.overflow.i32(i32 %m, i32 %m)
  %val = extractvalue {i32, i1} %ov, 0
  %flg = extractvalue {i32, i1} %ov, 1
  %v_ok = icmp eq i32 %val, %val
  %not_flg = xor i1 %flg, true
  %pred = and i1 %v_ok, %not_flg
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "intrinsic_umul_with_overflow_flag",
          "declare {i32, i1} @llvm.umul.with.overflow.i32(i32, i32)",
          "i32 %x",
          R"(
  %m = and i32 %x, 255
  %ov = call {i32, i1} @llvm.umul.with.overflow.i32(i32 %m, i32 %m)
  %flg = extractvalue {i32, i1} %ov, 1
  %pred = icmp eq i1 %flg, false
)",
          ExpectedTruth::AlwaysTrue,
      },
      {
          "intrinsic_smul_with_overflow_flag",
          "declare {i32, i1} @llvm.smul.with.overflow.i32(i32, i32)",
          "i32 %x",
          R"(
  %m = and i32 %x, 255
  %ov = call {i32, i1} @llvm.smul.with.overflow.i32(i32 %m, i32 %m)
  %flg = extractvalue {i32, i1} %ov, 1
  %pred = icmp eq i1 %flg, true
)",
          ExpectedTruth::AlwaysFalse,
      },
      // --- UB cases: must fail-closed in BOTH engines ---
      {
          "ub_udiv_by_zero",
          "",
          "i32 %x",
          R"(
  %q = udiv i32 %x, 0
  %pred = icmp eq i32 %q, -1
)",
          ExpectedTruth::NotProvable,
      },
      {
          "ub_sdiv_intmin_neg1",
          "",
          "i32 %x",
          R"(
  %q = sdiv i32 %x, -1
  %n = sub i32 0, %x
  %pred = icmp eq i32 %q, %n
)",
          ExpectedTruth::NotProvable,
      },
      {
          "ub_oversized_shift",
          "",
          "i32 %x",
          R"(
  %s = shl i32 %x, 32
  %pred = icmp eq i32 %s, 0
)",
          ExpectedTruth::NotProvable,
      },
      {
          "ub_ctlz_zero_poison",
          "declare i8 @llvm.ctlz.i8(i8, i1)",
          "i8 %x",
          R"(
  %lz = call i8 @llvm.ctlz.i8(i8 %x, i1 true)
  %pred = icmp ule i8 %lz, 8
)",
          ExpectedTruth::NotProvable,
      },
      {
          "ub_abs_intmin_poison",
          "declare i8 @llvm.abs.i8(i8, i1)",
          "i8 %x",
          R"(
  %a = call i8 @llvm.abs.i8(i8 %x, i1 true)
  %pred = icmp sge i8 %a, 0
)",
          ExpectedTruth::NotProvable,
      },
      // --- undef / poison ---
      {
          "undef_self_cmp",
          "",
          "i32 %x",
          R"(
  %pred = icmp eq i32 undef, undef
)",
          ExpectedTruth::NotProvable,
      },
      {
          "poison_and_zero",
          "",
          "i32 %x",
          R"(
  %p = and i32 poison, 0
  %pred = icmp eq i32 %p, 0
)",
          ExpectedTruth::NotProvable,
      },
      // --- FP / Vector fail-closed ---
      {
          "fp_fcmp_oeq_self",
          "",
          "float %a",
          R"(
  %pred = fcmp oeq float %a, %a
)",
          ExpectedTruth::NotProvable,
      },
      {
          "vector_trunc_bitcast",
          "",
          "<2 x i32> %v",
          R"(
  %t = trunc <2 x i32> %v to <2 x i16>
  %i = bitcast <2 x i16> %t to i32
  %pred = icmp eq i32 %i, 0
)",
          ExpectedTruth::NotProvable,
      },
  };

  karyo::EquivOptions no_fuzz;
  no_fuzz.fuzz_rounds = 0;

  for (const auto& tc : corpus) {
    SCOPED_TRACE(tc.name);

    std::string branch_ir = std::string(tc.decls) + "\ndefine i32 @f(" + tc.params + ") {\nentry:\n" + tc.body +
                            "  br i1 %pred, label %t_bb, label %f_bb\nt_bb:\n  ret i32 1\nf_bb:\n  ret i32 2\n}\n";
    auto mod_br = karyo::LiftedModule::from_ir(branch_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod_br, nullptr) << branch_ir;

    std::string pred_ir =
        std::string(tc.decls) + "\ndefine i1 @f(" + tc.params + ") {\nentry:\n" + tc.body + "  ret i1 %pred\n}\n";
    auto mod_pred = karyo::LiftedModule::from_ir(pred_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod_pred, nullptr) << pred_ir;

    std::string true_ir = std::string("define i1 @f(") + tc.params + ") {\nentry:\n  ret i1 true\n}\n";
    std::string false_ir = std::string("define i1 @f(") + tc.params + ") {\nentry:\n  ret i1 false\n}\n";
    auto mod_true = karyo::LiftedModule::from_ir(true_ir, karyo::Arch::X86_64);
    auto mod_false = karyo::LiftedModule::from_ir(false_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod_true, nullptr);
    ASSERT_NE(mod_false, nullptr);

    // 1. Evaluate via SmtTranslator (verify_equiv)
    auto eq_true = karyo::SmtEngine::verify_equiv(*mod_pred, *mod_true, no_fuzz);
    auto eq_false = karyo::SmtEngine::verify_equiv(*mod_pred, *mod_false, no_fuzz);
    ExpectedTruth translator_truth = ExpectedTruth::NotProvable;
    if (eq_true.status == karyo::EquivStatus::Proven && eq_true.equivalent) {
      translator_truth = ExpectedTruth::AlwaysTrue;
    } else if (eq_false.status == karyo::EquivStatus::Proven && eq_false.equivalent) {
      translator_truth = ExpectedTruth::AlwaysFalse;
    }

    // 2. Evaluate via fold_opaque_predicates (eval_cone)
    uint32_t folded = karyo::passes::fold_opaque_predicates(mod_br->module(), mod_br->arch());
    ExpectedTruth opaque_truth = ExpectedTruth::NotProvable;
    if (folded == 1u) {
      const llvm::Function* F = mod_br->module().getFunction("f");
      ASSERT_NE(F, nullptr);
      const auto* br = llvm::dyn_cast<llvm::BranchInst>(F->getEntryBlock().getTerminator());
      ASSERT_NE(br, nullptr);
      ASSERT_TRUE(br->isUnconditional());
      if (br->getSuccessor(0)->getName() == "t_bb") {
        opaque_truth = ExpectedTruth::AlwaysTrue;
      } else if (br->getSuccessor(0)->getName() == "f_bb") {
        opaque_truth = ExpectedTruth::AlwaysFalse;
      }
    }

    EXPECT_EQ(translator_truth, tc.expected)
        << "SmtTranslator mismatch: eq_true=" << eq_true.reason << ", eq_false=" << eq_false.reason;
    EXPECT_EQ(opaque_truth, tc.expected) << "fold_opaque_predicates mismatch (folded=" << folded << ")";
    EXPECT_EQ(translator_truth, opaque_truth) << "Behavioral parity violation between SmtTranslator and eval_cone";
  }
}

TEST(Phase3SmtTest, SharedSmtIREvalDirectAPIAndNormalizedEquivalence) {
  auto mod = karyo::LiftedModule::from_ir(R"(
declare i16 @llvm.fshl.i16(i16, i16, i16)
declare i16 @llvm.fshr.i16(i16, i16, i16)
declare i16 @llvm.bitreverse.i16(i16)
declare {i16, i1} @llvm.umul.with.overflow.i16(i16, i16)

define i16 @f(i16 %x, i16 %k) {
entry:
  %rl = call i16 @llvm.fshl.i16(i16 %x, i16 %x, i16 %k)
  %rr = call i16 @llvm.fshr.i16(i16 %rl, i16 %rl, i16 %k)
  %br1 = call i16 @llvm.bitreverse.i16(i16 %rr)
  %br2 = call i16 @llvm.bitreverse.i16(i16 %br1)
  %ov = call {i16, i1} @llvm.umul.with.overflow.i16(i16 %br2, i16 1)
  %val = extractvalue {i16, i1} %ov, 0
  %flg = extractvalue {i16, i1} %ov, 1
  %res = select i1 %flg, i16 0, i16 %val
  ret i16 %res
}
)",
                                          karyo::Arch::X86_64);
  ASSERT_NE(mod, nullptr);
  const llvm::Function* F = mod->module().getFunction("f");
  ASSERT_NE(F, nullptr);

  karyo::smt::Context ctx;
  uint64_t sym_id = 0;
  bool saw_poison = false;
  bool saw_ub = false;
  std::unordered_map<const llvm::Value*, karyo::smt::Expr> env;

  karyo::smt::Expr sym_x = ctx.bv_const("x", 16);
  karyo::smt::Expr sym_k = ctx.bv_const("k", 16);
  env.emplace(F->getArg(0), sym_x);
  env.emplace(F->getArg(1), sym_k);

  karyo::SmtIREvalContext eval_ctx{
      ctx,
      64,
      /*eval_operand=*/nullptr,
      /*fresh_sym=*/
      [&](const char* prefix, unsigned bw) {
        std::string nm = std::string(prefix) + "_" + std::to_string(sym_id++);
        return ctx.bv_const(nm, bw);
      },
      /*on_ub=*/
      [&](const karyo::smt::Expr& defined, const karyo::smt::Expr& total_res, unsigned bw) {
        if (!defined.simplify().is_true()) saw_ub = true;
        std::string nm = "ub_" + std::to_string(sym_id++);
        return karyo::smt::ite(defined, total_res, ctx.bv_const(nm, bw));
      },
      /*on_poison=*/[&](const llvm::Value*, const std::string&) { saw_poison = true; },
      /*on_unsound=*/nullptr,
  };
  eval_ctx.eval_operand = [&](const llvm::Value* v) -> karyo::smt::Expr {
    if (auto it = env.find(v); it != env.end()) return it->second;
    auto pv = karyo::smt_eval_pure_value(v, eval_ctx);
    EXPECT_TRUE(pv.ok());
    return *pv.expr;
  };

  for (const auto& I : F->getEntryBlock()) {
    if (llvm::isa<llvm::ReturnInst>(&I)) break;
    if (I.getType()->isStructTy()) continue;
    auto res = karyo::smt_eval_pure_instruction(&I, eval_ctx);
    ASSERT_TRUE(res.ok()) << I.getOpcodeName() << ": " << res.reason;
    env.emplace(&I, std::move(*res.expr));
  }

  EXPECT_FALSE(saw_poison);
  EXPECT_FALSE(saw_ub);

  const auto* ret = llvm::cast<llvm::ReturnInst>(F->getEntryBlock().getTerminator());
  karyo::smt::Expr out_expr = eval_ctx.eval_operand(ret->getReturnValue());
  karyo::smt::Solver s(ctx);
  s.add(out_expr != sym_x);
  EXPECT_EQ(s.check(), karyo::smt::Result::UNSAT) << "Expected lowered expression to equal %x for all inputs";

  // Check wide APInt > 64 bits conversion
  llvm::APInt wide(128, 0);
  wide.setBit(127);
  wide.setBit(0);
  karyo::smt::Expr wide_bv = karyo::smt_bv_from_apint(ctx, wide);
  EXPECT_EQ(wide_bv.bw(), 128u);
  karyo::smt::Solver s_wide(ctx);
  s_wide.add(wide_bv.extract(127, 127) != ctx.bv_val(1, 1) || wide_bv.extract(0, 0) != ctx.bv_val(1, 1) ||
             wide_bv.extract(126, 1) != ctx.bv_val(0, 126));
  EXPECT_EQ(s_wide.check(), karyo::smt::Result::UNSAT);

  // Check fixed_type_bits on scalar, ptr, float, fixed vector, and void
  auto& lctx = mod->module().getContext();
  EXPECT_EQ(karyo::smt_fixed_type_bits(llvm::Type::getInt32Ty(lctx), 64), 32u);
  EXPECT_EQ(karyo::smt_fixed_type_bits(llvm::PointerType::get(lctx, 0), 32), 32u);
  EXPECT_EQ(karyo::smt_fixed_type_bits(llvm::Type::getFloatTy(lctx), 64), 32u);
  EXPECT_EQ(karyo::smt_fixed_type_bits(llvm::FixedVectorType::get(llvm::Type::getInt32Ty(lctx), 4), 64), 128u);
  EXPECT_EQ(karyo::smt_fixed_type_bits(llvm::Type::getVoidTy(lctx), 64), std::nullopt);
}

TEST(Phase3SmtTest, Phase1Soundness_SmtDynamicStructGepNotFalseProven) {
  const std::string ir_a = R"(
%S = type { i64, i64 }

define i64 @f(ptr addrspace(1) %p, i64 %i) {
entry:
  %g = getelementptr %S, ptr addrspace(1) %p, i64 %i, i32 0
  %v = load i64, ptr addrspace(1) %g, align 8
  ret i64 %v
}
)";
  const std::string ir_b = R"(
%S = type { i64, i64 }

define i64 @f(ptr addrspace(1) %p, i64 %i) {
entry:
  %g = getelementptr %S, ptr addrspace(1) %p, i64 %i, i32 1
  %v = load i64, ptr addrspace(1) %g, align 8
  ret i64 %v
}
)";
  auto mod_a = karyo::LiftedModule::from_ir(ir_a, karyo::Arch::X86_64);
  auto mod_b = karyo::LiftedModule::from_ir(ir_b, karyo::Arch::X86_64);
  ASSERT_NE(mod_a, nullptr);
  ASSERT_NE(mod_b, nullptr);

  auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
  EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
  EXPECT_FALSE(res.equivalent) << res.reason;
}

TEST(Phase3SmtTest, Phase1Soundness_SmtVoidReadnoneNoreturnNotIgnored) {
  const std::string ir_a = R"(
declare void @trap_a(i64) #0
attributes #0 = { noreturn nounwind readnone }

define i64 @f(i64 %x) {
entry:
  call void @trap_a(i64 %x)
  ret i64 %x
}
)";
  const std::string ir_b = R"(
define i64 @f(i64 %x) {
entry:
  ret i64 %x
}
)";
  auto mod_a = karyo::LiftedModule::from_ir(ir_a, karyo::Arch::X86_64);
  auto mod_b = karyo::LiftedModule::from_ir(ir_b, karyo::Arch::X86_64);
  ASSERT_NE(mod_a, nullptr);
  ASSERT_NE(mod_b, nullptr);

  karyo::EquivOptions opts;
  opts.fuzz_rounds = 0;
  auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b, opts);
  EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
  EXPECT_FALSE(res.equivalent) << res.reason;
}

TEST(Phase3SmtTest, Phase1Soundness_SmtRespectsAllocaAlignment) {
  const std::string ir_a = R"(
define i64 @f() {
entry:
  %pad = alloca i64, align 8
  %stk = alloca [65536 x i8], align 32
  %p = ptrtoint ptr %stk to i64
  %rem = and i64 %p, 31
  %ok = icmp eq i64 %rem, 0
  %res = zext i1 %ok to i64
  ret i64 %res
}
)";
  const std::string ir_b = R"(
define i64 @f() {
entry:
  %pad = alloca i64, align 8
  %stk = alloca [65536 x i8], align 32
  ret i64 1
}
)";
  auto mod_a = karyo::LiftedModule::from_ir(ir_a, karyo::Arch::X86_64);
  auto mod_b = karyo::LiftedModule::from_ir(ir_b, karyo::Arch::X86_64);
  ASSERT_NE(mod_a, nullptr);
  ASSERT_NE(mod_b, nullptr);

  auto res_default = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
  EXPECT_EQ(res_default.status, karyo::EquivStatus::Proven) << res_default.reason;
  EXPECT_TRUE(res_default.equivalent) << res_default.reason;

  karyo::EquivOptions no_fuzz;
  no_fuzz.fuzz_rounds = 0;
  auto res_smt = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b, no_fuzz);
  EXPECT_EQ(res_smt.status, karyo::EquivStatus::Proven) << res_smt.reason;
  EXPECT_TRUE(res_smt.equivalent) << res_smt.reason;
}

TEST(Phase3SmtTest, Phase1Soundness_SmtClobberRegFreshAcrossLoopAndClobberRangeInvalidatesLocalMem) {
  const std::string ir_a = R"(
declare i64 @karyo.intrinsic.clobber_reg.i64(i64, i64)

define i64 @f() {
entry:
  %a = call i64 @karyo.intrinsic.clobber_reg.i64(i64 0, i64 1)
  %b = call i64 @karyo.intrinsic.clobber_reg.i64(i64 0, i64 1)
  %x = xor i64 %a, %b
  ret i64 %x
}
)";
  const std::string ir_zero = R"(
define i64 @f() {
entry:
  ret i64 0
}
)";
  auto mod_a = karyo::LiftedModule::from_ir(ir_a, karyo::Arch::X86_64);
  auto mod_zero = karyo::LiftedModule::from_ir(ir_zero, karyo::Arch::X86_64);
  ASSERT_NE(mod_a, nullptr);
  ASSERT_NE(mod_zero, nullptr);

  karyo::EquivOptions no_fuzz;
  no_fuzz.fuzz_rounds = 0;
  auto eq = karyo::SmtEngine::verify_equiv(*mod_a, *mod_zero, no_fuzz);
  EXPECT_NE(eq.status, karyo::EquivStatus::Proven) << eq.reason;
  EXPECT_FALSE(eq.equivalent) << eq.reason;

  const std::string ir_clob = R"(
declare void @karyo.intrinsic.clobber_range(ptr, i64)
declare void @karyo.jump_indirect(i64, i64)

define void @f() {
entry:
  %a = alloca [16 x i8], align 8
  store i64 5368713216, ptr %a, align 8
  call void @karyo.intrinsic.clobber_range(ptr %a, i64 8)
  %t = load i64, ptr %a, align 8
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  ret void
}
)";
  auto mod_clob = karyo::LiftedModule::from_ir(ir_clob, karyo::Arch::X86_64);
  ASSERT_NE(mod_clob, nullptr);

  auto tsets = karyo::SmtEngine::enumerate_indirect_targets(*mod_clob);
  for (const auto& ts : tsets) {
    bool is_false_closed_single = ts.complete && ts.targets.size() == 1 && ts.targets[0] == 0x140001000ULL;
    EXPECT_FALSE(is_false_closed_single)
        << "enumerate_indirect_targets falsely proved complete={0x140001000} across clobber_range";
  }
}

TEST(Phase3SmtTest, Phase1Soundness_SmtStage1CtlzZeroPoisonParity) {
  const std::string ir_a = R"(
declare i64 @llvm.ctlz.i64(i64, i1)

define i64 @f(i64 %x) {
entry:
  %r = call i64 @llvm.ctlz.i64(i64 %x, i1 true)
  ret i64 %r
}
)";
  const std::string ir_b = R"(
declare i64 @llvm.ctlz.i64(i64, i1)

define i64 @f(i64 %x) {
entry:
  %is_z = icmp eq i64 %x, 0
  %nz = call i64 @llvm.ctlz.i64(i64 %x, i1 false)
  %r = select i1 %is_z, i64 0, i64 %nz
  ret i64 %r
}
)";
  auto mod_a = karyo::LiftedModule::from_ir(ir_a, karyo::Arch::X86_64);
  auto mod_b = karyo::LiftedModule::from_ir(ir_b, karyo::Arch::X86_64);
  ASSERT_NE(mod_a, nullptr);
  ASSERT_NE(mod_b, nullptr);

  karyo::EquivOptions opts;
  opts.fuzz_rounds = 16;
  auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b, opts);
  EXPECT_NE(res.status, karyo::EquivStatus::CounterexampleFound) << res.reason;
}

TEST(Phase3SmtTest, Phase2Soundness_DuplicateArgRegNamesNotFalseProven) {
  auto mod_a = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %rcx, i64 %y) {
entry:
  ret i64 %rcx
}
)",
                                            karyo::Arch::X86_64);
  auto mod_b = karyo::LiftedModule::from_ir(R"(
define i64 @g(i64 %x, i64 %rcx) {
entry:
  ret i64 %rcx
}
)",
                                            karyo::Arch::X86_64);
  ASSERT_NE(mod_a, nullptr);
  ASSERT_NE(mod_b, nullptr);

  auto res_default = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
  EXPECT_FALSE(res_default.equivalent) << res_default.reason;
  EXPECT_EQ(res_default.status, karyo::EquivStatus::CounterexampleFound) << res_default.reason;

  karyo::EquivOptions no_fuzz;
  no_fuzz.fuzz_rounds = 0;
  auto res_smt = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b, no_fuzz);
  EXPECT_FALSE(res_smt.equivalent) << res_smt.reason;
  EXPECT_EQ(res_smt.status, karyo::EquivStatus::CounterexampleFound) << res_smt.reason;
}

TEST(Phase3SmtTest, Phase2Soundness_Addrspace0PointerArgWritesCompared) {
  // Negative: differing writes through addrspace(0) pointer argument must be refuted.
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
define void @f(ptr %p) {
entry:
  store i64 1, ptr %p
  ret void
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
define void @g(ptr %p) {
entry:
  store i64 2, ptr %p
  ret void
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::CounterexampleFound) << res.reason;
  }

  // Positive control: local alloca scratch write + load through addrspace(0) pointer arg does not false-refute.
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
define i64 @f(ptr %p, i64 %x) {
entry:
  %tmp = alloca i64, align 8
  store i64 %x, ptr %tmp, align 8
  %tv = load i64, ptr %tmp, align 8
  %cur = load i64, ptr %p
  %sum = add i64 %cur, %tv
  store i64 %sum, ptr %p
  ret i64 %sum
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
define i64 @g(ptr %p, i64 %x) {
entry:
  %cur = load i64, ptr %p
  %sum = add i64 %cur, %x
  store i64 %sum, ptr %p
  ret i64 %sum
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_TRUE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Proven) << res.reason;
  }
}

TEST(Phase3SmtTest, Phase2Soundness_AllocaAddressSymbolicNotHardcoded) {
  auto mod_a = karyo::LiftedModule::from_ir(R"(
define i64 @f() {
entry:
  %a = alloca i64, align 8
  %p = ptrtoint ptr %a to i64
  ret i64 %p
}
)",
                                            karyo::Arch::X86_64);
  auto mod_b = karyo::LiftedModule::from_ir(R"(
define i64 @g() {
entry:
  ret i64 536870912
}
)",
                                            karyo::Arch::X86_64);
  ASSERT_NE(mod_a, nullptr);
  ASSERT_NE(mod_b, nullptr);

  auto res_default = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
  EXPECT_FALSE(res_default.equivalent) << res_default.reason;
  EXPECT_EQ(res_default.status, karyo::EquivStatus::CounterexampleFound) << res_default.reason;

  karyo::EquivOptions no_fuzz;
  no_fuzz.fuzz_rounds = 0;
  auto res_smt = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b, no_fuzz);
  EXPECT_FALSE(res_smt.equivalent) << res_smt.reason;
  EXPECT_EQ(res_smt.status, karyo::EquivStatus::CounterexampleFound) << res_smt.reason;
}

TEST(Phase3SmtTest, Phase2Soundness_UninitializedAllocaNotFalseProven) {
  auto mod_a = karyo::LiftedModule::from_ir(R"(
define i64 @f() {
entry:
  %a = alloca i64, align 8
  %v = load i64, ptr %a, align 8
  ret i64 %v
}
)",
                                            karyo::Arch::X86_64);
  auto mod_b = karyo::LiftedModule::from_ir(R"(
define i64 @g() {
entry:
  %b = alloca i64, align 8
  %v = load i64, ptr %b, align 8
  ret i64 %v
}
)",
                                            karyo::Arch::X86_64);
  ASSERT_NE(mod_a, nullptr);
  ASSERT_NE(mod_b, nullptr);

  auto res_default = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
  EXPECT_FALSE(res_default.equivalent) << res_default.reason;
  EXPECT_NE(res_default.status, karyo::EquivStatus::Proven) << res_default.reason;

  karyo::EquivOptions no_fuzz;
  no_fuzz.fuzz_rounds = 0;
  auto res_smt = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b, no_fuzz);
  EXPECT_FALSE(res_smt.equivalent) << res_smt.reason;
  EXPECT_NE(res_smt.status, karyo::EquivStatus::Proven) << res_smt.reason;
}

TEST(Phase3SmtTest, Phase2Soundness_StructIntrinsicAndNonNounwindFailClosed) {
  // (a) Unused struct-returning target intrinsic (e.g. rdrand) must fail closed (Unknown).
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
declare { i64, i32 } @llvm.x86.rdrand.64()

define i64 @f() {
entry:
  %r = call { i64, i32 } @llvm.x86.rdrand.64()
  ret i64 0
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
define i64 @g() {
entry:
  ret i64 0
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
  }

  // (b) `readnone` declaration without `nounwind` may unwind/throw and must fail closed.
  {
    auto mod_a = karyo::LiftedModule::from_ir(R"(
declare i32 @may_throw(i32) readnone

define i32 @f(i32 %x) {
entry:
  %r = call i32 @may_throw(i32 %x)
  %s = add i32 %r, 1
  ret i32 %s
}
)",
                                              karyo::Arch::X86_64);
    auto mod_b = karyo::LiftedModule::from_ir(R"(
declare i32 @may_throw(i32) readnone

define i32 @g(i32 %x) {
entry:
  %r = call i32 @may_throw(i32 %x)
  %s = add i32 1, %r
  ret i32 %s
}
)",
                                              karyo::Arch::X86_64);
    ASSERT_NE(mod_a, nullptr);
    ASSERT_NE(mod_b, nullptr);

    auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Unknown) << res.reason;
  }
}

TEST(Phase3SmtTest, Phase2Soundness_UnreachableWithDifferingWritesNotFalseProven) {
  auto mod_a = karyo::LiftedModule::from_ir(R"(
define void @f(ptr addrspace(1) %p) {
entry:
  store i64 1, ptr addrspace(1) %p
  unreachable
}
)",
                                            karyo::Arch::X86_64);
  auto mod_b = karyo::LiftedModule::from_ir(R"(
define void @g(ptr addrspace(1) %p) {
entry:
  store i64 2, ptr addrspace(1) %p
  unreachable
}
)",
                                            karyo::Arch::X86_64);
  ASSERT_NE(mod_a, nullptr);
  ASSERT_NE(mod_b, nullptr);

  auto res = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
  EXPECT_FALSE(res.equivalent) << res.reason;
  EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
}

TEST(Phase3SmtTest, Phase2Soundness_FoldOpaqueDoesNotFoldUnfrozenUndefXorSelf) {
  // Negative: `%a = xor i64 %x, undef; %b = xor i64 %a, %a` has two independent `undef` reads.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %x) {
entry:
  %a = xor i64 %x, undef
  %b = xor i64 %a, %a
  %c = icmp eq i64 %b, 0
  br i1 %c, label %t, label %f
t:
  ret i64 1
f:
  ret i64 2
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_opaque_predicates(mod->module(), mod->arch()), 0u);
  }

  // Positive control: `freeze` anchors `%a` so `%f ^ %f == 0` is provably AlwaysTrue.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %x) {
entry:
  %a = xor i64 %x, undef
  %fr = freeze i64 %a
  %b = xor i64 %fr, %fr
  %c = icmp eq i64 %b, 0
  br i1 %c, label %t, label %f
t:
  ret i64 1
f:
  ret i64 2
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_opaque_predicates(mod->module(), mod->arch()), 1u);
  }
}

TEST(Phase3SmtTest, AddressOfReturnAddressIsSymbolicNotHardcoded) {
  // Part A: returning addressofreturnaddress() vs hardcoded 0x7FFF0000 sentinel must not prove equivalent.
  {
    auto ma = karyo::LiftedModule::from_ir(R"(
declare ptr @llvm.addressofreturnaddress()
define i64 @f(i64 %x) {
  %p = call ptr @llvm.addressofreturnaddress()
  %v = ptrtoint ptr %p to i64
  %r = add i64 %v, %x
  ret i64 %r
}
)",
                                           karyo::Arch::X86_64);
    auto mb = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %x) {
  %r = add i64 2147418112, %x
  ret i64 %r
}
)",
                                           karyo::Arch::X86_64);
    ASSERT_NE(ma, nullptr);
    ASSERT_NE(mb, nullptr);
    karyo::EquivOptions opts;
    opts.timeout_ms = 5000;
    opts.fuzz_rounds = 0;
    auto eq = karyo::SmtEngine::verify_equiv(*ma, *mb, opts);
    EXPECT_EQ(eq.status, karyo::EquivStatus::CounterexampleFound);
    EXPECT_FALSE(eq.equivalent);
  }

  // Part B: overwriting caller return-address slot must be caught as caller-as0 divergence.
  {
    auto ma = karyo::LiftedModule::from_ir(R"(
declare ptr @llvm.addressofreturnaddress()
define i64 @f(i64 %x) {
  %p = call ptr @llvm.addressofreturnaddress()
  store i64 4660, ptr %p, align 8
  ret i64 %x
}
)",
                                           karyo::Arch::X86_64);
    auto mb = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %x) {
  ret i64 %x
}
)",
                                           karyo::Arch::X86_64);
    ASSERT_NE(ma, nullptr);
    ASSERT_NE(mb, nullptr);
    karyo::EquivOptions opts;
    opts.timeout_ms = 5000;
    opts.fuzz_rounds = 0;
    auto eq = karyo::SmtEngine::verify_equiv(*ma, *mb, opts);
    EXPECT_EQ(eq.status, karyo::EquivStatus::CounterexampleFound);
    EXPECT_FALSE(eq.equivalent);
  }

  // Part C (positive control): consistent caller return-address read verifies equivalent.
  {
    auto ma = karyo::LiftedModule::from_ir(R"(
declare ptr @llvm.addressofreturnaddress()
define i64 @f(i64 %x) {
  %p = call ptr @llvm.addressofreturnaddress()
  %ra = load i64, ptr %p, align 8
  %s = add i64 %ra, %x
  ret i64 %s
}
)",
                                           karyo::Arch::X86_64);
    auto mb = karyo::LiftedModule::from_ir(R"(
declare ptr @llvm.addressofreturnaddress()
define i64 @f(i64 %x) {
  %p = call ptr @llvm.addressofreturnaddress()
  %ra = load i64, ptr %p, align 8
  %s = add i64 %x, %ra
  ret i64 %s
}
)",
                                           karyo::Arch::X86_64);
    ASSERT_NE(ma, nullptr);
    ASSERT_NE(mb, nullptr);
    karyo::EquivOptions opts;
    opts.timeout_ms = 5000;
    opts.fuzz_rounds = 0;
    auto eq = karyo::SmtEngine::verify_equiv(*ma, *mb, opts);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven);
    EXPECT_TRUE(eq.equivalent);
  }

  // Part D: Asymmetric unused @llvm.addressofreturnaddress() call must still verify Proven (shared
  // initial_caller_as0_).
  {
    auto ma = karyo::LiftedModule::from_ir(R"(
declare ptr @llvm.addressofreturnaddress()
define i64 @f(i64 %x) {
  %p = call ptr @llvm.addressofreturnaddress()
  ret i64 %x
}
)",
                                           karyo::Arch::X86_64);
    auto mb = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %x) {
  ret i64 %x
}
)",
                                           karyo::Arch::X86_64);
    ASSERT_NE(ma, nullptr);
    ASSERT_NE(mb, nullptr);
    karyo::EquivOptions opts;
    opts.timeout_ms = 5000;
    opts.fuzz_rounds = 0;
    auto eq = karyo::SmtEngine::verify_equiv(*ma, *mb, opts);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven);
    EXPECT_TRUE(eq.equivalent);
  }
}

TEST(Phase3SmtTest, Milestone1A_SharedIrSemanticsPoisonAndMetadataIndirectResolution) {
  // 1. finite_domain: poison-flag check (`add nuw`) prevents false constant evaluation on overflow.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i8 @f_nuw(i1 %c) {
entry:
  %sel = select i1 %c, i8 -1, i8 1
  %sum = add nuw i8 %sel, 1
  ret i8 %sum
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("f_nuw");
    ASSERT_NE(F, nullptr);
    llvm::Instruction* sum_inst = nullptr;
    for (auto& I : F->getEntryBlock()) {
      if (I.getName() == "sum") sum_inst = &I;
    }
    ASSERT_NE(sum_inst, nullptr);
    auto ft = karyo::eval_boolean_cone(sum_inst);
    EXPECT_FALSE(ft.is_proven());
  }

  // 2. collect_finite_targets fails closed when `overlay != nullptr` without `may_alias_target_write`.
  {
    karyo::OverlayMap ov;
    uint64_t val = 0x140001050ULL;
    std::vector<uint8_t> bytes(8);
    std::memcpy(bytes.data(), &val, 8);
    ov.add_region(0x140003000ULL, bytes, karyo::MemoryMutability::Constant, "ro");
    auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @f_alias() {
entry:
  %p = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %p, align 8
  ret i64 %v
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("f_alias");
    ASSERT_NE(F, nullptr);
    llvm::Instruction* ld = F->getEntryBlock().getTerminator()->getPrevNode();
    ASSERT_NE(ld, nullptr);
    karyo::FiniteDomainOptions opts_unsafe;
    opts_unsafe.overlay = &ov;
    // may_alias_target_write intentionally unset -> must fail closed!
    EXPECT_FALSE(karyo::collect_finite_targets(ld, opts_unsafe).is_proven());

    karyo::FiniteDomainOptions opts_safe = opts_unsafe;
    opts_safe.may_alias_target_write = [](karyo::VA, uint64_t) { return false; };
    auto ok = karyo::collect_finite_targets(ld, opts_safe);
    EXPECT_TRUE(ok.is_proven());
    EXPECT_EQ(ok.values, (std::vector<llvm::APInt>{llvm::APInt(64, 0x140001050ULL)}));
  }

  // 3. fold_opaque_predicates fails closed when PHI step violates `add nsw`.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i32 @opaque_nsw_phi(i1 %cond) {
entry:
  br label %loop
loop:
  %p = phi i8 [ 127, %entry ], [ %next, %loop ]
  %s = add nsw i8 %p, 1
  %next = select i1 %cond, i8 127, i8 127
  %chk = icmp eq i8 %s, 0
  br i1 %chk, label %done, label %loop
done:
  ret i32 0
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    EXPECT_EQ(karyo::passes::fold_opaque_predicates(mod->module(), mod->arch()), 0u);
  }

  // 4. resolve_indirect_branches: metadata-only (!karyo.va) across arbitrary block names, scoped
  //    per-Function (another function's identical !karyo.va does not collide); ignores untagged
  //    `bb_140001030`; fails closed on duplicate !karyo.va within the same function.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64)

define i32 @helper() {
h_entry:
  br label %helper_same_va
helper_same_va:
  ret i32 99, !karyo.va !1
}

define i32 @custom_entry(i1 %c) #0 {
entry_a:
  %t = select i1 %c, i64 5368713264, i64 5368713280
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  ret i32 0
custom_alpha:
  ret i32 11, !karyo.va !1
custom_beta:
  ret i32 22, !karyo.va !2
}

attributes #0 = { "karyo.entry_func" }
!1 = !{i64 5368713264}
!2 = !{i64 5368713280}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::resolve_indirect_branches(mod->module(), mod->arch()), 1u);
    std::string ir = mod->to_ir_string();
    EXPECT_EQ(ir.find("call void @karyo.jump_indirect"), std::string::npos) << ir;
    EXPECT_NE(ir.find("label %custom_alpha"), std::string::npos);
    EXPECT_NE(ir.find("label %custom_beta"), std::string::npos);
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
  }
  {
    // Untagged `bb_140001030` / `bb_140001040` must NOT be matched by name scraping.
    auto mod_untagged = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64)
define i32 @f(i1 %c) {
bb_140001000:
  %t = select i1 %c, i64 5368713264, i64 5368713280
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  ret i32 0
bb_140001030:
  ret i32 1
bb_140001040:
  ret i32 2
}
)",
                                                     karyo::Arch::X86_64);
    ASSERT_NE(mod_untagged, nullptr);
    EXPECT_EQ(karyo::passes::resolve_indirect_branches(mod_untagged->module(), mod_untagged->arch()), 0u);
  }
  {
    // Duplicate !karyo.va on two blocks in the same function is ambiguous -> fail closed.
    auto mod_ambig = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64)
define i32 @f(i1 %c) {
entry:
  %t = select i1 %c, i64 5368713264, i64 5368713280
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  ret i32 0
t1a:
  ret i32 1, !karyo.va !1
t1b:
  ret i32 1, !karyo.va !1
t2:
  ret i32 2, !karyo.va !2
}
!1 = !{i64 5368713264}
!2 = !{i64 5368713280}
)",
                                                  karyo::Arch::X86_64);
    ASSERT_NE(mod_ambig, nullptr);
    EXPECT_EQ(karyo::passes::resolve_indirect_branches(mod_ambig->module(), mod_ambig->arch()), 0u);
  }

  // 5. SmtTranslator handles Arch::X86 GEPs even when IR omits target datalayout (default 64-bit index).
  {
    auto ma = karyo::LiftedModule::from_ir(R"(
define i32 @f(ptr %p) {
  %g = getelementptr i8, ptr %p, i32 4
  %v = ptrtoint ptr %g to i32
  ret i32 %v
}
)",
                                           karyo::Arch::X86);
    auto mb = karyo::LiftedModule::from_ir(R"(
define i32 @f(ptr %p) {
  %i = ptrtoint ptr %p to i32
  %v = add i32 %i, 4
  ret i32 %v
}
)",
                                           karyo::Arch::X86);
    ASSERT_NE(ma, nullptr);
    ASSERT_NE(mb, nullptr);
    karyo::EquivOptions opts;
    opts.timeout_ms = 5000;
    auto eq = karyo::SmtEngine::verify_equiv(*ma, *mb, opts);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven);
    EXPECT_TRUE(eq.equivalent);
  }
}

TEST(Phase3SmtEngine, ReadOnlyOpaquePredPoisonUndefAndEntryAttr) {
  // 1. Read-only SmtEngine::find_opaque_predicates reports decisions without mutating IR.
  {
    auto lm = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %x) #0 {
entry:
  %a = and i64 %x, 1
  %b = and i64 %x, 2
  %s = add i64 %a, %b
  %cmp = icmp eq i64 %s, 3
  %x0 = xor i64 %s, %x
  %eq = icmp eq i64 %x0, %x0
  br i1 %eq, label %t, label %e
t:
  %u = select i1 %cmp, i64 1, i64 2
  ret i64 %u
e:
  ret i64 99
}
attributes #0 = { "karyo.entry_func" }
)",
                                           karyo::Arch::X86_64);
    ASSERT_NE(lm, nullptr);
    const std::string before = lm->to_ir_string();
    auto decisions = karyo::SmtEngine::find_opaque_predicates(lm->module(), karyo::Arch::X86_64);
    EXPECT_EQ(lm->to_ir_string(), before);
    EXPECT_FALSE(decisions.empty());
  }

  // 2. passes::fold_opaque_predicates cleanly handles same-target diamond branch with PHI.
  {
    auto lm = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %x) #0 {
entry:
  %c = icmp eq i64 %x, %x
  br i1 %c, label %same, label %same
same:
  %p = phi i64 [ 1, %entry ], [ 2, %entry ]
  ret i64 %p
}
attributes #0 = { "karyo.entry_func" }
)",
                                           karyo::Arch::X86_64);
    ASSERT_NE(lm, nullptr);
    const uint32_t folded = karyo::passes::fold_opaque_predicates(lm->module(), karyo::Arch::X86_64);
    EXPECT_EQ(folded, 1u);
    std::string err;
    EXPECT_TRUE(lm->verify(&err)) << err;
  }

  // 3. smt_ir_eval poison flags: unconstrained poison-producing ops fail closed; guarded ops still prove.
  {
    const char* poison_irs[] = {
        R"(define i32 @f(i32 %x) { %r = add nsw i32 %x, 1
                                   ret i32 %r })",
        R"(define i32 @f(i32 %x) { %c = trunc i32 %x to i16
                                   %s = zext nneg i16 %c to i32
                                   ret i32 %s })",
        R"(define i32 @f(i32 %x, i32 %y) { %r = or disjoint i32 %x, %y
                                           ret i32 %r })",
        R"(define i32 @f(i32 %x) { %r = udiv exact i32 %x, 2
                                   ret i32 %r })",
        R"(define i16 @f(i32 %x) { %r = trunc nuw i32 %x to i16
                                   ret i16 %r })",
        R"(define i16 @f(i32 %x) { %r = trunc nsw i32 %x to i16
                                   ret i16 %r })",
    };
    const char* clean_irs[] = {
        R"(define i32 @f(i32 %x) { %r = add i32 %x, 1
                                   ret i32 %r })",
        R"(define i32 @f(i32 %x) { %c = trunc i32 %x to i16
                                   %s = sext i16 %c to i32
                                   ret i32 %s })",
        R"(define i32 @f(i32 %x, i32 %y) { %r = or i32 %x, %y
                                           ret i32 %r })",
        R"(define i32 @f(i32 %x) { %r = lshr i32 %x, 1
                                   ret i32 %r })",
        R"(define i16 @f(i32 %x) { %r = trunc i32 %x to i16
                                   ret i16 %r })",
        R"(define i16 @f(i32 %x) { %r = trunc i32 %x to i16
                                   ret i16 %r })",
    };
    for (size_t i = 0; i < 6; ++i) {
      auto ma = karyo::LiftedModule::from_ir(poison_irs[i], karyo::Arch::X86_64);
      auto mb = karyo::LiftedModule::from_ir(clean_irs[i], karyo::Arch::X86_64);
      ASSERT_NE(ma, nullptr);
      ASSERT_NE(mb, nullptr);
      auto eq = karyo::SmtEngine::verify_equiv(*ma, *mb);
      EXPECT_EQ(eq.status, karyo::EquivStatus::Unknown) << "case " << i;
      EXPECT_FALSE(eq.equivalent) << "case " << i;
    }

    auto ga = karyo::LiftedModule::from_ir(R"(
define i32 @f(i32 %x) {
  %m = and i32 %x, 1
  %r = add nuw i32 %m, 1
  ret i32 %r
})",
                                           karyo::Arch::X86_64);
    auto gb = karyo::LiftedModule::from_ir(R"(
define i32 @f(i32 %x) {
  %m = and i32 %x, 1
  %r = add i32 %m, 1
  ret i32 %r
})",
                                           karyo::Arch::X86_64);
    ASSERT_NE(ga, nullptr);
    ASSERT_NE(gb, nullptr);
    EXPECT_EQ(karyo::SmtEngine::verify_equiv(*ga, *gb).status, karyo::EquivStatus::Proven);

    auto na = karyo::LiftedModule::from_ir(R"(
define i64 @f(i32 %x) {
  %m = and i32 %x, 2147483647
  %r = zext nneg i32 %m to i64
  ret i64 %r
})",
                                           karyo::Arch::X86_64);
    auto nb = karyo::LiftedModule::from_ir(R"(
define i64 @f(i32 %x) {
  %m = and i32 %x, 2147483647
  %r = zext i32 %m to i64
  ret i64 %r
})",
                                           karyo::Arch::X86_64);
    ASSERT_NE(na, nullptr);
    ASSERT_NE(nb, nullptr);
    EXPECT_EQ(karyo::SmtEngine::verify_equiv(*na, *nb).status, karyo::EquivStatus::Proven);
  }

  // 4. Unfrozen undef read twice fails closed (Unknown); frozen undef proves Proven.
  {
    auto unfrozen = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %x) {
  %a = xor i64 %x, undef
  %b = xor i64 %a, %a
  ret i64 %b
})",
                                                 karyo::Arch::X86_64);
    auto frozen = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %x) {
  %a = xor i64 %x, undef
  %f = freeze i64 %a
  %b = xor i64 %f, %f
  ret i64 %b
})",
                                               karyo::Arch::X86_64);
    auto zero = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %x) {
  ret i64 0
})",
                                             karyo::Arch::X86_64);
    ASSERT_NE(unfrozen, nullptr);
    ASSERT_NE(frozen, nullptr);
    ASSERT_NE(zero, nullptr);
    auto u_res = karyo::SmtEngine::verify_equiv(*unfrozen, *zero);
    EXPECT_EQ(u_res.status, karyo::EquivStatus::Unknown);
    EXPECT_FALSE(u_res.equivalent);
    auto f_res = karyo::SmtEngine::verify_equiv(*frozen, *zero);
    EXPECT_EQ(f_res.status, karyo::EquivStatus::Proven);
    EXPECT_TRUE(f_res.equivalent);

    auto mem_unfrozen = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %x) {
  %slot = alloca i64
  %a = xor i64 %x, undef
  store i64 %a, ptr %slot
  %l1 = load i64, ptr %slot
  %l2 = load i64, ptr %slot
  %b = xor i64 %l1, %l2
  ret i64 %b
})",
                                                     karyo::Arch::X86_64);
    ASSERT_NE(mem_unfrozen, nullptr);
    auto m_res = karyo::SmtEngine::verify_equiv(*mem_unfrozen, *zero);
    EXPECT_EQ(m_res.status, karyo::EquivStatus::Unknown);
    EXPECT_FALSE(m_res.equivalent);
  }

  // 5. Explicit karyo.entry_func attribute selects entry function over arbitrary helper names.
  {
    auto ma = karyo::LiftedModule::from_ir(R"(
define i64 @helper_a(i64 %x) {
  ret i64 0
}
define i64 @custom_target(i64 %x) #0 {
  %r = add i64 %x, 42
  ret i64 %r
}
attributes #0 = { "karyo.entry_func" }
)",
                                           karyo::Arch::X86_64);
    auto mb = karyo::LiftedModule::from_ir(R"(
define i64 @helper_b(i64 %x) {
  ret i64 999
}
define i64 @other_name(i64 %x) #0 {
  %r = add i64 %x, 42
  ret i64 %r
}
attributes #0 = { "karyo.entry_func" }
)",
                                           karyo::Arch::X86_64);
    ASSERT_NE(ma, nullptr);
    ASSERT_NE(mb, nullptr);
    auto eq = karyo::SmtEngine::verify_equiv(*ma, *mb);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven);
    EXPECT_TRUE(eq.equivalent);
  }
}

TEST(Phase3SmtTest, EnumerateIndirectTargetsEnforcesSharedTranslationDeadline) {
  // Build a deep symbolic loop chain that would spend many seconds building Bitwuzla ASTs
  // if `SmtTranslator::translate()` ignored `timeout_ms`.
  std::ostringstream oss;
  oss << "declare void @karyo.jump_indirect(i64, i64, i64)\n";
  oss << "define void @heavy_crc_like(i64 %x) {\n";
  oss << "entry:\n  br label %loop0\n";
  constexpr int kStages = 40;
  for (int i = 0; i < kStages; ++i) {
    oss << "loop" << i << ":\n";
    if (i == 0) {
      oss << "  %acc0 = phi i64 [ %x, %entry ], [ %next" << (kStages - 1) << ", %j" << (kStages - 1) << " ]\n";
      oss << "  %cnt0 = phi i64 [ 0, %entry ], [ %cnt_next, %j" << (kStages - 1) << " ]\n";
    }
    const std::string prev = (i == 0) ? "%acc0" : ("%next" + std::to_string(i - 1));
    oss << "  %m" << i << " = mul i64 " << prev << ", 6364136223846793005\n";
    oss << "  %s" << i << " = lshr i64 %m" << i << ", 17\n";
    oss << "  %x" << i << " = xor i64 %m" << i << ", %s" << i << "\n";
    oss << "  %b" << i << " = and i64 %x" << i << ", 1\n";
    oss << "  %c" << i << " = icmp eq i64 %b" << i << ", 0\n";
    oss << "  br i1 %c" << i << ", label %t" << i << ", label %f" << i << "\n";
    oss << "t" << i << ":\n  %vt" << i << " = xor i64 %x" << i << ", 3988292384\n  br label %j" << i << "\n";
    oss << "f" << i << ":\n  %vf" << i << " = add i64 %x" << i << ", 1442695040888963407\n  br label %j" << i << "\n";
    oss << "j" << i << ":\n";
    oss << "  %next" << i << " = phi i64 [ %vt" << i << ", %t" << i << " ], [ %vf" << i << ", %f" << i << " ]\n";
    if (i + 1 < kStages) {
      oss << "  br label %loop" << (i + 1) << "\n";
    } else {
      oss << "  %cnt_next = add i64 %cnt0, 1\n";
      oss << "  %done = icmp uge i64 %cnt_next, 32\n";
      oss << "  br i1 %done, label %exit, label %loop0\n";
    }
  }
  oss << "exit:\n";
  oss << "  call void @karyo.jump_indirect(i64 %next" << (kStages - 1) << ", i64 5368713216, i64 1)\n";
  oss << "  ret void\n";
  oss << "}\n";

  auto mod = karyo::LiftedModule::from_ir(oss.str(), karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);

  const auto t0 = std::chrono::steady_clock::now();
  auto sets = karyo::SmtEngine::enumerate_indirect_targets(*mod, nullptr, /*max_targets=*/8, /*timeout_ms=*/50,
                                                           /*max_loop_iters=*/32);
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

  EXPECT_LT(elapsed_ms, 2000) << "enumerate_indirect_targets exceeded shared translation/solver deadline";
  ASSERT_EQ(sets.size(), 1u);
  EXPECT_FALSE(sets[0].complete);
}

TEST(Phase3SmtTest, EnumerateIndirectTargetsCoIResolvesJumpTableAndSwitchAfterHeavyLoop) {
  karyo::OverlayMap ov;
  const std::array<uint64_t, 4> jtbl = {0x140001100ULL, 0x140001200ULL, 0x140001300ULL, 0x140001400ULL};
  std::vector<uint8_t> jtbl_bytes(sizeof(jtbl));
  std::memcpy(jtbl_bytes.data(), jtbl.data(), sizeof(jtbl));
  ov.add_region(0x140002000ULL, jtbl_bytes, karyo::MemoryMutability::Constant, "jtbl");

  auto append_heavy_loop = [](std::ostringstream& oss, const char* next_label) {
    oss << "  br label %loop0\n";
    constexpr int kStages = 40;
    for (int i = 0; i < kStages; ++i) {
      oss << "loop" << i << ":\n";
      if (i == 0) {
        oss << "  %acc0 = phi i64 [ %x, %entry ], [ %next" << (kStages - 1) << ", %j" << (kStages - 1) << " ]\n";
        oss << "  %cnt0 = phi i64 [ 0, %entry ], [ %cnt_next, %j" << (kStages - 1) << " ]\n";
      }
      const std::string prev = (i == 0) ? "%acc0" : ("%next" + std::to_string(i - 1));
      oss << "  %m" << i << " = mul i64 " << prev << ", 6364136223846793005\n";
      oss << "  %s" << i << " = lshr i64 %m" << i << ", 17\n";
      oss << "  %x" << i << " = xor i64 %m" << i << ", %s" << i << "\n";
      oss << "  %b" << i << " = and i64 %x" << i << ", 1\n";
      oss << "  %c" << i << " = icmp eq i64 %b" << i << ", 0\n";
      oss << "  br i1 %c" << i << ", label %t" << i << ", label %f" << i << "\n";
      oss << "t" << i << ":\n  %vt" << i << " = xor i64 %x" << i << ", 3988292384\n  br label %j" << i << "\n";
      oss << "f" << i << ":\n  %vf" << i << " = add i64 %x" << i << ", 1442695040888963407\n  br label %j" << i << "\n";
      oss << "j" << i << ":\n";
      oss << "  %next" << i << " = phi i64 [ %vt" << i << ", %t" << i << " ], [ %vf" << i << ", %f" << i << " ]\n";
      if (i + 1 < kStages) {
        oss << "  br label %loop" << (i + 1) << "\n";
      } else {
        oss << "  %cnt_next = add i64 %cnt0, 1\n";
        oss << "  %done = icmp uge i64 %cnt_next, 32\n";
        oss << "  br i1 %done, label %" << next_label << ", label %loop0\n";
      }
    }
  };

  // 1. Guarded 4-entry GEP jump table after a heavy 40-stage loop resolves completely via CoI in milliseconds.
  {
    std::ostringstream oss;
    oss << "declare void @karyo.jump_indirect(i64, i64, i64)\n";
    oss << "define void @jtbl_after_loop(i64 %x, i64 %idx) {\n";
    oss << "entry:\n";
    append_heavy_loop(oss, "check_idx");
    oss << "check_idx:\n";
    oss << "  %in_range = icmp ult i64 %idx, 4\n";
    oss << "  br i1 %in_range, label %dispatch, label %out\n";
    oss << "dispatch:\n";
    oss << "  %ptr = getelementptr i64, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), i64 %idx\n";
    oss << "  %tgt = load i64, ptr addrspace(1) %ptr, align 8\n";
    oss << "  call void @karyo.jump_indirect(i64 %tgt, i64 5368713216, i64 1)\n";
    oss << "  ret void\n";
    oss << "out:\n  ret void\n}\n";

    auto mod = karyo::LiftedModule::from_ir(oss.str(), karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    const auto t0 = std::chrono::steady_clock::now();
    auto sets = karyo::SmtEngine::enumerate_indirect_targets(*mod, &ov, /*max_targets=*/16, /*timeout_ms=*/500,
                                                             /*max_loop_iters=*/32);
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(ms, 450);
    ASSERT_EQ(sets.size(), 1u);
    EXPECT_TRUE(sets[0].complete);
    EXPECT_EQ(sets[0].targets,
              (std::vector<karyo::VA>{0x140001100ULL, 0x140001200ULL, 0x140001300ULL, 0x140001400ULL}));
  }

  // 2. Dominating SwitchInst case edge resolves computed target after the same heavy loop.
  {
    std::ostringstream oss;
    oss << "declare void @karyo.jump_indirect(i64, i64, i64)\n";
    oss << "define void @sw_guard_after_loop(i64 %x, i64 %k) {\n";
    oss << "entry:\n";
    append_heavy_loop(oss, "sw_bb");
    oss << "sw_bb:\n";
    oss << "  switch i64 %k, label %out [ i64 2, label %case2 ]\n";
    oss << "case2:\n";
    oss << "  %off = shl i64 %k, 4\n";
    oss << "  %tgt = add i64 5368713216, %off\n";
    oss << "  call void @karyo.jump_indirect(i64 %tgt, i64 5368713280, i64 2)\n";
    oss << "  ret void\n";
    oss << "out:\n  ret void\n}\n";

    auto mod = karyo::LiftedModule::from_ir(oss.str(), karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    auto sets = karyo::SmtEngine::enumerate_indirect_targets(*mod, &ov, /*max_targets=*/16, /*timeout_ms=*/500,
                                                             /*max_loop_iters=*/32);
    ASSERT_EQ(sets.size(), 1u);
    EXPECT_TRUE(sets[0].complete);
    EXPECT_EQ(sets[0].targets, (std::vector<karyo::VA>{0x140001020ULL}));
  }

  // 3. Soundness negative: poison-producing `add nuw` overflow under dominating `reach` fails closed.
  {
    auto mod_poison = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64, i64)
define void @poison_jind(i64 %idx) {
entry:
  %in_range = icmp ult i64 %idx, 2
  br i1 %in_range, label %dispatch, label %out
dispatch:
  %bad = add nuw i64 %idx, -1
  %p = add i64 5368713216, %bad
  call void @karyo.jump_indirect(i64 %p, i64 5368713216, i64 3)
  ret void
out:
  ret void
}
)",
                                                   karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_poison, nullptr);
    auto sets = karyo::SmtEngine::enumerate_indirect_targets(*mod_poison, &ov, /*max_targets=*/16, /*timeout_ms=*/500);
    ASSERT_EQ(sets.size(), 1u);
    EXPECT_FALSE(sets[0].complete);
  }

  // 4. Soundness negative: a symbolic store that may alias the Constant jump table prevents CoI
  //    from returning stale overlay targets even after a heavy loop.
  {
    std::ostringstream oss;
    oss << "declare void @karyo.jump_indirect(i64, i64, i64)\n";
    oss << "define void @aliased_jtbl_after_loop(i64 %x, i64 %idx, ptr addrspace(1) %sym_ptr) {\n";
    oss << "entry:\n";
    oss << "  store i64 %x, ptr addrspace(1) %sym_ptr, align 8\n";
    append_heavy_loop(oss, "check_idx");
    oss << "check_idx:\n";
    oss << "  %in_range = icmp ult i64 %idx, 4\n";
    oss << "  br i1 %in_range, label %dispatch, label %out\n";
    oss << "dispatch:\n";
    oss << "  %ptr = getelementptr i64, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), i64 %idx\n";
    oss << "  %tgt = load i64, ptr addrspace(1) %ptr, align 8\n";
    oss << "  call void @karyo.jump_indirect(i64 %tgt, i64 5368713216, i64 4)\n";
    oss << "  ret void\n";
    oss << "out:\n  ret void\n}\n";

    auto mod_alias = karyo::LiftedModule::from_ir(oss.str(), karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_alias, nullptr);
    auto sets = karyo::SmtEngine::enumerate_indirect_targets(*mod_alias, &ov, /*max_targets=*/16, /*timeout_ms=*/100,
                                                             /*max_loop_iters=*/32);
    ASSERT_EQ(sets.size(), 1u);
    EXPECT_FALSE(sets[0].complete);
  }

  // 5. Scalable GEP source element type must fail closed without asserting in smt_eval_gep.
  {
    auto mod_scal = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64, i64)
define void @scalable_gep_jind(ptr %p, i64 %i) {
entry:
  %q = getelementptr <vscale x 4 x i32>, ptr %p, i64 %i
  %v = ptrtoint ptr %q to i64
  call void @karyo.jump_indirect(i64 %v, i64 5368713216, i64 5)
  ret void
}
)",
                                                 karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_scal, nullptr);
    auto sets = karyo::SmtEngine::enumerate_indirect_targets(*mod_scal, &ov, /*max_targets=*/8, /*timeout_ms=*/200);
    ASSERT_EQ(sets.size(), 1u);
    EXPECT_FALSE(sets[0].complete);
  }
}

TEST(Phase3SmtTest, BranchComparisonsRecoversObfuscatedPredicatesAndGuardsSwitchRewrite) {
  // 1. Obfuscated flag-arithmetic signed comparison (`SF ^ OF` computed via bitops),
  //    compound operand stand-in (`r8 - (rcx + rdx)`), boundary solving (`orig(a) != orig(a-1)`),
  //    and multi-function module coverage.
  {
    const char* ir = R"(
define i32 @helper_boundary(i32 %x) {
entry:
  %sub = sub i32 %x, 100
  %lt = icmp ult i32 %x, 100
  %ge_inv = xor i1 %lt, true
  %z = zext i1 %ge_inv to i32
  %m = xor i32 %z, 1
  %cond = icmp eq i32 %m, 0
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}

define i32 @main_cmp(i32 %a, i32 %b, i32 %c) "karyo.entry_func" {
entry:
  ; Obfuscated signed less-than: ((a - b) ^ ((a ^ b) & ((a - b) ^ a))) <s 0  <=>  a <s b
  %diff = sub i32 %a, %b
  %ab = xor i32 %a, %b
  %da = xor i32 %diff, %a
  %ov_bits = and i32 %ab, %da
  %sfo = xor i32 %diff, %ov_bits
  %cond1 = icmp slt i32 %sfo, 0
  br i1 %cond1, label %bb_compound, label %ret_no

bb_compound:
  ; Compound operand stand-in: ((c - (a + b)) == 0) via bitwise OR/negation
  %sum = add i32 %a, %b
  %d2 = sub i32 %c, %sum
  %nd2 = sub i32 0, %d2
  %or2 = or i32 %d2, %nd2
  %s2 = lshr i32 %or2, 31
  %cond2 = icmp eq i32 %s2, 0
  br i1 %cond2, label %ret_yes, label %ret_mid

ret_yes:
  ret i32 10
ret_mid:
  ret i32 20
ret_no:
  ret i32 30
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);

    // Read-only analysis must find all 3 comparisons across both defined functions.
    auto found = karyo::SmtEngine::find_branch_comparisons(opt->module(), karyo::Arch::X86_64, nullptr, 1000);
    EXPECT_EQ(found.size(), 3u);

    bool cfg_changed = true;
    const uint32_t rewritten =
        karyo::passes::recover_branch_comparisons(opt->module(), karyo::Arch::X86_64, nullptr, 1000, &cfg_changed);
    EXPECT_EQ(rewritten, 3u);
    EXPECT_FALSE(cfg_changed);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();

    // Verify simplified IR matches original IR bit-for-bit on both functions!
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\n" << opt->to_ir_string();
    const std::string opt_txt = opt->to_ir_string();
    EXPECT_EQ(opt_txt.find("lshr"), std::string::npos) << opt_txt;
    EXPECT_EQ(opt_txt.find("and i32"), std::string::npos) << opt_txt;
  }

  // 2. 2-case `unreachable`-default SwitchInst lowers to CondBr and sets `cfg_changed = true`;
  //    must REFUSE when default_dest == case_dest or when default contains `@llvm.trap()`.
  {
    const char* sw_ok_ir = R"(
define i32 @sw_ok(i32 %x) {
entry:
  switch i32 %x, label %def [
    i32 7, label %c1
    i32 9, label %c2
  ]
c1:
  ret i32 1
c2:
  ret i32 2
def:
  unreachable
}
)";
    auto mod = karyo::LiftedModule::from_ir(sw_ok_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    // Run via NewPM pipeline (`smt_branch_cmp,simplifycfg`) to validate PreservedAnalyses!
    mod->run_passes("smt_branch_cmp<timeout_ms=500>,simplifycfg");
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    EXPECT_EQ(mod->to_ir_string().find("switch "), std::string::npos) << mod->to_ir_string();
  }

  {
    const char* sw_shared_def_ir = R"(
define i32 @sw_shared_def(i32 %x) {
entry:
  switch i32 %x, label %def [
    i32 7, label %def
    i32 9, label %c2
  ]
c2:
  ret i32 2
def:
  unreachable
}
)";
    auto mod = karyo::LiftedModule::from_ir(sw_shared_def_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    bool cfg_changed = true;
    EXPECT_EQ(karyo::passes::recover_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 500, &cfg_changed),
              0u);
    EXPECT_FALSE(cfg_changed);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
  }

  {
    const char* sw_trap_def_ir = R"(
declare void @llvm.trap()
define i32 @sw_trap_def(i32 %x) {
entry:
  switch i32 %x, label %def [
    i32 7, label %c1
    i32 9, label %c2
  ]
c1:
  ret i32 1
c2:
  ret i32 2
def:
  call void @llvm.trap()
  unreachable
}
)";
    auto mod = karyo::LiftedModule::from_ir(sw_trap_def_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    bool cfg_changed = true;
    EXPECT_EQ(karyo::passes::recover_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 500, &cfg_changed),
              0u);
    EXPECT_FALSE(cfg_changed);
    EXPECT_NE(mod->to_ir_string().find("switch "), std::string::npos);
  }

  // 3. Soundness negative: UB (`add nsw` overflow) or `undef` in condition cone must fail closed.
  {
    const char* ub_ir = R"(
define i32 @ub_cone(i32 %a, i32 %b) {
entry:
  %d = sub nsw i32 %a, %b
  %z = xor i32 %d, 0
  %n = sub i32 0, %z
  %o = or i32 %z, %n
  %cond = icmp eq i32 %o, 0
  br i1 %cond, label %t, label %f
t:
  ret i32 1
f:
  ret i32 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(ub_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::SmtEngine::find_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 500).size(), 0u);
  }

  {
    const char* undef_ir = R"(
define i32 @undef_cone(i32 %a) {
entry:
  %u = sub i32 %a, undef
  %x = xor i32 %u, %u
  %y = add i32 %x, 1
  %cond = icmp eq i32 %y, 1
  br i1 %cond, label %t, label %f
t:
  ret i32 1
f:
  ret i32 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(undef_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::SmtEngine::find_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 500).size(), 0u);
  }

  // 4. Adversarial soundness regressions: masked PHI poison/undef, freeze+select poison drop,
  //    depth>48 nsw/poison cones, and idempotence / no-op refusal on simple `icmp` & `i1` cones.
  {
    const char* freeze_select_ir = R"(
define i32 @freeze_and_select_poison(i1 noundef %flag, i32 noundef %x, i32 noundef %y) {
entry:
  br i1 %flag, label %left, label %right
left:
  br label %merge
right:
  br label %merge
merge:
  %p = phi i32 [ poison, %left ], [ %x, %right ]
  %f = freeze i32 %p
  %d1 = sub i32 %p, %y
  %d2 = sub i32 %f, %y
  %s = select i1 %flag, i32 %d2, i32 %d1
  %cond = icmp eq i32 %s, 0
  br i1 %cond, label %t, label %f_bb
t:
  ret i32 1
f_bb:
  ret i32 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(freeze_select_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::SmtEngine::find_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 500).size(), 0u);
  }

  {
    const char* masked_phi_ir = R"(
define i32 @phi_poison_and_undef_masked(i1 noundef %flag, i32 noundef %x) {
entry:
  br i1 %flag, label %left, label %right
left:
  br label %merge
right:
  br label %merge
merge:
  %p = phi i32 [ poison, %left ], [ %x, %right ]
  %d = sub i32 %p, %p
  %s = select i1 %flag, i32 0, i32 %d
  %c1 = icmp eq i32 %s, 0
  br i1 %c1, label %next, label %f_bb
next:
  %u = phi i32 [ undef, %merge ]
  %du = sub i32 %u, %u
  %z = and i32 %du, 0
  %c2 = icmp eq i32 %z, 0
  br i1 %c2, label %t, label %f_bb
t:
  ret i32 1
f_bb:
  ret i32 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(masked_phi_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::SmtEngine::find_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 500).size(), 0u);
  }

  {
    std::ostringstream oss;
    oss << "define i32 @depth49_nsw(i32 noundef %a, i32 noundef %b) {\nentry:\n"
        << "  %safe = icmp eq i32 %a, 0\n"
        << "  %p = add nsw i32 %a, %b\n"
        << "  %d = sub i32 %p, %p\n"
        << "  %s0 = select i1 %safe, i32 %d, i32 0\n";
    for (int i = 1; i <= 46; ++i) {
      oss << "  %s" << i << " = xor i32 %s" << (i - 1) << ", 0\n";
    }
    oss << "  %cond = icmp eq i32 %s46, 0\n"
        << "  br i1 %cond, label %t, label %f\n"
        << "t:\n  ret i32 1\nf:\n  ret i32 0\n}\n";
    auto mod = karyo::LiftedModule::from_ir(oss.str(), karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::SmtEngine::find_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 500).size(), 0u);
  }

  {
    const char* idemp_ir = R"(
define i32 @idempotent_and_i1(i32 %a, i32 %b, i32 %c) {
entry:
  %c1 = icmp slt i32 %a, %b
  %c2 = icmp eq i32 %a, 0
  %cond1 = add i1 %c1, %c2
  br i1 %cond1, label %next, label %out
next:
  %s1 = add i32 %a, %b
  %s2 = add i32 %s1, %c
  %cond2 = icmp slt i32 %s2, 0
  br i1 %cond2, label %yes, label %out
yes:
  ret i32 1
out:
  ret i32 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(idemp_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::recover_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 500), 0u);
  }

  // 5. Round-2 adversarial regressions: multi-use undef leaf inside single operand, shared leaf
  //    behind IntrinsicInst, and narrowed `trunc` icmp idempotence.
  {
    const char* multi_undef_ir = R"(
declare i32 @llvm.bswap.i32(i32)

define i32 @self_undef_phi_inside_lhs(i1 noundef %flag, i32 noundef %y, i32 noundef %z) {
entry:
  br i1 %flag, label %left, label %right
left:
  %u = xor i32 %y, undef
  br label %merge
right:
  br label %merge
merge:
  %p = phi i32 [ %u, %left ], [ %y, %right ]
  %d = sub i32 %p, %p
  %a = add i32 %d, %y
  %q = sub i32 %a, %z
  %m = and i32 %q, 0
  %e = xor i32 %y, %z
  %v = or i32 %e, %m
  %cond = icmp eq i32 %v, 0
  br i1 %cond, label %t, label %f
t:
  ret i32 1
f:
  ret i32 0
}

define i32 @bswap_undef_nonconst(i32 %p, i32 noundef %y) {
entry:
  %b1 = call i32 @llvm.bswap.i32(i32 %p)
  %b2 = call i32 @llvm.bswap.i32(i32 %p)
  %b2y = add i32 %b2, %y
  %diff = sub i32 %b1, %b2y
  %m = and i32 %diff, 0
  %v = or i32 %y, %m
  %cond = icmp eq i32 %v, 0
  br i1 %cond, label %t, label %f
t:
  ret i32 1
f:
  ret i32 0
}

define i32 @trunc_zero_pingpong(i32 %a, i32 %b) {
entry:
  %x = add i32 %a, %b
  %tx = trunc i32 %x to i8
  %cond = icmp slt i8 %tx, 0
  br i1 %cond, label %t, label %f
t:
  ret i32 1
f:
  ret i32 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(multi_undef_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    // `@self_undef_phi_inside_lhs` and `@trunc_zero_pingpong` must NOT rewrite (0);
    // `@bswap_undef_nonconst` must NOT emit `%b1 == %b2y` (duplicating `%p`), and instead cleanly
    // collapses to the sound `noundef` comparison `icmp eq i32 %y, 0` (1), then reaches fixpoint (0).
    EXPECT_EQ(karyo::passes::recover_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 500), 1u);
    EXPECT_EQ(karyo::passes::recover_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 500), 0u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string txt = mod->to_ir_string();
    EXPECT_NE(txt.find("icmp eq i32 %y, 0"), std::string::npos) << txt;
    EXPECT_EQ(txt.find("icmp eq i32 %b1"), std::string::npos) << txt;
    EXPECT_EQ(txt.find("icmp eq i32 %a, %z"), std::string::npos) << txt;
  }
}

TEST(Phase3SmtTest, ConeSliceFreezeAndAcyclicMergePhiSoundness) {
  // 1. Isolated `FreezeInst` absorbs poison from `add nsw` so an invariant over the frozen value folds,
  //    while the unfrozen `add nsw` stays conservatively unfolded.
  {
    const char* ir = R"(
define i32 @freeze_absorbs_poison(i32 %x) {
entry:
  %a = add nsw i32 %x, 1
  %f = freeze i32 %a
  %eq = icmp eq i32 %f, %f
  br i1 %eq, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    auto decs = karyo::SmtEngine::find_opaque_predicates(mod->module(), karyo::Arch::X86_64);
    ASSERT_EQ(decs.size(), 1u);
    EXPECT_TRUE(decs[0].always_true);
  }

  // 2. Diamond-DAG acyclic merge `PHINode` with shared subexpressions and UB-free `or disjoint` arms
  //    must fold cleanly (regression for `mentions_phi` visited-set bug and bounded arm-UB proof).
  {
    const char* ir = R"(
define i32 @diamond_acyclic_phi_or_disjoint(i1 %c, i32 %x) {
entry:
  %lo = and i32 %x, 15
  br i1 %c, label %left, label %right
left:
  %a1 = or disjoint i32 %lo, 16
  %a2 = xor i32 %a1, %lo
  br label %merge
right:
  %b1 = or disjoint i32 %lo, 32
  %b2 = xor i32 %b1, %lo
  br label %merge
merge:
  %p = phi i32 [ %a2, %left ], [ %b2, %right ]
  %m = and i32 %p, 15
  %cond = icmp eq i32 %m, 0
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    auto decs = karyo::SmtEngine::find_opaque_predicates(mod->module(), karyo::Arch::X86_64);
    ASSERT_EQ(decs.size(), 1u);
    EXPECT_TRUE(decs[0].always_true);
  }

  // 3. Mutually recursive loop PHIs with non-constant entry must NOT be treated as acyclic merge PHIs.
  {
    const char* ir = R"(
define i1 @counterexample_mutual_phi(i32 %x, i1 %c) {
entry:
  br label %loop
loop:
  %phi_a = phi i32 [ %x, %entry ], [ %b_plus_1, %latch ]
  %phi_b = phi i32 [ %x, %entry ], [ %phi_a, %latch ]
  %diff = sub i32 %phi_a, %x
  %pred = icmp ult i32 %diff, 2
  br i1 %pred, label %latch, label %exit
latch:
  %b_plus_1 = add i32 %phi_b, 1
  br i1 %c, label %loop, label %exit
exit:
  ret i1 %pred
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    auto decs = karyo::SmtEngine::find_opaque_predicates(mod->module(), karyo::Arch::X86_64);
    EXPECT_TRUE(decs.empty());
  }

  // 4. Independent `freeze`s of the same potentially-poison `add nuw` must NOT be equated via
  //    shared `cone_memo_`, and an outer unfrozen use of `%x` must preserve outer poison/UB.
  {
    const char* ir_multi_freeze = R"(
define void @freeze_memo_distinct(i32 %a) {
entry:
  %x = add nuw i32 %a, 2
  %f1 = freeze i32 %x
  %f2 = freeze i32 %x
  %f3 = freeze i32 %x
  %c1 = icmp eq i32 %f1, %f1
  %c2 = icmp eq i32 %f2, %f3
  %cond = and i1 %c1, %c2
  br i1 %cond, label %t, label %f
t:
  ret void
f:
  ret void
}
)";
    auto mod1 = karyo::LiftedModule::from_ir(ir_multi_freeze, karyo::Arch::X86_64);
    ASSERT_NE(mod1, nullptr);
    EXPECT_TRUE(karyo::SmtEngine::find_opaque_predicates(mod1->module(), karyo::Arch::X86_64).empty());

    const char* ir_outer_poison = R"(
define void @freeze_memo_outer_ub(i32 %a) {
entry:
  %x = add nuw i32 %a, 2
  %f = freeze i32 %x
  %c1 = icmp eq i32 %f, %f
  %c2 = icmp eq i32 %x, %x
  %cond = and i1 %c1, %c2
  br i1 %cond, label %yes, label %no
yes:
  ret void
no:
  ret void
}
)";
    auto mod2 = karyo::LiftedModule::from_ir(ir_outer_poison, karyo::Arch::X86_64);
    ASSERT_NE(mod2, nullptr);
    EXPECT_TRUE(karyo::SmtEngine::find_opaque_predicates(mod2->module(), karyo::Arch::X86_64).empty());
  }

  // 5. Independent `freeze`s wrapping an opaque `LoadInst` or `CallBase` inside pure arithmetic
  //    (`add %ld, 1`, `add %c, 1`) must NOT be equated via `cone_memo_`.
  {
    const char* ir_load_freeze = R"(
define void @two_freezes_of_add_load(ptr addrspace(1) %p) {
entry:
  %ld = load i32, ptr addrspace(1) %p, align 4
  %x = add i32 %ld, 1
  %f1 = freeze i32 %x
  %f2 = freeze i32 %x
  %eq = icmp eq i32 %f1, %f2
  br i1 %eq, label %yes, label %no
yes:
  ret void
no:
  ret void
}
)";
    auto m_ld = karyo::LiftedModule::from_ir(ir_load_freeze, karyo::Arch::X86_64);
    ASSERT_NE(m_ld, nullptr);
    EXPECT_TRUE(karyo::SmtEngine::find_opaque_predicates(m_ld->module(), karyo::Arch::X86_64).empty());

    const char* ir_call_freeze = R"(
declare i32 @ext_opaque_call()
define void @two_freezes_of_add_call() {
entry:
  %c = call i32 @ext_opaque_call()
  %x = add i32 %c, 1
  %f1 = freeze i32 %x
  %f2 = freeze i32 %x
  %eq = icmp eq i32 %f1, %f2
  br i1 %eq, label %yes, label %no
yes:
  ret void
no:
  ret void
}
)";
    auto m_call = karyo::LiftedModule::from_ir(ir_call_freeze, karyo::Arch::X86_64);
    ASSERT_NE(m_call, nullptr);
    EXPECT_TRUE(karyo::SmtEngine::find_opaque_predicates(m_call->module(), karyo::Arch::X86_64).empty());
  }
}

TEST(Phase3SmtTest, BranchComparisonsAcyclicMergePhiAndSoundnessRefusals) {
  auto verify_recover = [](const char* ir, uint32_t expected_rewrites) -> std::string {
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(orig, nullptr);
    EXPECT_NE(opt, nullptr);
    if (!orig || !opt) return {};
    const uint32_t rw = karyo::passes::recover_branch_comparisons(opt->module(), karyo::Arch::X86_64, nullptr, 1000);
    EXPECT_EQ(rw, expected_rewrites) << opt->to_ir_string();
    // Idempotence: second pass must reach fixpoint.
    EXPECT_EQ(karyo::passes::recover_branch_comparisons(opt->module(), karyo::Arch::X86_64, nullptr, 1000), 0u)
        << opt->to_ir_string();
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << opt->to_ir_string();
    return opt->to_ir_string();
  };

  // 1. Short-circuit diamond merge PHI: `(a <u b) || (a == b)` -> `icmp ule i64 %a, %b`
  //    (both `noundef` and `freeze` inputs satisfy Alive2 guard-re-read soundness).
  {
    const char* ir = R"(
define i32 @short_circuit_ule(i64 noundef %a, i64 noundef %b) {
entry:
  %lt = icmp ult i64 %a, %b
  br i1 %lt, label %merge, label %rhs
rhs:
  %eq = icmp eq i64 %a, %b
  br label %merge
merge:
  %p = phi i1 [ true, %entry ], [ %eq, %rhs ]
  br i1 %p, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out = verify_recover(ir, 1u);
    EXPECT_NE(out.find("icmp ule i64 %a, %b"), std::string::npos) << out;
    EXPECT_EQ(out.find("phi i1"), std::string::npos) << out;
  }

  // 2. Correlated sibling merge PHIs + threshold discovery across a diamond (using `freeze`d
  //    inputs like lifted IR): `a < 50 ? (4, 2) : (a < 100 ? (4, 2) : (0, 1))` tested for
  //    `(m0 == 4 && m1 == 2)` must recover `icmp ult i64 %af, 100`.
  {
    const char* ir = R"(
define i32 @correlated_sibling_phis_threshold(i64 %a) {
entry:
  %af = freeze i64 %a
  %c1 = icmp ult i64 %af, 50
  br i1 %c1, label %left, label %right
left:
  br label %merge
right:
  %c2 = icmp ult i64 %af, 100
  %v0 = select i1 %c2, i64 4, i64 0
  %v1 = select i1 %c2, i64 2, i64 1
  br label %merge
merge:
  %m0 = phi i64 [ 4, %left ], [ %v0, %right ]
  %m1 = phi i64 [ 2, %left ], [ %v1, %right ]
  %e0 = icmp eq i64 %m0, 4
  %e1 = icmp eq i64 %m1, 2
  %both = and i1 %e0, %e1
  br i1 %both, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out = verify_recover(ir, 1u);
    EXPECT_NE(out.find("icmp ult i64 %af, 100"), std::string::npos) << out;
  }

  // 3. Dominating side-exit diamond recovers exact comparison for `noundef` inputs (and refuses
  //    without `noundef` because re-reading `undef` across a side exit is unsound), while a
  //    NON-dominating nested side-exit diamond must NOT leak its reachability invariant.
  {
    const char* dom_side_exit_ir = R"(
define i32 @dom_side_exit_diamond(i64 noundef %a, i64 noundef %b, i1 noundef %err) {
entry:
  %lt = icmp ult i64 %a, %b
  br i1 %lt, label %left, label %right
left:
  br i1 %err, label %bail, label %merge
right:
  br label %merge
merge:
  %p = phi i64 [ 11, %left ], [ 22, %right ]
  %d = sub i64 %p, 11
  %z = xor i64 %d, 0
  %cond = icmp eq i64 %z, 0
  br i1 %cond, label %yes, label %no
bail:
  ret i32 -1
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out = verify_recover(dom_side_exit_ir, 1u);
    EXPECT_NE(out.find("icmp ult i64 %a, %b"), std::string::npos) << out;

    const char* dom_side_exit_undef_ir = R"(
define i32 @dom_side_exit_diamond_undef(i64 %a, i64 %b, i1 %err) {
entry:
  %lt = icmp ult i64 %a, %b
  br i1 %lt, label %left, label %right
left:
  br i1 %err, label %bail, label %merge
right:
  br label %merge
merge:
  %p = phi i64 [ 11, %left ], [ 22, %right ]
  %d = sub i64 %p, 11
  %z = xor i64 %d, 0
  %cond = icmp eq i64 %z, 0
  br i1 %cond, label %yes, label %no
bail:
  ret i32 -1
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    auto m_se_undef = karyo::LiftedModule::from_ir(dom_side_exit_undef_ir, karyo::Arch::X86_64);
    ASSERT_NE(m_se_undef, nullptr);
    auto found_se_undef =
        karyo::SmtEngine::find_branch_comparisons(m_se_undef->module(), karyo::Arch::X86_64, nullptr, 500);
    for (const auto& fc : found_se_undef) {
      EXPECT_NE(fc.lhs->getName(), "a");
      EXPECT_NE(fc.rhs->getName(), "a");
    }

    const char* nested_side_exit_ir = R"(
define i32 @non_dom_nested_side_exit(i1 %outer, i1 %c, i1 %err) {
entry:
  br i1 %outer, label %sub_entry, label %other
sub_entry:
  br i1 %c, label %sub_left, label %sub_right
sub_left:
  br i1 %err, label %bail, label %sub_merge
sub_right:
  br label %sub_merge
sub_merge:
  %sp = phi i32 [ 1, %sub_left ], [ 2, %sub_right ]
  br label %outer_merge
other:
  br label %outer_merge
outer_merge:
  %op = phi i32 [ %sp, %sub_merge ], [ 3, %other ]
  %is3 = icmp eq i32 %op, 3
  %both = and i1 %c, %err
  %chk = and i1 %is3, %both
  br i1 %chk, label %yes, label %no
bail:
  ret i32 -1
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(nested_side_exit_ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    // At `%outer_merge`, `%chk = (%op == 3) && %c && %err` is true iff `!%outer && %c && %err`.
    // Leaking `%sub_merge`'s side-exit invariant `!(%c && %err)` globally would falsely fold `%chk` to false.
    EXPECT_TRUE(karyo::SmtEngine::find_opaque_predicates(mod->module(), karyo::Arch::X86_64).empty());
  }

  // 4. Acyclic diamond merge PHI nested inside an outer loop recovers cleanly (`%if <=u %n`).
  {
    const char* loop_diamond_ir = R"(
define i32 @diamond_inside_loop(i64 noundef %n) {
entry:
  br label %loop_hdr
loop_hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %if = freeze i64 %i
  %lt = icmp ult i64 %if, %n
  br i1 %lt, label %merge, label %rhs
rhs:
  %eq = icmp eq i64 %if, %n
  br label %merge
merge:
  %p = phi i1 [ true, %loop_hdr ], [ %eq, %rhs ]
  br i1 %p, label %latch, label %exit
latch:
  %next = add i64 %if, 1
  %cont = icmp ult i64 %next, 4
  br i1 %cont, label %loop_hdr, label %exit
exit:
  ret i32 0
}
)";
    std::string out = verify_recover(loop_diamond_ir, 1u);
    EXPECT_NE(out.find("icmp ule i64 %if, %n"), std::string::npos) << out;
  }

  // 5. Soundness & idempotence refusals: cyclic loop PHI, one-arm hoisted `add nsw` poison,
  //    one-arm non-`noundef` arg (with matched `noundef` control), undef correlation across both
  //    region and non-region (`SwitchInst`) merge PHIs, call-result undef split across diamond,
  //    dominating-guard undef re-read, UB in a diamond guard, `SwitchInst` in a diamond,
  //    same-operand / same-constant-operand `icmp` ping-pong, and two `freeze`s of opaque merge PHI.
  {
    const char* cyclic_phi_ir = R"(
define i32 @cyclic_loop_phi_refused(i32 noundef %a, i32 noundef %b) {
entry:
  %init = icmp ult i32 %a, %b
  br label %loop
loop:
  %lp = phi i1 [ %init, %entry ], [ %flip, %loop ]
  %flip = xor i1 %lp, true
  br i1 %lp, label %loop, label %exit
exit:
  ret i32 0
}
)";
    auto m_cyc = karyo::LiftedModule::from_ir(cyclic_phi_ir, karyo::Arch::X86_64);
    ASSERT_NE(m_cyc, nullptr);
    EXPECT_EQ(karyo::SmtEngine::find_branch_comparisons(m_cyc->module(), karyo::Arch::X86_64, nullptr, 500).size(), 0u);

    // Hoisted `add nsw` is poison when `%a == INT_MAX`, which takes `%entry -> %merge` without UB.
    const char* hoisted_nsw_one_arm_ir = R"(
define i32 @hoisted_nsw_one_arm(i32 noundef %a, i32 noundef %b) {
entry:
  %x = add nsw i32 %a, 1
  %at_max = icmp eq i32 %a, 2147483647
  br i1 %at_max, label %merge, label %rhs
rhs:
  %lt = icmp slt i32 %x, %b
  %eq = icmp eq i32 %x, %b
  %le = or i1 %lt, %eq
  br label %merge
merge:
  %p = phi i1 [ true, %entry ], [ %le, %rhs ]
  br i1 %p, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    auto m_nsw = karyo::LiftedModule::from_ir(hoisted_nsw_one_arm_ir, karyo::Arch::X86_64);
    ASSERT_NE(m_nsw, nullptr);
    EXPECT_EQ(karyo::SmtEngine::find_branch_comparisons(m_nsw->module(), karyo::Arch::X86_64, nullptr, 500).size(), 0u);

    // Non-`noundef` `%b` is ONLY evaluated on `%rhs`, NOT in `entry`'s dominating guard: evaluating
    // `%a <u %b` unconditionally at `%merge` introduces UB when `%b == poison` and `%a == -1`.
    // Adding `noundef` on `%a, %b` (control) recovers `icmp ult i64 %a, %b`.
    const char* one_arm_poison_arg_ir = R"(
define i32 @one_arm_poison_arg(i64 noundef %a, i64 %b) {
entry:
  %is_max = icmp eq i64 %a, -1
  br i1 %is_max, label %merge, label %rhs
rhs:
  %lt = icmp ult i64 %a, %b
  br label %merge
merge:
  %p = phi i1 [ false, %entry ], [ %lt, %rhs ]
  br i1 %p, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    auto m_arg = karyo::LiftedModule::from_ir(one_arm_poison_arg_ir, karyo::Arch::X86_64);
    ASSERT_NE(m_arg, nullptr);
    EXPECT_EQ(karyo::SmtEngine::find_branch_comparisons(m_arg->module(), karyo::Arch::X86_64, nullptr, 500).size(), 0u);

    std::string one_arm_clean_ir = one_arm_poison_arg_ir;
    one_arm_clean_ir.replace(one_arm_clean_ir.find("i64 %b"), 6, "i64 noundef %b");
    std::string out_one_arm = verify_recover(one_arm_clean_ir.c_str(), 1u);
    EXPECT_NE(out_one_arm.find("icmp ult i64 %a, %b"), std::string::npos) << out_one_arm;

    // Duplicate possible `undef` across BOTH region merge PHI and non-region (`SwitchInst`) merge
    // PHI: `%p = %x + %y` on every arm; without `noundef %x`, `(%p, %x)` MUST be refused (only
    // `icmp eq i32 %y, 0` is emitted); with `noundef %x`, `(%p, %x)` is valid and reaches fixpoint.
    const char* phi_undef_dup_ir = R"(
define i32 @phi_undef_duplicate(i1 noundef %flag, i32 %x, i32 noundef %y) {
entry:
  br i1 %flag, label %left, label %right
left:
  %l = add i32 %x, %y
  br label %merge
right:
  %r = add i32 %x, %y
  br label %merge
merge:
  %p = phi i32 [ %l, %left ], [ %r, %right ]
  %d = sub i32 %p, %x
  %m = and i32 %d, 0
  %z = or i32 %m, %y
  %cond = icmp eq i32 %z, 0
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out_udup = verify_recover(phi_undef_dup_ir, 1u);
    EXPECT_NE(out_udup.find("icmp eq i32 %y, 0"), std::string::npos) << out_udup;
    EXPECT_EQ(out_udup.find("icmp eq i32 %p, %x"), std::string::npos) << out_udup;

    const char* switch_phi_undef_dup_ir = R"(
define i32 @switch_phi_undef_dup(i32 noundef %sel, i32 %x, i32 noundef %y) {
entry:
  switch i32 %sel, label %dflt [
    i32 0, label %c0
    i32 1, label %c1
  ]
c0:
  %v0 = add i32 %x, %y
  br label %merge
c1:
  %v1 = add i32 %x, %y
  br label %merge
dflt:
  %v2 = add i32 %x, %y
  br label %merge
merge:
  %p = phi i32 [ %v0, %c0 ], [ %v1, %c1 ], [ %v2, %dflt ]
  %d = sub i32 %p, %x
  %m = and i32 %d, 0
  %z = or i32 %m, %y
  %cond = icmp eq i32 %z, 0
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out_sw_udup = verify_recover(switch_phi_undef_dup_ir, 1u);
    EXPECT_NE(out_sw_udup.find("icmp eq i32 %y, 0"), std::string::npos) << out_sw_udup;
    EXPECT_EQ(out_sw_udup.find("icmp eq i32 %p, %x"), std::string::npos) << out_sw_udup;

    // External call (possibly returning `undef`) branched on at `entry`: re-reading `%a` at `merge`
    // would desynchronize `%p` (returned by `yes`/`no`) from the branch direction.
    const char* call_undef_split_ir = R"(
declare i64 @ext_maybe_undef()
define i32 @call_undef_split(i64 noundef %b) {
entry:
  %a = call i64 @ext_maybe_undef()
  %lt = icmp ult i64 %a, %b
  br i1 %lt, label %left, label %right
left:
  br label %merge
right:
  br label %merge
merge:
  %p = phi i32 [ 11, %left ], [ 22, %right ]
  %d = sub i32 %p, 11
  %z = xor i32 %d, 0
  %c = icmp eq i32 %z, 0
  br i1 %c, label %yes, label %no
yes:
  ret i32 %p
no:
  %r = add i32 %p, 100
  ret i32 %r
}
)";
    auto m_call_split = karyo::LiftedModule::from_ir(call_undef_split_ir, karyo::Arch::X86_64);
    ASSERT_NE(m_call_split, nullptr);
    auto found_cs =
        karyo::SmtEngine::find_branch_comparisons(m_call_split->module(), karyo::Arch::X86_64, nullptr, 500);
    for (const auto& fc : found_cs) {
      EXPECT_NE(fc.lhs->getName(), "a");
      EXPECT_NE(fc.rhs->getName(), "a");
    }

    // Dominating-guard re-read of non-`noundef` `%a` must NOT use `%a == 5` to emit `icmp eq %a, %b`
    // (must fall back to `icmp eq i64 %b, 5`, while marking `%a` `noundef` permits `icmp eq %a, %b`).
    const char* dom_guard_relies_ir = R"(
define i32 @dom_guard_undef_reread(i64 %a, i64 noundef %b) {
entry:
  %g = icmp eq i64 %a, 5
  br i1 %g, label %guarded, label %bail
guarded:
  %d = sub i64 %a, %b
  %m = and i64 %d, 0
  %s = sub i64 %b, 5
  %o = or i64 %m, %s
  %c = icmp eq i64 %o, 0
  br i1 %c, label %yes, label %no
bail:
  ret i32 -1
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out_dg_undef = verify_recover(dom_guard_relies_ir, 1u);
    EXPECT_NE(out_dg_undef.find("icmp eq i64 %b, 5"), std::string::npos) << out_dg_undef;
    EXPECT_EQ(out_dg_undef.find("icmp eq i64 %a, %b"), std::string::npos) << out_dg_undef;

    std::string dom_guard_noundef_ir = dom_guard_relies_ir;
    dom_guard_noundef_ir.replace(dom_guard_noundef_ir.find("i64 %a"), 6, "i64 noundef %a");
    std::string out_dg_ok = verify_recover(dom_guard_noundef_ir.c_str(), 1u);
    EXPECT_NE(out_dg_ok.find("icmp eq i64 %a, %b"), std::string::npos) << out_dg_ok;

    // Idempotence / ping-pong refusals: `icmp eq %y, 0` (must NOT oscillate with `ule %y, 0` or
    // `ult %y, 1`), `icmp eq %x, %y` under `%x >=u %y`, and `icmp eq %op, 3` on a `{1, 2, 3}` PHI.
    const char* pingpong_ir = R"(
define i32 @pingpong_zero(i32 %a, i32 %b, i32 %c) {
entry:
  %x = add i32 %a, %b
  %y = xor i32 %x, %c
  %cond = icmp eq i32 %y, 0
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}

define i32 @pingpong_dom_ge(i32 noundef %a, i32 noundef %b, i32 noundef %c) {
entry:
  %x = add i32 %a, %c
  %y = add i32 %b, %c
  %ge = icmp uge i32 %x, %y
  br i1 %ge, label %guarded, label %no
guarded:
  %cond = icmp eq i32 %x, %y
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}

define i32 @pingpong_finite_phi(i32 noundef %x, i1 noundef %c2) {
entry:
  %c1 = icmp eq i32 %x, 0
  br i1 %c1, label %left, label %mid
mid:
  br i1 %c2, label %m1, label %m2
left:
  br label %merge
m1:
  br label %merge
m2:
  br label %merge
merge:
  %op = phi i32 [ 1, %left ], [ 2, %m1 ], [ 3, %m2 ]
  %cond = icmp eq i32 %op, 3
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}

define i32 @narrow_pingpong(i32 %a, i32 %b) {
entry:
  %x = xor i32 %a, %b
  %y = and i32 %x, 255
  %cond = icmp eq i32 %y, 0
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    auto m_pp = karyo::LiftedModule::from_ir(pingpong_ir, karyo::Arch::X86_64);
    ASSERT_NE(m_pp, nullptr);
    EXPECT_EQ(karyo::passes::recover_branch_comparisons(m_pp->module(), karyo::Arch::X86_64, nullptr, 500), 0u)
        << m_pp->to_ir_string();

    // `FreezeInst` soundness regressions: frozen guard vs unfrozen use (diamond & dominating guard),
    // distinct freezes across diamond, and two distinct freezes of the same arg in one block.
    const char* freeze_diamond_unfrozen_ir = R"(
define i32 @freeze_diamond_guard_vs_unfrozen_use(i64 %a, i64 noundef %b) {
entry:
  %f = freeze i64 %a
  %lt = icmp ult i64 %f, %b
  br i1 %lt, label %left, label %right
left:
  br label %merge
right:
  br label %merge
merge:
  %p = phi i32 [ 11, %left ], [ 22, %right ]
  %k = sub i64 %a, %b
  %k0 = and i64 %k, 0
  %k1 = trunc i64 %k0 to i32
  %d = sub i32 %p, 11
  %z = or i32 %k1, %d
  %c = icmp eq i32 %z, 0
  br i1 %c, label %yes, label %no
yes:
  ret i32 %p
no:
  %r = add i32 %p, 100
  ret i32 %r
}
)";
    auto m_fdu = karyo::LiftedModule::from_ir(freeze_diamond_unfrozen_ir, karyo::Arch::X86_64);
    ASSERT_NE(m_fdu, nullptr);
    for (const auto& fc :
         karyo::SmtEngine::find_branch_comparisons(m_fdu->module(), karyo::Arch::X86_64, nullptr, 500)) {
      EXPECT_NE(fc.lhs->getName(), "a");
      EXPECT_NE(fc.rhs->getName(), "a");
    }

    const char* freeze_dom_unfrozen_ir = R"(
define i32 @freeze_in_dom_guard_vs_unfrozen_use(i64 %a, i64 noundef %b) {
entry:
  %f = freeze i64 %a
  %g = icmp eq i64 %f, 5
  br i1 %g, label %guarded, label %bail
guarded:
  %d = sub i64 %a, %b
  %m = and i64 %d, 0
  %s = sub i64 %b, 5
  %o = or i64 %m, %s
  %c = icmp eq i64 %o, 0
  br i1 %c, label %yes, label %no
bail:
  ret i32 -1
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out_fdom = verify_recover(freeze_dom_unfrozen_ir, 1u);
    EXPECT_NE(out_fdom.find("icmp eq i64 %b, 5"), std::string::npos) << out_fdom;
    EXPECT_EQ(out_fdom.find("icmp eq i64 %a, %b"), std::string::npos) << out_fdom;

    const char* two_freezes_arg_ir = R"(
define i32 @two_freezes_of_arg(i64 %a, i64 noundef %y) {
entry:
  %f1 = freeze i64 %a
  %f2 = freeze i64 %a
  %f1y = add i64 %f1, %y
  %d = sub i64 %f1y, %f2
  %m = and i64 %d, 0
  %z = or i64 %m, %y
  %c = icmp eq i64 %z, 0
  br i1 %c, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out_2fr = verify_recover(two_freezes_arg_ir, 1u);
    EXPECT_NE(out_2fr.find("icmp eq i64 %y, 0"), std::string::npos) << out_2fr;
    EXPECT_EQ(out_2fr.find("icmp eq i64 %f1y, %f2"), std::string::npos) << out_2fr;

    const char* two_freezes_diamond_ir = R"(
define i32 @two_distinct_freezes_across_diamond(i64 %a, i64 noundef %b) {
entry:
  %f1 = freeze i64 %a
  %f2 = freeze i64 %a
  %lt = icmp ult i64 %f1, %b
  br i1 %lt, label %left, label %right
left:
  br label %merge
right:
  br label %merge
merge:
  %p = phi i32 [ 11, %left ], [ 22, %right ]
  %k = sub i64 %f2, %b
  %k0 = and i64 %k, 0
  %k1 = trunc i64 %k0 to i32
  %d = sub i32 %p, 11
  %z = or i32 %k1, %d
  %c = icmp eq i32 %z, 0
  br i1 %c, label %yes, label %no
yes:
  ret i32 %p
no:
  %r = add i32 %p, 100
  ret i32 %r
}
)";
    auto m_2fd = karyo::LiftedModule::from_ir(two_freezes_diamond_ir, karyo::Arch::X86_64);
    ASSERT_NE(m_2fd, nullptr);
    for (const auto& fc :
         karyo::SmtEngine::find_branch_comparisons(m_2fd->module(), karyo::Arch::X86_64, nullptr, 500)) {
      EXPECT_NE(fc.lhs->getName(), "f2");
      EXPECT_NE(fc.rhs->getName(), "f2");
    }

    // Reachable `add nsw` UB in diamond guard must fail closed.
    const char* guard_ub_ir = R"(
define i32 @diamond_guard_ub(i32 noundef %a, i32 noundef %b) {
entry:
  %inc = add nsw i32 %a, 1
  %c1 = icmp ult i32 %inc, %b
  br i1 %c1, label %merge, label %rhs
rhs:
  %c2 = icmp eq i32 %inc, %b
  br label %merge
merge:
  %p = phi i1 [ true, %entry ], [ %c2, %rhs ]
  br i1 %p, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    auto m_gub = karyo::LiftedModule::from_ir(guard_ub_ir, karyo::Arch::X86_64);
    ASSERT_NE(m_gub, nullptr);
    EXPECT_EQ(karyo::SmtEngine::find_branch_comparisons(m_gub->module(), karyo::Arch::X86_64, nullptr, 500).size(), 0u);

    // `SwitchInst` inside the diamond must fail closed.
    const char* switch_diamond_ir = R"(
define i32 @switch_inside_diamond(i32 noundef %a) {
entry:
  switch i32 %a, label %dflt [
    i32 0, label %c0
    i32 1, label %c1
  ]
c0:
  br label %merge
c1:
  br label %merge
dflt:
  br label %merge
merge:
  %p = phi i1 [ true, %c0 ], [ true, %c1 ], [ false, %dflt ]
  br i1 %p, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    auto m_sw = karyo::LiftedModule::from_ir(switch_diamond_ir, karyo::Arch::X86_64);
    ASSERT_NE(m_sw, nullptr);
    EXPECT_EQ(karyo::SmtEngine::find_branch_comparisons(m_sw->module(), karyo::Arch::X86_64, nullptr, 500).size(), 0u);

    // Two independent `freeze`s of an acyclic merge PHI with an opaque `load` arm must NOT equate.
    const char* freeze_phi_load_ir = R"(
define void @two_freezes_of_opaque_merge_phi(i1 %c, ptr addrspace(1) %ptr) {
entry:
  br i1 %c, label %left, label %right
left:
  %ld = load i32, ptr addrspace(1) %ptr, align 4
  br label %merge
right:
  br label %merge
merge:
  %p = phi i32 [ %ld, %left ], [ 0, %right ]
  %f1 = freeze i32 %p
  %f2 = freeze i32 %p
  %eq = icmp eq i32 %f1, %f2
  br i1 %eq, label %yes, label %no
yes:
  ret void
no:
  ret void
}
)";
    auto m_fl = karyo::LiftedModule::from_ir(freeze_phi_load_ir, karyo::Arch::X86_64);
    ASSERT_NE(m_fl, nullptr);
    EXPECT_TRUE(karyo::SmtEngine::find_opaque_predicates(m_fl->module(), karyo::Arch::X86_64).empty());
  }
}

TEST(Phase3SmtTest, ParallelConcretePreFilterOpaquePredAndBranchCmpSoundness) {
  // 1. 8-branch function exercising multi-threaded `find_opaque_predicates` (>= 4 branches),
  //    guarded concrete pre-filtering (`reach && !ub`), tight path-guarded opaque predicates,
  //    path-guarded UB refusal, and deterministic result ordering across repeated runs.
  {
    const char* ir = R"(
define i32 @multi_branch_opaque(i32 noundef %x, i32 noundef %y, i32 noundef %z) {
entry:
  %g0 = icmp eq i32 %x, 324478056
  br i1 %g0, label %tight_true, label %check_b1

tight_true:
  %tx = xor i32 %x, 324478056
  %op_tight = icmp eq i32 %tx, 0
  br i1 %op_tight, label %ret_1, label %ret_2

check_b1:
  %g1 = icmp eq i32 %y, 0
  br i1 %g1, label %ub_guarded, label %check_b2

ub_guarded:
  %div0 = udiv i32 %x, %y
  %ub_cmp = icmp eq i32 %div0, 0
  br i1 %ub_cmp, label %ret_1, label %ret_2

check_b2:
  %xp1 = add i32 %x, 1
  %prod = mul i32 %x, %xp1
  %par = and i32 %prod, 1
  %op_even = icmp eq i32 %par, 0
  br i1 %op_even, label %check_b3, label %ret_2

check_b3:
  %low1 = and i32 %z, 1
  %op_false = icmp eq i32 %low1, 2
  br i1 %op_false, label %ret_2, label %check_b4

check_b4:
  %real0 = icmp ult i32 %x, %z
  br i1 %real0, label %check_b5, label %ret_1

check_b5:
  %real1 = icmp ne i32 %y, %z
  br i1 %real1, label %ret_1, label %ret_2

ret_1:
  ret i32 1
ret_2:
  ret i32 2
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    auto d1 = karyo::SmtEngine::find_opaque_predicates(mod->module(), karyo::Arch::X86_64, nullptr, 1500);
    auto d2 = karyo::SmtEngine::find_opaque_predicates(mod->module(), karyo::Arch::X86_64, nullptr, 1500);
    ASSERT_EQ(d1.size(), 3u);
    ASSERT_EQ(d2.size(), d1.size());
    for (size_t i = 0; i < d1.size(); ++i) {
      EXPECT_EQ(d1[i].branch, d2[i].branch);
      EXPECT_EQ(d1[i].always_true, d2[i].always_true);
    }
    EXPECT_EQ(d1[0].branch->getParent()->getName(), "tight_true");
    EXPECT_TRUE(d1[0].always_true);
    EXPECT_EQ(d1[1].branch->getParent()->getName(), "check_b2");
    EXPECT_TRUE(d1[1].always_true);
    EXPECT_EQ(d1[2].branch->getParent()->getName(), "check_b3");
    EXPECT_FALSE(d1[2].always_true);
  }

  // 2. 6-branch obfuscated comparison function exercising multi-threaded `find_branch_comparisons`,
  //    guarded concrete witness pre-filtering, threshold discovery (`ConstantInt::get` materialized
  //    on the main thread), and deterministic ordering across repeated runs.
  {
    const char* ir = R"(
define i32 @multi_branch_cmp(i32 noundef %a, i32 noundef %b, i32 noundef %c) {
entry:
  %d0 = sub i32 %a, %b
  %o0 = or i32 %d0, 0
  %z0 = xor i32 %o0, 0
  %k0 = icmp eq i32 %z0, 0
  br i1 %k0, label %b1, label %b2

b1:
  %x1 = xor i32 %a, 42
  %y1 = add i32 %x1, 0
  %k1 = icmp eq i32 %y1, 0
  br i1 %k1, label %b2, label %b3

b2:
  %s2 = sub i32 %b, %c
  %m2 = and i32 %s2, -1
  %n2 = xor i32 %m2, 0
  %k2 = icmp ne i32 %n2, 0
  br i1 %k2, label %b3, label %b4

b3:
  %u3 = lshr i32 %a, 3
  %v3 = add i32 %u3, 0
  %k3 = icmp eq i32 %v3, 0
  br i1 %k3, label %b4, label %b5

b4:
  %u4 = lshr i32 %b, 4
  %v4 = or i32 %u4, 0
  %k4 = icmp ne i32 %v4, 0
  br i1 %k4, label %b5, label %ret0

b5:
  %d5 = xor i32 %c, 77
  %m5 = and i32 %d5, -1
  %k5 = icmp ne i32 %m5, 0
  br i1 %k5, label %ret1, label %ret0

ret0:
  ret i32 0
ret1:
  ret i32 1
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    auto c1 = karyo::SmtEngine::find_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 1500);
    auto c2 = karyo::SmtEngine::find_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 1500);
    ASSERT_GE(c1.size(), 5u);
    ASSERT_EQ(c2.size(), c1.size());
    for (size_t i = 0; i < c1.size(); ++i) {
      EXPECT_EQ(c1[i].branch, c2[i].branch);
      EXPECT_EQ(c1[i].predicate, c2[i].predicate);
      EXPECT_EQ(c1[i].lhs, c2[i].lhs);
      EXPECT_EQ(c1[i].rhs, c2[i].rhs);
      EXPECT_EQ(c1[i].bits, c2[i].bits);
    }

    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    EXPECT_GE(karyo::passes::recover_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 1500), 5u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *mod);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }
}

TEST(Phase3SmtTest, VerifyEquivRejectsReachableIndirectJumpAndPreservesEnumeration) {
  auto make_mod = [](const char* ir) {
    auto m = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(m, nullptr) << ir;
    return m;
  };
  karyo::EquivOptions no_fuzz;
  no_fuzz.fuzz_rounds = 0;

  // 1. One-sided reachable `@karyo.jump_indirect` with placeholder `ret 0` vs `ret 0` -> Unknown.
  {
    auto mod_ind = make_mod(R"(
declare void @karyo.jump_indirect(i64, i64)

define i32 @f(i64 %t) {
entry:
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  ret i32 0
}
)");
    auto mod_ret0 = make_mod(R"(
define i32 @f(i64 %t) {
entry:
  ret i32 0
}
)");
    auto r_def = karyo::SmtEngine::verify_equiv(*mod_ind, *mod_ret0);
    EXPECT_FALSE(r_def.equivalent) << r_def.reason;
    EXPECT_EQ(r_def.status, karyo::EquivStatus::Unknown) << r_def.reason;

    auto r_smt = karyo::SmtEngine::verify_equiv(*mod_ind, *mod_ret0, no_fuzz);
    EXPECT_FALSE(r_smt.equivalent) << r_smt.reason;
    EXPECT_EQ(r_smt.status, karyo::EquivStatus::Unknown) << r_smt.reason;

    // 2. Two-sided reachable `@karyo.jump_indirect` with diverging targets -> Unknown.
    auto mod_ind2 = make_mod(R"(
declare void @karyo.jump_indirect(i64, i64)

define i32 @f(i64 %t) {
entry:
  %t2 = add i64 %t, 16
  call void @karyo.jump_indirect(i64 %t2, i64 5368713232)
  ret i32 0
}
)");
    auto r2_def = karyo::SmtEngine::verify_equiv(*mod_ind, *mod_ind2);
    EXPECT_FALSE(r2_def.equivalent) << r2_def.reason;
    EXPECT_EQ(r2_def.status, karyo::EquivStatus::Unknown) << r2_def.reason;

    auto r2_smt = karyo::SmtEngine::verify_equiv(*mod_ind, *mod_ind2, no_fuzz);
    EXPECT_FALSE(r2_smt.equivalent) << r2_smt.reason;
    EXPECT_EQ(r2_smt.status, karyo::EquivStatus::Unknown) << r2_smt.reason;
  }

  // 3. Rare-branch reachable `@karyo.jump_indirect` (missed by random fuzzing) -> Unknown.
  {
    auto mod_rare = make_mod(R"(
declare void @karyo.jump_indirect(i64, i64)

define i32 @f(i64 %x, i64 %t) {
entry:
  %hit = icmp eq i64 %x, -2401053088876216320
  br i1 %hit, label %ind, label %done
ind:
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  ret i32 0
done:
  ret i32 0
}
)");
    auto mod_ret0 = make_mod(R"(
define i32 @f(i64 %x, i64 %t) {
entry:
  ret i32 0
}
)");
    auto r_def = karyo::SmtEngine::verify_equiv(*mod_rare, *mod_ret0);
    EXPECT_FALSE(r_def.equivalent) << r_def.reason;
    EXPECT_EQ(r_def.status, karyo::EquivStatus::Unknown) << r_def.reason;

    auto r_smt = karyo::SmtEngine::verify_equiv(*mod_rare, *mod_ret0, no_fuzz);
    EXPECT_FALSE(r_smt.equivalent) << r_smt.reason;
    EXPECT_EQ(r_smt.status, karyo::EquivStatus::Unknown) << r_smt.reason;
  }

  // 4. Unreachable `@karyo.jump_indirect` under unsatisfiable branch still proves Proven.
  {
    auto mod_dead = make_mod(R"(
declare void @karyo.jump_indirect(i64, i64)

define i32 @f(i64 %x, i64 %t) {
entry:
  %dead = icmp ne i64 %x, %x
  br i1 %dead, label %ind, label %done
ind:
  call void @karyo.jump_indirect(i64 %t, i64 5368713232)
  ret i32 0
done:
  ret i32 0
}
)");
    auto mod_ret0 = make_mod(R"(
define i32 @f(i64 %x, i64 %t) {
entry:
  ret i32 0
}
)");
    auto r_def = karyo::SmtEngine::verify_equiv(*mod_dead, *mod_ret0);
    EXPECT_TRUE(r_def.equivalent) << r_def.reason;
    EXPECT_EQ(r_def.status, karyo::EquivStatus::Proven) << r_def.reason;

    auto r_smt = karyo::SmtEngine::verify_equiv(*mod_dead, *mod_ret0, no_fuzz);
    EXPECT_TRUE(r_smt.equivalent) << r_smt.reason;
    EXPECT_EQ(r_smt.status, karyo::EquivStatus::Proven) << r_smt.reason;
  }

  // 5. `enumerate_indirect_targets` through `SmtTranslator` (stack store-load + trailing `unreachable`)
  //    terminates the block at `@karyo.jump_indirect` without triggering UB and enumerates all targets.
  {
    auto mod_enum = make_mod(R"(
declare void @karyo.jump_indirect(i64, i64)

define void @f(i1 %c) {
bb_140001000:
  %slot = alloca i64, align 8
  %t = select i1 %c, i64 5368713264, i64 5368713280
  store i64 %t, ptr %slot, align 8
  %loaded = load i64, ptr %slot, align 8
  call void @karyo.jump_indirect(i64 %loaded, i64 5368713232)
  unreachable
}
)");
    auto sets = karyo::SmtEngine::enumerate_indirect_targets(*mod_enum);
    ASSERT_EQ(sets.size(), 1u);
    EXPECT_TRUE(sets[0].complete);
    EXPECT_EQ(sets[0].targets, (std::vector<karyo::VA>{0x140001030ULL, 0x140001040ULL}));
  }
}

TEST(Phase3SmtTest, VerifyEquivAllocatesDistinctSlotsForNonEntryAndLoopAllocas) {
  auto make_mod = [](const char* ir) {
    auto m = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(m, nullptr) << ir;
    return m;
  };
  karyo::EquivOptions no_fuzz;
  no_fuzz.fuzz_rounds = 0;

  // 1. Loop `alloca` storing iteration index (0 then 1) and reading prior iteration's slot:
  //    must NOT alias across iterations (must refute `ret 1` and prove `ret 0`).
  {
    auto mod_loop = make_mod(R"(
define i32 @f() {
entry:
  %init = alloca i32, align 4
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %cont ]
  %prev = phi ptr [ %init, %entry ], [ %cur, %cont ]
  %cur = alloca i32, align 4
  store i32 %i, ptr %cur, align 4
  %done_c = icmp eq i32 %i, 1
  br i1 %done_c, label %done, label %cont
cont:
  %inc = add i32 %i, 1
  br label %loop
done:
  %v = load i32, ptr %prev, align 4
  ret i32 %v
}
)");
    auto mod_one = make_mod(R"(
define i32 @f() {
entry:
  ret i32 1
}
)");
    auto mod_zero = make_mod(R"(
define i32 @f() {
entry:
  ret i32 0
}
)");
    auto r1_def = karyo::SmtEngine::verify_equiv(*mod_loop, *mod_one);
    EXPECT_FALSE(r1_def.equivalent) << r1_def.reason;
    EXPECT_EQ(r1_def.status, karyo::EquivStatus::CounterexampleFound) << r1_def.reason;

    auto r1_smt = karyo::SmtEngine::verify_equiv(*mod_loop, *mod_one, no_fuzz);
    EXPECT_FALSE(r1_smt.equivalent) << r1_smt.reason;
    EXPECT_EQ(r1_smt.status, karyo::EquivStatus::CounterexampleFound) << r1_smt.reason;

    auto r0_def = karyo::SmtEngine::verify_equiv(*mod_loop, *mod_zero);
    EXPECT_TRUE(r0_def.equivalent) << r0_def.reason;
    EXPECT_EQ(r0_def.status, karyo::EquivStatus::Proven) << r0_def.reason;

    auto r0_smt = karyo::SmtEngine::verify_equiv(*mod_loop, *mod_zero, no_fuzz);
    EXPECT_TRUE(r0_smt.equivalent) << r0_smt.reason;
    EXPECT_EQ(r0_smt.status, karyo::EquivStatus::Proven) << r0_smt.reason;
  }

  // 2. Loop `alloca` pointer distinctness (`icmp ne ptr %prev, %cur` is always true, never false).
  {
    auto mod_neq = make_mod(R"(
define i1 @f() {
entry:
  %init = alloca i32, align 4
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %cont ]
  %prev = phi ptr [ %init, %entry ], [ %cur, %cont ]
  %cur = alloca i32, align 4
  %done_c = icmp eq i32 %i, 1
  br i1 %done_c, label %done, label %cont
cont:
  %inc = add i32 %i, 1
  br label %loop
done:
  %neq = icmp ne ptr %prev, %cur
  ret i1 %neq
}
)");
    auto mod_false = make_mod("define i1 @f() {\nentry:\n  ret i1 false\n}\n");
    auto mod_true = make_mod("define i1 @f() {\nentry:\n  ret i1 true\n}\n");

    auto rf_def = karyo::SmtEngine::verify_equiv(*mod_neq, *mod_false);
    EXPECT_FALSE(rf_def.equivalent) << rf_def.reason;
    EXPECT_EQ(rf_def.status, karyo::EquivStatus::CounterexampleFound) << rf_def.reason;

    auto rf_smt = karyo::SmtEngine::verify_equiv(*mod_neq, *mod_false, no_fuzz);
    EXPECT_FALSE(rf_smt.equivalent) << rf_smt.reason;
    EXPECT_EQ(rf_smt.status, karyo::EquivStatus::CounterexampleFound) << rf_smt.reason;

    auto rt_def = karyo::SmtEngine::verify_equiv(*mod_neq, *mod_true);
    EXPECT_TRUE(rt_def.equivalent) << rt_def.reason;
    EXPECT_EQ(rt_def.status, karyo::EquivStatus::Proven) << rt_def.reason;

    auto rt_smt = karyo::SmtEngine::verify_equiv(*mod_neq, *mod_true, no_fuzz);
    EXPECT_TRUE(rt_smt.equivalent) << rt_smt.reason;
    EXPECT_EQ(rt_smt.status, karyo::EquivStatus::Proven) << rt_smt.reason;
  }

  // 3. Non-entry dynamic array `alloca` fails closed with Unknown.
  {
    auto mod_dyn = make_mod(R"(
define i32 @f(i64 %n) {
entry:
  br label %dyn
dyn:
  %buf = alloca i8, i64 %n, align 1
  ret i32 0
}
)");
    auto mod_zero = make_mod(R"(
define i32 @f(i64 %n) {
entry:
  ret i32 0
}
)");
    auto rd_def = karyo::SmtEngine::verify_equiv(*mod_dyn, *mod_zero);
    EXPECT_FALSE(rd_def.equivalent) << rd_def.reason;
    EXPECT_EQ(rd_def.status, karyo::EquivStatus::Unknown) << rd_def.reason;

    auto rd_smt = karyo::SmtEngine::verify_equiv(*mod_dyn, *mod_zero, no_fuzz);
    EXPECT_FALSE(rd_smt.equivalent) << rd_smt.reason;
    EXPECT_EQ(rd_smt.status, karyo::EquivStatus::Unknown) << rd_smt.reason;
  }

  // 4. Single-execution non-entry `alloca` with caller `addrspace(0)` pointer argument:
  //    dynamic slot stays disjoint from caller memory and proves Proven.
  {
    auto mod_nonentry = make_mod(R"(
define i32 @f(ptr %p, i1 %c) {
entry:
  br i1 %c, label %then, label %done
then:
  %tmp = alloca i32, align 4
  store i32 77, ptr %tmp, align 4
  br label %done
done:
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
)");
    auto mod_clean = make_mod(R"(
define i32 @f(ptr %p, i1 %c) {
entry:
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
)");
    auto rc_def = karyo::SmtEngine::verify_equiv(*mod_nonentry, *mod_clean);
    EXPECT_TRUE(rc_def.equivalent) << rc_def.reason;
    EXPECT_EQ(rc_def.status, karyo::EquivStatus::Proven) << rc_def.reason;

    auto rc_smt = karyo::SmtEngine::verify_equiv(*mod_nonentry, *mod_clean, no_fuzz);
    EXPECT_TRUE(rc_smt.equivalent) << rc_smt.reason;
    EXPECT_EQ(rc_smt.status, karyo::EquivStatus::Proven) << rc_smt.reason;
  }
}

TEST(Phase3SmtTest, ProvePureReturnConstantRejectsMultiUseUnfrozenUndef) {
  auto prove = [](const char* ir, uint64_t candidate) -> bool {
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(mod, nullptr) << ir;
    if (!mod) return false;
    const llvm::Function* fn = mod->module().getFunction("f");
    EXPECT_NE(fn, nullptr);
    if (!fn) return false;
    return karyo::SmtEngine::prove_pure_return_constant(mod->module(), *fn, candidate, {}, /*timeout_ms=*/500);
  };

  // 1. Direct repeated use of unfrozen `undef`-derived SSA value must NOT prove 0.
  EXPECT_FALSE(prove(R"(
define i64 @f(i64 %x) {
entry:
  %a = xor i64 %x, undef
  %b = xor i64 %a, %a
  ret i64 %b
}
)",
                     0));

  // 2. Transitive unfrozen `undef` taint read twice must NOT prove 0.
  EXPECT_FALSE(prove(R"(
define i64 @f(i64 %x) {
entry:
  %a = xor i64 %x, undef
  %b = add i64 %a, 7
  %c = sub i64 %b, %b
  ret i64 %c
}
)",
                     0));

  // 3. Two distinct freezes of the same unfrozen `undef`-derived value must NOT prove 0.
  EXPECT_FALSE(prove(R"(
define i64 @f(i64 %x) {
entry:
  %a = xor i64 %x, undef
  %f1 = freeze i64 %a
  %f2 = freeze i64 %a
  %b = xor i64 %f1, %f2
  ret i64 %b
}
)",
                     0));

  // 4. Positive control: single `freeze` reused twice IS always 0.
  EXPECT_TRUE(prove(R"(
define i64 @f(i64 %x) {
entry:
  %a = xor i64 %x, undef
  %f = freeze i64 %a
  %b = xor i64 %f, %f
  ret i64 %b
}
)",
                    0));

  // 5. Positive control: single use of `undef`-derived value masked by 0 IS always 0.
  EXPECT_TRUE(prove(R"(
define i64 @f(i64 %x) {
entry:
  %a = xor i64 %x, undef
  %b = and i64 %a, 0
  ret i64 %b
}
)",
                    0));
}

TEST(Phase3SmtTest, VerifyEquivFlagsUndefConditionAndPointerAsUB) {
  auto make_mod = [](const char* ir) {
    auto m = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(m, nullptr) << ir;
    return m;
  };
  karyo::EquivOptions no_fuzz;
  no_fuzz.fuzz_rounds = 0;

  auto mod_zero64 = make_mod("define i64 @f(i1 %c) {\nentry:\n  ret i64 0\n}\n");
  auto mod_zero32 = make_mod("define i32 @f() {\nentry:\n  ret i32 0\n}\n");

  // 1. `br i1 undef` with identical arm returns is immediate UB -> Unknown (not Proven).
  {
    auto mod_br = make_mod(R"(
define i64 @f(i1 %c) {
entry:
  br i1 undef, label %a, label %b
a:
  ret i64 0
b:
  ret i64 0
}
)");
    auto r_def = karyo::SmtEngine::verify_equiv(*mod_br, *mod_zero64);
    EXPECT_FALSE(r_def.equivalent) << r_def.reason;
    EXPECT_EQ(r_def.status, karyo::EquivStatus::Unknown) << r_def.reason;

    auto r_smt = karyo::SmtEngine::verify_equiv(*mod_br, *mod_zero64, no_fuzz);
    EXPECT_FALSE(r_smt.equivalent) << r_smt.reason;
    EXPECT_EQ(r_smt.status, karyo::EquivStatus::Unknown) << r_smt.reason;
  }

  // 2. `br` on unfrozen `undef`-derived SSA value -> Unknown.
  {
    auto mod_br_derived = make_mod(R"(
define i64 @f(i1 %c) {
entry:
  %u = xor i1 %c, undef
  br i1 %u, label %a, label %b
a:
  ret i64 0
b:
  ret i64 0
}
)");
    auto r_def = karyo::SmtEngine::verify_equiv(*mod_br_derived, *mod_zero64);
    EXPECT_FALSE(r_def.equivalent) << r_def.reason;
    EXPECT_EQ(r_def.status, karyo::EquivStatus::Unknown) << r_def.reason;

    auto r_smt = karyo::SmtEngine::verify_equiv(*mod_br_derived, *mod_zero64, no_fuzz);
    EXPECT_FALSE(r_smt.equivalent) << r_smt.reason;
    EXPECT_EQ(r_smt.status, karyo::EquivStatus::Unknown) << r_smt.reason;
  }

  // 3. `switch i32 undef` with identical arm returns is immediate UB -> Unknown.
  {
    auto mod_sw = make_mod(R"(
define i64 @f(i1 %c) {
entry:
  switch i32 undef, label %dflt [
    i32 0, label %c0
    i32 1, label %c1
  ]
c0:
  ret i64 0
c1:
  ret i64 0
dflt:
  ret i64 0
}
)");
    auto r_def = karyo::SmtEngine::verify_equiv(*mod_sw, *mod_zero64);
    EXPECT_FALSE(r_def.equivalent) << r_def.reason;
    EXPECT_EQ(r_def.status, karyo::EquivStatus::Unknown) << r_def.reason;

    auto r_smt = karyo::SmtEngine::verify_equiv(*mod_sw, *mod_zero64, no_fuzz);
    EXPECT_FALSE(r_smt.equivalent) << r_smt.reason;
    EXPECT_EQ(r_smt.status, karyo::EquivStatus::Unknown) << r_smt.reason;
  }

  // 4. Positive controls: `br` / `switch` on `freeze` of `undef` with identical arm returns -> Proven.
  {
    auto mod_br_frozen = make_mod(R"(
define i64 @f(i1 %c) {
entry:
  %fc = freeze i1 undef
  br i1 %fc, label %a, label %b
a:
  ret i64 0
b:
  ret i64 0
}
)");
    auto mod_sw_frozen = make_mod(R"(
define i64 @f(i1 %c) {
entry:
  %fv = freeze i32 undef
  switch i32 %fv, label %dflt [
    i32 0, label %c0
  ]
c0:
  ret i64 0
dflt:
  ret i64 0
}
)");
    auto rb_def = karyo::SmtEngine::verify_equiv(*mod_br_frozen, *mod_zero64);
    EXPECT_TRUE(rb_def.equivalent) << rb_def.reason;
    EXPECT_EQ(rb_def.status, karyo::EquivStatus::Proven) << rb_def.reason;

    auto rb_smt = karyo::SmtEngine::verify_equiv(*mod_br_frozen, *mod_zero64, no_fuzz);
    EXPECT_TRUE(rb_smt.equivalent) << rb_smt.reason;
    EXPECT_EQ(rb_smt.status, karyo::EquivStatus::Proven) << rb_smt.reason;

    auto rs_def = karyo::SmtEngine::verify_equiv(*mod_sw_frozen, *mod_zero64);
    EXPECT_TRUE(rs_def.equivalent) << rs_def.reason;
    EXPECT_EQ(rs_def.status, karyo::EquivStatus::Proven) << rs_def.reason;

    auto rs_smt = karyo::SmtEngine::verify_equiv(*mod_sw_frozen, *mod_zero64, no_fuzz);
    EXPECT_TRUE(rs_smt.equivalent) << rs_smt.reason;
    EXPECT_EQ(rs_smt.status, karyo::EquivStatus::Proven) << rs_smt.reason;
  }

  // 5. Dead `br i1 undef` under unsatisfiable guard still proves Proven.
  {
    auto mod_dead_br = make_mod(R"(
define i64 @f(i1 %c) {
entry:
  %dead = icmp ne i1 %c, %c
  br i1 %dead, label %ub_bb, label %done
ub_bb:
  br i1 undef, label %a, label %b
a:
  ret i64 0
b:
  ret i64 0
done:
  ret i64 0
}
)");
    auto r_def = karyo::SmtEngine::verify_equiv(*mod_dead_br, *mod_zero64);
    EXPECT_TRUE(r_def.equivalent) << r_def.reason;
    EXPECT_EQ(r_def.status, karyo::EquivStatus::Proven) << r_def.reason;

    auto r_smt = karyo::SmtEngine::verify_equiv(*mod_dead_br, *mod_zero64, no_fuzz);
    EXPECT_TRUE(r_smt.equivalent) << r_smt.reason;
    EXPECT_EQ(r_smt.status, karyo::EquivStatus::Proven) << r_smt.reason;
  }

  // 6. Sibling UB: `load` / `store` / `memcpy` / `memset` on `undef` pointer or length -> Unknown.
  {
    auto mod_load_undef = make_mod(R"(
define i32 @f() {
entry:
  %dead = load i32, ptr undef, align 4
  ret i32 0
}
)");
    auto mod_store_undef = make_mod(R"(
define i32 @f() {
entry:
  store i32 0, ptr undef, align 4
  ret i32 0
}
)");
    auto mod_memcpy_undef = make_mod(R"(
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

define i32 @f() {
entry:
  %dst = alloca i32, align 4
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr undef, i64 4, i1 false)
  ret i32 0
}
)");
    auto mod_memset_undef_len = make_mod(R"(
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

define i32 @f() {
entry:
  %dst = alloca i32, align 4
  call void @llvm.memset.p0.i64(ptr %dst, i8 0, i64 undef, i1 false)
  ret i32 0
}
)");
    for (const auto* ub_mod :
         {mod_load_undef.get(), mod_store_undef.get(), mod_memcpy_undef.get(), mod_memset_undef_len.get()}) {
      auto r_def = karyo::SmtEngine::verify_equiv(*ub_mod, *mod_zero32);
      EXPECT_FALSE(r_def.equivalent) << r_def.reason;
      EXPECT_EQ(r_def.status, karyo::EquivStatus::Unknown) << r_def.reason;

      auto r_smt = karyo::SmtEngine::verify_equiv(*ub_mod, *mod_zero32, no_fuzz);
      EXPECT_FALSE(r_smt.equivalent) << r_smt.reason;
      EXPECT_EQ(r_smt.status, karyo::EquivStatus::Unknown) << r_smt.reason;
    }
  }
}

TEST(Phase3SmtTest, BranchComparisonsTwoBoundaryRangesCompoundStandInsAndNonBranchI1) {
  auto verify_recover = [](const char* ir, uint32_t expected_rewrites) -> std::string {
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(orig, nullptr);
    EXPECT_NE(opt, nullptr);
    if (!orig || !opt) return {};
    const uint32_t rw = karyo::passes::recover_branch_comparisons(opt->module(), karyo::Arch::X86_64, nullptr, 1500);
    EXPECT_EQ(rw, expected_rewrites) << opt->to_ir_string();
    EXPECT_EQ(karyo::passes::recover_branch_comparisons(opt->module(), karyo::Arch::X86_64, nullptr, 1500), 0u)
        << opt->to_ir_string();
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    karyo::EquivOptions opts;
    opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << opt->to_ir_string();
    return opt->to_ir_string();
  };

  // 1. 2-boundary modular range checks: inclusion `(a - 48) ult 10`, complement `(a - 48) uge 10`,
  //    wrap-around `[0xF0, 0x10)` on `i8`, and wrap-around `[0xFFFFFFF0, 0x10)` on `i32`.
  {
    const char* ir_range = R"(
define i32 @range_digit_incl(i32 noundef %a) {
entry:
  %ge = icmp uge i32 %a, 48
  %le = icmp ule i32 %a, 57
  %cond = and i1 %ge, %le
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out = verify_recover(ir_range, 1u);
    EXPECT_NE(out.find("add i32 %a, -48"), std::string::npos) << out;
    EXPECT_NE(out.find("icmp ult i32"), std::string::npos) << out;
    EXPECT_NE(out.find(", 10"), std::string::npos) << out;
  }

  {
    const char* ir_comp = R"(
define i32 @range_digit_excl(i64 noundef %a) {
entry:
  %lt = icmp ult i64 %a, 48
  %gt = icmp ugt i64 %a, 57
  %cond = or i1 %lt, %gt
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out = verify_recover(ir_comp, 1u);
    EXPECT_NE(out.find("add i64 %a, -48"), std::string::npos) << out;
    EXPECT_NE(out.find("icmp uge i64"), std::string::npos) << out;
    EXPECT_NE(out.find(", 10"), std::string::npos) << out;
  }

  {
    const char* ir_wrap8 = R"(
define i32 @range_wrap_i8(i8 noundef %a) {
entry:
  %hi = icmp uge i8 %a, -16
  %lo = icmp ult i8 %a, 16
  %cond = or i1 %hi, %lo
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out = verify_recover(ir_wrap8, 1u);
    EXPECT_NE(out.find("add i8 %a, 16"), std::string::npos) << out;
    EXPECT_NE(out.find("icmp ult i8"), std::string::npos) << out;
    EXPECT_NE(out.find(", 32"), std::string::npos) << out;
  }

  {
    const char* ir_wrap32 = R"(
define i32 @range_wrap_i32(i32 noundef %a) {
entry:
  %hi = icmp uge i32 %a, -16
  %lo = icmp ult i32 %a, 16
  %cond = or i1 %hi, %lo
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out = verify_recover(ir_wrap32, 1u);
    EXPECT_NE(out.find("add i32 %a, 16"), std::string::npos) << out;
    EXPECT_NE(out.find("icmp ult i32"), std::string::npos) << out;
    EXPECT_NE(out.find(", 32"), std::string::npos) << out;
  }

  // 2. Compound stand-in `sub i64 %ptr, %str` limb-split threshold (`< 256`) and 2-boundary range
  //    check (`[10, 50)`), proving both simplify and reach idempotent fixpoint.
  {
    const char* ir_compound_thr = R"(
define i32 @compound_sub_limb_threshold(i64 noundef %ptr, i64 noundef %str) {
entry:
  %d = sub i64 %ptr, %str
  %lo = trunc i64 %d to i32
  %hi = lshr i64 %d, 32
  %hi32 = trunc i64 %hi to i32
  %hi_z = icmp eq i32 %hi32, 0
  %lo_lt = icmp ult i32 %lo, 256
  %cond = and i1 %hi_z, %lo_lt
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out = verify_recover(ir_compound_thr, 1u);
    EXPECT_NE(out.find("icmp ult i64 %d, 256"), std::string::npos) << out;
    EXPECT_EQ(out.find("lshr"), std::string::npos) << out;
  }

  {
    const char* ir_compound_range = R"(
define i32 @compound_sub_limb_range(i64 noundef %ptr, i64 noundef %str) {
entry:
  %d = sub i64 %ptr, %str
  %lo = trunc i64 %d to i32
  %hi = lshr i64 %d, 32
  %hi32 = trunc i64 %hi to i32
  %hi_z = icmp eq i32 %hi32, 0
  %lo_ge = icmp uge i32 %lo, 10
  %lo_lt = icmp ult i32 %lo, 50
  %in_lo = and i1 %lo_ge, %lo_lt
  %cond = and i1 %hi_z, %in_lo
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)";
    std::string out = verify_recover(ir_compound_range, 1u);
    EXPECT_NE(out.find("add i64 %d, -10"), std::string::npos) << out;
    EXPECT_NE(out.find("icmp ult i64"), std::string::npos) << out;
    EXPECT_NE(out.find(", 40"), std::string::npos) << out;
    EXPECT_EQ(out.find("lshr"), std::string::npos) << out;
  }

  // 3. Non-branch `i1` predicate recovery feeding `select`, `zext`, `sext`, `ret`, and a
  //    non-branch acyclic merge `PHINode` (verifying `branch == nullptr && target_cond != nullptr`).
  {
    const char* ir_non_branch = R"(
define i32 @non_branch_select_zext_sext(i32 noundef %a, i32 noundef %b) {
entry:
  %d1 = sub i32 %a, %b
  %ab = xor i32 %a, %b
  %da = xor i32 %d1, %a
  %ov = and i32 %ab, %da
  %sfo = xor i32 %d1, %ov
  %c_sel = icmp slt i32 %sfo, 0
  %s = select i1 %c_sel, i32 100, i32 200

  %ge = icmp uge i32 %a, 48
  %le = icmp ule i32 %a, 57
  %both = and i1 %ge, %le
  %c_zext = xor i1 %both, false
  %z = zext i1 %c_zext to i32

  %lt2 = icmp ult i32 %b, 10
  %gt2 = icmp ugt i32 %b, 20
  %out2 = or i1 %lt2, %gt2
  %c_sext = xor i1 %out2, false
  %sx = sext i1 %c_sext to i32

  %t1 = add i32 %s, %z
  %t2 = add i32 %t1, %sx
  ret i32 %t2
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_non_branch, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    auto found = karyo::SmtEngine::find_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 1500);
    ASSERT_EQ(found.size(), 3u);
    for (const auto& fc : found) {
      EXPECT_EQ(fc.branch, nullptr);
      EXPECT_NE(fc.target_cond, nullptr);
    }

    std::string out = verify_recover(ir_non_branch, 3u);
    EXPECT_NE(out.find("icmp slt i32 %a, %b"), std::string::npos) << out;
    EXPECT_NE(out.find("add i32 %a, -48"), std::string::npos) << out;
    EXPECT_NE(out.find("add i32 %b, -10"), std::string::npos) << out;
  }

  {
    const char* ir_non_branch_ret_and_phi = R"(
define i1 @non_branch_ret_i1(i32 noundef %a, i32 noundef %b) {
entry:
  %d = sub i32 %a, %b
  %nd = sub i32 0, %d
  %o = or i32 %d, %nd
  %sh = lshr i32 %o, 31
  %c = icmp eq i32 %sh, 0
  ret i1 %c
}
)";
    std::string out = verify_recover(ir_non_branch_ret_and_phi, 1u);
    EXPECT_NE(out.find("icmp eq i32 %a, %b"), std::string::npos) << out;
  }

  {
    const char* ir_non_branch_phi = R"(
define i32 @non_branch_diamond_phi(i64 noundef %a, i64 noundef %b) {
entry:
  %lt = icmp ult i64 %a, %b
  br i1 %lt, label %merge, label %rhs
rhs:
  %eq = icmp eq i64 %a, %b
  br label %merge
merge:
  %p = phi i1 [ true, %entry ], [ %eq, %rhs ]
  %r = zext i1 %p to i32
  ret i32 %r
}
)";
    std::string out = verify_recover(ir_non_branch_phi, 1u);
    EXPECT_NE(out.find("icmp ule i64 %a, %b"), std::string::npos) << out;
    EXPECT_EQ(out.find("phi i1"), std::string::npos) << out;
  }

  // 4. Adversarial negatives:
  //    - 3+/4-transition non-range predicates (`a == 10 || a == 20`, `(a & 1) == 0`) MUST NOT fold.
  //    - Non-branch `i1` inside `collect_freeze_cone(F)` MUST NOT fold.
  //    - Non-branch `i1` with reachable `add nsw` UB/poison in its cone MUST NOT fold.
  //    - Trivial `<= 3`-inst non-branch `i1` MUST NOT fold.
  //    - Already-simplified 2-inst range check over compound `sub` MUST NOT rewrite.
  const std::vector<std::pair<std::string, std::string>> neg_cases = {
      {"four_transition_non_range", R"(
define i32 @four_transitions(i32 noundef %a) {
entry:
  %c1 = icmp eq i32 %a, 10
  %c2 = icmp eq i32 %a, 20
  %cond = or i1 %c1, %c2
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)"},
      {"parity_many_transitions", R"(
define i32 @parity_check(i32 noundef %a) {
entry:
  %m = and i32 %a, 1
  %z = xor i32 %m, 0
  %cond = icmp eq i32 %z, 0
  br i1 %cond, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)"},
      {"non_branch_in_freeze_cone", R"(
define i32 @non_branch_frozen(i32 noundef %a, i32 noundef %b) {
entry:
  %d = sub i32 %a, %b
  %nd = sub i32 0, %d
  %o = or i32 %d, %nd
  %sh = lshr i32 %o, 31
  %c = icmp eq i32 %sh, 0
  %z = zext i1 %c to i32
  %fr = freeze i32 %z
  ret i32 %fr
}
)"},
      {"non_branch_nsw_ub", R"(
define i32 @non_branch_nsw(i32 noundef %a, i32 noundef %b) {
entry:
  %d = sub nsw i32 %a, %b
  %nd = sub i32 0, %d
  %o = or i32 %d, %nd
  %sh = lshr i32 %o, 31
  %c = icmp eq i32 %sh, 0
  %z = zext i1 %c to i32
  ret i32 %z
}
)"},
      {"non_branch_trivial_3inst", R"(
define i32 @non_branch_small(i32 noundef %a) {
entry:
  %ge = icmp uge i32 %a, 48
  %le = icmp ule i32 %a, 57
  %c = and i1 %ge, %le
  %z = zext i1 %c to i32
  ret i32 %z
}
)"},
      {"already_simplified_compound_range", R"(
define i32 @already_range(i64 noundef %ptr, i64 noundef %str) {
entry:
  %d = sub i64 %ptr, %str
  %sh = add i64 %d, -10
  %c = icmp ult i64 %sh, 40
  br i1 %c, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}
)"},
  };
  for (const auto& [name, ir] : neg_cases) {
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr) << name;
    auto found = karyo::SmtEngine::find_branch_comparisons(mod->module(), karyo::Arch::X86_64, nullptr, 1000);
    EXPECT_EQ(found.size(), 0u) << name;
  }
}
