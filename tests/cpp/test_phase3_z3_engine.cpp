#include <gtest/gtest.h>
#include <karyo/disasm.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/project.hpp>
#include <karyo/z3_engine.hpp>

#include <cstring>
#include <filesystem>
#include <vector>

TEST(Phase3Z3Test, VerifyEquivProvesMBAAndCatches64BitMagicCornerCase) {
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

  auto proof = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
  EXPECT_TRUE(proof.equivalent) << proof.reason;
  EXPECT_EQ(proof.status, karyo::EquivStatus::Proven);
  EXPECT_TRUE(proof.fuzz_passed);

  // Function C: Subtly buggy rewrite that only diverges when rcx == 0xDEADBEEF13370000ULL
  // (1-in-2^64 corner case that random fuzzing passes, proving Stage 2 Z3 catches it!):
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

  auto refute = karyo::Z3Engine::verify_equiv(*mod_b, *mod_c);
  EXPECT_FALSE(refute.equivalent);
  EXPECT_EQ(refute.status, karyo::EquivStatus::CounterexampleFound);
  EXPECT_TRUE(refute.fuzz_passed);  // Random fuzzing missed the 64-bit magic, Z3 caught it!
  ASSERT_TRUE(refute.counterexample.contains("rcx"));
  EXPECT_EQ(refute.counterexample.at("rcx"), 0xDEADBEEF13370000ULL);
}

TEST(Phase3Z3Test, OpaquePredicatePassEliminatesConsecutiveProductParityBranch) {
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

  karyo::LiftOptions z3_opts;
  z3_opts.opt_pipeline = "mem2reg,instcombine,z3_opaque_pred,simplifycfg,adce,instcombine";
  auto after = lifter.lift_cfg(cfg, ov, "opaque_after", z3_opts);

  std::string err;
  ASSERT_TRUE(after->verify(&err)) << err;
  // Dead 0xdead (57005) block is completely eliminated!
  EXPECT_EQ(after->to_ir_string().find("57005"), std::string::npos) << after->to_ir_string();
  EXPECT_EQ(after->metrics().block_count, 1u) << after->to_ir_string();

  // Prove before and after are bit-exact equivalent!
  auto proof = karyo::Z3Engine::verify_equiv(*before, *after);
  EXPECT_TRUE(proof.equivalent) << proof.reason;
}

TEST(Phase3Z3Test, InterleavedIndirectJumpTableCFGRecovery) {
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

  auto ws_dir = std::filesystem::temp_directory_path() / "karyo_test_z3_jtable.karyo";
  std::filesystem::remove_all(ws_dir);

  auto proj = karyo::Project::from_raw_code(karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL, text, ws_dir.string());
  karyo::OverlayMap ov = proj->image().clone_overlay();
  ov.add_region(0x140002000ULL, jtable, karyo::MemoryMutability::Constant, "jump_table");

  // Static CFG has only 1 block with an unresolved indirect jump
  auto static_cfg = proj->build_cfg(0x140001000ULL, &ov);
  EXPECT_EQ(static_cfg.blocks.size(), 1u);
  EXPECT_EQ(static_cfg.unresolved_indirect_blocks.size(), 1u);

  // Interleaved Z3 recovery discovers all 4 targets and re-lifts into SwitchInst!
  auto rep = proj->resolve_indirect_jumps(0x140001000ULL, &ov);
  EXPECT_EQ(rep.cfg.blocks.size(), 5u);
  EXPECT_TRUE(rep.cfg.unresolved_indirect_blocks.empty());
  ASSERT_TRUE(rep.resolved_edges.contains(0x140001011ULL));
  EXPECT_EQ(rep.resolved_edges.at(0x140001011ULL).size(), 4u);

  std::string err;
  ASSERT_TRUE(rep.module->verify(&err)) << err;
  EXPECT_NE(rep.module->to_ir_string().find("switch"), std::string::npos) << rep.module->to_ir_string();

  std::filesystem::remove_all(ws_dir);
}

TEST(Phase3Z3Test, VerifyEquivRejectsUndefAndPoisonConcretization) {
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
  auto res_undef = karyo::Z3Engine::verify_equiv(*mod_undef, *mod_zero);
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
  auto res_poison = karyo::Z3Engine::verify_equiv(*mod_poison, *mod_zero);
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
  auto res_add = karyo::Z3Engine::verify_equiv(*mod_add_undef, *mod_add_zero);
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
  auto res_undef_both = karyo::Z3Engine::verify_equiv(*mod_undef, *mod_undef2);
  EXPECT_FALSE(res_undef_both.equivalent) << res_undef_both.reason;
  EXPECT_NE(res_undef_both.status, karyo::EquivStatus::Proven) << res_undef_both.reason;
}

TEST(Phase3Z3Test, FoldOpaquePredicatesDoesNotFoldUndefOrPoisonComparisons) {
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
  uint32_t folded_undef = karyo::Z3Engine::fold_opaque_predicates(*mod_undef_cmp);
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
  uint32_t folded_poison = karyo::Z3Engine::fold_opaque_predicates(*mod_poison_cmp);
  EXPECT_EQ(folded_poison, 0u) << mod_poison_cmp->to_ir_string();
}

TEST(Phase3Z3Test, VerifyEquivRejectsUBDivRemAndOversizedShiftSemantics) {
  auto make_mod = [](const char* ir) {
    auto m = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_NE(m, nullptr) << ir;
    return m;
  };

  // 1. udiv %x, 0 vs ret -1 (Z3 total udiv returns all-ones on div-by-zero)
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 2. urem %x, 0 vs ret %x (Z3 total urem returns %x on div-by-zero)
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 3. sdiv %rcx, -1 vs sub 0, %rcx (diverges on INT_MIN / -1 UB in both concrete and Z3)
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 4. srem %rcx, -1 vs ret 0 (diverges on INT_MIN % -1 UB in both concrete and Z3)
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }

  // 4b. sdiv with non-register arg name (fuzzing skips edge values, Z3 still catches INT_MIN / -1)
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
    EXPECT_FALSE(res.equivalent) << res.reason;
    EXPECT_NE(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_FALSE(res.fuzz_passed);
  }
}

TEST(Phase3Z3Test, VerifyEquivProvesGuardedDivAndMaskedShift) {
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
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
    auto res = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
    EXPECT_TRUE(res.equivalent) << res.reason;
    EXPECT_EQ(res.status, karyo::EquivStatus::Proven) << res.reason;
    EXPECT_TRUE(res.fuzz_passed);
  }
}

TEST(Phase3Z3Test, FoldOpaquePredicatesRejectsUBDivRemAndOversizedShifts) {
  auto check_no_fold = [](const char* ir) {
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr) << ir;
    uint32_t folded = karyo::Z3Engine::fold_opaque_predicates(*mod);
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
  uint32_t folded_guarded = karyo::Z3Engine::fold_opaque_predicates(*mod_guarded);
  EXPECT_EQ(folded_guarded, 1u) << mod_guarded->to_ir_string();
}
