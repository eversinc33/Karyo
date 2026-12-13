#include <cobra/llvm/CobraPass.h>
#include <gtest/gtest.h>

#include <karyo/cobra_mba.hpp>
#include <karyo/project.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/IR/Module.h>

#include <filesystem>
#include <vector>

TEST(Phase5CoBRAMBATest, SimplifiesLinearSemilinearAndMixedProductExpressionsWithSmtProof) {
  // 1. Scaled 3-variable Boolean MBA (16-bit)
  auto r1 = karyo::CoBRAEngine::simplify_expression("((a^b)|(a^c)) + 65469 * ~((a&(b&c))) + 65470 * (a&(b&c))", 16,
                                                    /*verify_smt=*/true, /*max_vars=*/16, /*smt_timeout_ms=*/5000);
  ASSERT_TRUE(r1.simplified) << r1.reason;
  EXPECT_TRUE(r1.verified);
  EXPECT_TRUE(r1.smt_proven);

  // 2. Semilinear constant-masked MBA (16-bit): (x & 0xFF) + (x & 0xFF00) == x
  auto r2 = karyo::CoBRAEngine::simplify_expression("(x & 0xFF) + (x & 0xFF00)", 16, true, /*max_vars=*/16,
                                                    /*smt_timeout_ms=*/5000);
  ASSERT_TRUE(r2.simplified) << r2.reason;
  EXPECT_TRUE(r2.smt_proven);
  EXPECT_EQ(r2.output_expr, "x");

  // 3. Real-world Remus Stealer (`0x140008EA0`) mixed-product MBA (16-bit):
  //    ((x | 0x5C90)*(x & 0x5C90)) + (((x & 0x5C90) ^ 0x5C90)*(x & 0xA36F)) == 23696 * x
  auto r3 = karyo::CoBRAEngine::simplify_expression(
      "((x | 23696) * (x & 23696)) + (((x & 23696) ^ 23696) * (x & 41839))", 16, true, /*max_vars=*/16,
      /*smt_timeout_ms=*/5000);
  ASSERT_TRUE(r3.simplified) << r3.reason;
  EXPECT_TRUE(r3.smt_proven);
  EXPECT_NE(r3.output_expr.find("23696"), std::string::npos) << r3.output_expr;
  EXPECT_EQ(r3.output_expr.find("41839"), std::string::npos) << r3.output_expr;

  // 4a. 2-variable mixed-product multiplication MBA `((x|y)*(x&y)) + (((x&y)^y)*(x&~y)) == x * y`
  auto r4_mul = karyo::CoBRAEngine::simplify_expression("((x | y) * (x & y)) + (((x & y) ^ y) * (x & ~y))", 8, true,
                                                        /*max_vars=*/16, /*smt_timeout_ms=*/5000);
  ASSERT_TRUE(r4_mul.simplified) << r4_mul.reason;
  EXPECT_TRUE(r4_mul.verified);
  EXPECT_TRUE(r4_mul.smt_proven);
  EXPECT_EQ(r4_mul.output_expr, "x * y");

  // 4b. 14-term anti-SMT quadratic mixed-product MBA at 64-bit:
  //     When verify_smt=true and Bitwuzla 64-bit bvmul bit-blasting times out, we must fail closed
  //     (spot_checked=true, verified=false, smt_proven=false, simplified=false).
  //     When verify_smt=false, spot-checked simplification succeeds with verified=false.
  const char* kQuadMixed =
      "-357*(x&~y)*(x&y)+102*(x&~y)*(x&~y)+374*(x&~y)*~(x^y)"
      "-306*(x&~y)*~(x|y)-17*(x&~y)*~(x|~y)-105*~(x|~y)*(x&y)+30*~(x|~y)*(x&~y)"
      "+110*~(x|~y)*~(x^y)-90*~(x|~y)*~(x|y)-5*~(x|~y)*~(x|~y)+34*(x&~y)*~x"
      "-85*(x&~y)*~y+10*~(x|~y)*~x-25*~(x|~y)*~y";
  auto r4_64 = karyo::CoBRAEngine::simplify_expression(kQuadMixed, 64, /*verify_smt=*/true);
  EXPECT_TRUE(r4_64.spot_checked);
  EXPECT_FALSE(r4_64.smt_proven);
  EXPECT_FALSE(r4_64.verified);
  EXPECT_FALSE(r4_64.simplified);

  // Also test ultra-short SMT timeout directly
  auto r4_64_short = karyo::CoBRAEngine::simplify_expression(kQuadMixed, 64, /*verify_smt=*/true, /*max_vars=*/16,
                                                             /*smt_timeout_ms=*/1);
  EXPECT_TRUE(r4_64_short.spot_checked);
  EXPECT_FALSE(r4_64_short.smt_proven);
  EXPECT_FALSE(r4_64_short.verified);
  EXPECT_FALSE(r4_64_short.simplified);

  auto r4_64_spot = karyo::CoBRAEngine::simplify_expression(kQuadMixed, 64, /*verify_smt=*/false);
  ASSERT_TRUE(r4_64_spot.simplified) << r4_64_spot.reason;
  EXPECT_TRUE(r4_64_spot.spot_checked);
  EXPECT_FALSE(r4_64_spot.smt_proven);
  EXPECT_FALSE(r4_64_spot.verified);
  EXPECT_FALSE(r4_64_spot.output_expr.empty());
}

TEST(Phase5CoBRAMBATest, ProvableMBAIsVerifiedWhileSmtTimeoutFailsClosed) {
  auto provable = karyo::CoBRAEngine::simplify_expression("(x ^ y) + 2 * (x & y)", 64, /*verify_smt=*/true);
  ASSERT_TRUE(provable.simplified) << provable.reason;
  EXPECT_TRUE(provable.spot_checked);
  EXPECT_TRUE(provable.smt_proven);
  EXPECT_TRUE(provable.verified);
  EXPECT_EQ(provable.output_expr, "x + y");

  // Explicit opt-out of SMT must never claim verified=true
  auto unverified = karyo::CoBRAEngine::simplify_expression("(x ^ y) + 2 * (x & y)", 64, /*verify_smt=*/false);
  ASSERT_TRUE(unverified.simplified) << unverified.reason;
  EXPECT_TRUE(unverified.spot_checked);
  EXPECT_FALSE(unverified.smt_proven);
  EXPECT_FALSE(unverified.verified);
  EXPECT_EQ(unverified.output_expr, "x + y");
}

TEST(Phase5CoBRAMBATest, SimplifiesLiftedNativeMixedProductMBAToSmtEquivalentIR) {
  // Assemble x64 function computing Remus's narrowed 16-bit mixed-product MBA:
  //   uint16_t fn(uint32_t ecx, uint16_t dx):
  //     t1 = (ecx & 0x5C90) * (ecx | 0x5C90)
  //     t2 = ((ecx & 0x5C90) ^ 0x5C90) * (ecx & 0xA36F)
  //     k  = t1 + t2
  //     res = (k ^ zext(dx)) & ~(k & zext(dx))
  //     return (uint16_t)res;   // == (uint16_t)((23696 * ecx) ^ dx)!
  std::vector<uint8_t> code = {
      0x89, 0xC8,                                // mov eax, ecx
      0x25, 0x90, 0x5C, 0x00, 0x00,              // and eax, 0x5C90
      0x41, 0x89, 0xC8,                          // mov r8d, ecx
      0x41, 0x81, 0xC8, 0x90, 0x5C, 0x00, 0x00,  // or r8d, 0x5C90
      0x44, 0x0F, 0xAF, 0xC0,                    // imul r8d, eax
      0x35, 0x90, 0x5C, 0x00, 0x00,              // xor eax, 0x5C90
      0x41, 0x89, 0xC9,                          // mov r9d, ecx
      0x41, 0x81, 0xE1, 0x6F, 0xA3, 0x00, 0x00,  // and r9d, 0xA36F
      0x44, 0x0F, 0xAF, 0xC8,                    // imul r9d, eax
      0x45, 0x01, 0xC8,                          // add r8d, r9d
      0x0F, 0xB7, 0xD2,                          // movzx edx, dx
      0x44, 0x89, 0xC0,                          // mov eax, r8d
      0x31, 0xD0,                                // xor eax, edx
      0x44, 0x21, 0xC2,                          // and edx, r8d
      0xF7, 0xD2,                                // not edx
      0x21, 0xD0,                                // and eax, edx
      0x0F, 0xB7, 0xC0,                          // movzx eax, ax
      0xC3,                                      // ret
  };

  auto tmp = std::filesystem::temp_directory_path() / "karyo_phase5_cobra_cpp";
  std::filesystem::remove_all(tmp);
  auto proj =
      karyo::Project::from_raw_code(karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL, code, (tmp / "ws").string());

  karyo::LiftOptions raw_opts;
  raw_opts.opt_pipeline = "mem2reg,partial_reg_cleanup,instcombine,dce";
  auto raw_mod = proj->lift_function(0x140001000ULL, nullptr, raw_opts);

  karyo::LiftOptions cobra_opts;
  cobra_opts.opt_pipeline = "mem2reg,partial_reg_cleanup,instcombine,cobra_mba,instcombine,dce";
  auto cobra_mod = proj->lift_function(0x140001000ULL, nullptr, cobra_opts);

  std::string err;
  ASSERT_TRUE(cobra_mod->verify(&err)) << err;
  std::string ir = cobra_mod->to_ir_string();

  // Mixed-product mask 0xA36F (41839) is completely eliminated!
  EXPECT_EQ(ir.find("41839"), std::string::npos) << ir;
  EXPECT_LT(cobra_mod->metrics().insn_count, raw_mod->metrics().insn_count) << ir;

  // Formally prove 64-bit bit-exact equivalence via Bitwuzla!
  auto proof = karyo::SmtEngine::verify_equiv(*raw_mod, *cobra_mod);
  EXPECT_TRUE(proof.equivalent) << proof.reason << "\nCOBRA IR:\n" << ir;
  EXPECT_EQ(proof.status, karyo::EquivStatus::Proven);

  std::filesystem::remove_all(tmp);
}

TEST(Phase5CobraMba, OvershiftDominanceAndPhiArmVerification) {
  // 1. Overshift `shl i8 %x, 8` must never be folded as shift-by-0.
  {
    auto lm = karyo::LiftedModule::from_ir(R"(
define i8 @f(i8 %x) {
  %a = xor i8 %x, 1
  %s = shl i8 %x, 8
  %b = xor i8 %a, %s
  %r = add i8 %b, 1
  ret i8 %r
})",
                                           karyo::Arch::X86_64);
    ASSERT_NE(lm, nullptr);
    auto* f = lm->module().getFunction("f");
    ASSERT_NE(f, nullptr);
    cobra::RunCobraOnFunction(*f, /*max_vars=*/16, /*min_ast_size=*/2, /*verify_smt=*/true);
    const std::string ir = lm->to_ir_string();
    EXPECT_EQ(ir.find("ret i8 2"), std::string::npos) << ir;
    EXPECT_NE(ir.find("shl i8"), std::string::npos) << ir;
  }

  // 2. Diamond PHI whose arms differ only when (x & 65535) == 0xFFFF must be rejected by SMT PHI-arm verification.
  {
    const char* ir_text = R"(
define i64 @f(i64 %x, i64 %y, i1 %c) {
entry:
  br i1 %c, label %arm0, label %arm1
arm0:
  %a0 = xor i64 %x, %y
  %b0 = and i64 %x, %y
  %c0 = mul i64 %b0, 2
  %r0 = add i64 %a0, %c0
  br label %join
arm1:
  %a1 = xor i64 %x, %y
  %b1 = and i64 %x, %y
  %c1 = mul i64 %b1, 2
  %s1 = add i64 %a1, %c1
  %m = and i64 %x, 65535
  %m1 = add i64 %m, 1
  %diff = lshr i64 %m1, 16
  %r1 = add i64 %s1, %diff
  br label %join
join:
  %p = phi i64 [ %r0, %arm0 ], [ %r1, %arm1 ]
  %sub = sub i64 %p, %y
  %p1 = add i64 %sub, 1
  %out = sub i64 %p1, 1
  ret i64 %out
})";
    auto orig = karyo::LiftedModule::from_ir(ir_text, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir_text, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    auto* f = opt->module().getFunction("f");
    ASSERT_NE(f, nullptr);
    cobra::RunCobraOnFunction(*f, /*max_vars=*/16, /*min_ast_size=*/3, /*verify_smt=*/true);
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err;
    EXPECT_EQ(opt->to_ir_string().find("ret i64 %x"), std::string::npos) << opt->to_ir_string();
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason << "\n" << opt->to_ir_string();
    EXPECT_TRUE(eq.equivalent);
  }

  // 3. Diamond PHI with an instruction leaf inside one arm (non-dominating root) must not produce invalid dominance.
  {
    const char* ir_text = R"(
define i64 @f(i64 %x, i64 %y, i1 %c) {
entry:
  br i1 %c, label %arm0, label %arm1
arm0:
  %v0 = sdiv i64 %x, 3
  %r0 = add i64 %v0, %y
  br label %join
arm1:
  %r1 = add i64 %x, %y
  br label %join
join:
  %p = phi i64 [ %r0, %arm0 ], [ %r1, %arm1 ]
  %sub = sub i64 %p, %y
  %p1 = add i64 %sub, 1
  %out = sub i64 %p1, 1
  ret i64 %out
})";
    auto opt = karyo::LiftedModule::from_ir(ir_text, karyo::Arch::X86_64);
    ASSERT_NE(opt, nullptr);
    auto* f = opt->module().getFunction("f");
    ASSERT_NE(f, nullptr);
    cobra::RunCobraOnFunction(*f, /*max_vars=*/16, /*min_ast_size=*/2, /*verify_smt=*/true);
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    EXPECT_NE(opt->to_ir_string().find("ret i64 %"), std::string::npos);
  }
}
