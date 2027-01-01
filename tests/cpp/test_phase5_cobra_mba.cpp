#include <cobra/llvm/CobraPass.h>
#include <gtest/gtest.h>

#include <karyo/cobra_mba.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/project.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/ADT/SmallString.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <sstream>
#include <string>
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

  proj.reset();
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

TEST(Phase5CobraMba, SplitCarryTwoLimbAdditionMba) {
  auto check_folds_to_add = [](const std::string& ir_text, const char* label, bool expect_const_rhs,
                               const std::string& expected_const_str = "", bool run_smt = true) {
    SCOPED_TRACE(label);
    auto orig = karyo::LiftedModule::from_ir(ir_text, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir_text, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);

    const uint32_t changes = karyo::passes::simplify_mba(opt->module());
    EXPECT_GT(changes, 0u) << opt->to_ir_string();

    std::string verify_err;
    llvm::raw_string_ostream os(verify_err);
    EXPECT_FALSE(llvm::verifyModule(opt->module(), &os)) << verify_err << "\n" << opt->to_ir_string();

    auto* f = opt->module().getFunction("f");
    ASSERT_NE(f, nullptr);
    auto* ret = llvm::dyn_cast<llvm::ReturnInst>(f->back().getTerminator());
    ASSERT_NE(ret, nullptr);
    auto* ret_v = ret->getReturnValue();
    ASSERT_NE(ret_v, nullptr);

    if (expect_const_rhs && expected_const_str == "0") {
      EXPECT_EQ(ret_v, f->getArg(0)) << opt->to_ir_string();
    } else {
      auto* add = llvm::dyn_cast<llvm::BinaryOperator>(ret_v);
      ASSERT_NE(add, nullptr) << opt->to_ir_string();
      EXPECT_EQ(add->getOpcode(), llvm::Instruction::Add) << opt->to_ir_string();
      EXPECT_FALSE(add->hasNoUnsignedWrap()) << opt->to_ir_string();
      EXPECT_FALSE(add->hasNoSignedWrap()) << opt->to_ir_string();
      if (expect_const_rhs) {
        EXPECT_EQ(add->getOperand(0), f->getArg(0)) << opt->to_ir_string();
        auto* ci = llvm::dyn_cast<llvm::ConstantInt>(add->getOperand(1));
        ASSERT_NE(ci, nullptr) << opt->to_ir_string();
        llvm::SmallString<64> s;
        ci->getValue().toStringUnsigned(s, 10);
        EXPECT_EQ(std::string(s.str()), expected_const_str) << opt->to_ir_string();
      } else {
        llvm::Value* a0 = f->getArg(0);
        llvm::Value* a1 = f->getArg(1);
        EXPECT_TRUE((add->getOperand(0) == a0 && add->getOperand(1) == a1) ||
                    (add->getOperand(0) == a1 && add->getOperand(1) == a0))
            << opt->to_ir_string();
      }
    }

    if (run_smt) {
      karyo::EquivOptions eq_opts;
      eq_opts.timeout_ms = 5000;
      auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
      EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason << "\n" << opt->to_ir_string();
      EXPECT_TRUE(eq.equivalent) << eq.reason << "\n" << opt->to_ir_string();
    }
  };

  auto check_unchanged = [](const std::string& ir_text, const char* label) {
    SCOPED_TRACE(label);
    auto opt = karyo::LiftedModule::from_ir(ir_text, karyo::Arch::X86_64);
    ASSERT_NE(opt, nullptr);
    const std::string before = opt->to_ir_string();
    const uint32_t changes = karyo::passes::simplify_mba(opt->module());
    EXPECT_EQ(changes, 0u) << "Unexpected rewrite:\n" << opt->to_ir_string();
    EXPECT_EQ(opt->to_ir_string(), before);
  };

  // --- Positive constant-C cases (various bitwidths, predicates, carry encodings, or/add roots) ---

  // 1. i64, K=32, or disjoint, icmp ult %lo, C (verified via Bitwuzla SMT).
  check_folds_to_add(R"(
define i64 @f(i64 %x) {
  %lo_add = add i64 %x, 12345678
  %lo = and i64 %lo_add, 4294967295
  %carry = icmp ult i64 %lo, 12345678
  %c_hi = select i1 %carry, i64 4294967296, i64 0
  %hi_add = add i64 %x, %c_hi
  %hi = and i64 %hi_add, -4294967296
  %res = or disjoint i64 %lo, %hi
  ret i64 %res
})",
                     "i64_k32_or_disjoint_ult_C", true, "12345678");

  // 1b. nuw/nsw on %lo_add is stripped on replacement (one-way poison refinement; skip strict SMT bi-equiv).
  check_folds_to_add(R"(
define i64 @f(i64 %x) {
  %lo_add = add nuw nsw i64 %x, 12345678
  %lo = and i64 %lo_add, 4294967295
  %carry = icmp ult i64 %lo, 12345678
  %c_hi = select i1 %carry, i64 4294967296, i64 0
  %hi_add = add i64 %x, %c_hi
  %hi = and i64 %hi_add, -4294967296
  %res = or disjoint i64 %lo, %hi
  ret i64 %res
})",
                     "i64_k32_strips_nuw_nsw", true, "12345678", /*run_smt=*/false);

  // 2. i64, K=16, plain or, icmp ult %lo, (and %x, lo_mask).
  check_folds_to_add(R"(
define i64 @f(i64 %x) {
  %lo_add = add i64 %x, 4219
  %lo = and i64 %lo_add, 65535
  %x_lo = and i64 %x, 65535
  %carry = icmp ult i64 %lo, %x_lo
  %c_hi = select i1 %carry, i64 65536, i64 0
  %hi_add = add i64 %c_hi, %x
  %hi = and i64 %hi_add, -65536
  %res = or i64 %hi, %lo
  ret i64 %res
})",
                     "i64_k16_or_ult_xlo", true, "4219");

  // 3. i32, K=8, inverted select (icmp uge %lo, C, 0, pow_k), add root.
  check_folds_to_add(R"(
define i32 @f(i32 %x) {
  %lo_add = add i32 %x, 173
  %lo = and i32 %lo_add, 255
  %no_carry = icmp uge i32 %lo, 173
  %c_hi = select i1 %no_carry, i32 0, i32 256
  %hi_add = add i32 %x, %c_hi
  %hi = and i32 %hi_add, -256
  %res = add i32 %lo, %hi
  ret i32 %res
})",
                     "i32_k8_add_inverted_uge", true, "173");

  // 4. i16, K=4, shl (zext i1 %carry), K, swapped icmp ugt (and %x, lo_mask), %lo.
  check_folds_to_add(R"(
define i16 @f(i16 %x) {
  %lo_add = add i16 %x, 11
  %lo = and i16 %lo_add, 15
  %x_lo = and i16 15, %x
  %carry = icmp ugt i16 %x_lo, %lo
  %z = zext i1 %carry to i16
  %c_hi = shl i16 %z, 4
  %hi_add = add i16 %x, %c_hi
  %hi = and i16 %hi_add, -16
  %res = or i16 %lo, %hi
  ret i16 %res
})",
                     "i16_k4_shl_zext_ugt", true, "11");

  // 5. i32, K=12, mul (zext i1 %carry), pow_k.
  check_folds_to_add(R"(
define i32 @f(i32 %x) {
  %lo_add = add i32 %x, 3001
  %lo = and i32 %lo_add, 4095
  %carry = icmp ugt i32 3001, %lo
  %z = zext i1 %carry to i32
  %c_hi = mul i32 %z, 4096
  %hi_add = add i32 %x, %c_hi
  %hi = and i32 %hi_add, -4096
  %res = or i32 %lo, %hi
  ret i32 %res
})",
                     "i32_k12_mul_zext", true, "3001");

  // 6. i128, K=64 (verifies arbitrary APInt bitwidth > 64).
  check_folds_to_add(R"(
define i128 @f(i128 %x) {
  %lo_add = add i128 %x, 1000000000000
  %lo = and i128 %lo_add, 18446744073709551615
  %carry = icmp ult i128 %lo, 1000000000000
  %c_hi = select i1 %carry, i128 18446744073709551616, i128 0
  %hi_add = add i128 %x, %c_hi
  %hi = and i128 %hi_add, -18446744073709551616
  %res = or i128 %lo, %hi
  ret i128 %res
})",
                     "i128_k64", true, "1000000000000", /*run_smt=*/false);

  // 7. Full-width constant C = C_hi | C_lo in Form 1 (both explicit C_hi term and select-folded C_hi).
  //    C_hi = 0x00000002_00000000 (8589934592), C_lo = 777 -> C = 8589935369.
  check_folds_to_add(R"(
define i64 @f(i64 %x) {
  %lo_add = add i64 %x, 777
  %lo = and i64 %lo_add, 4294967295
  %carry = icmp ult i64 %lo, 777
  %c_hi = select i1 %carry, i64 4294967296, i64 0
  %t = add i64 %x, 8589934592
  %hi_sum = add i64 %t, %c_hi
  %hi = and i64 %hi_sum, -4294967296
  %res = or disjoint i64 %lo, %hi
  ret i64 %res
})",
                     "i64_k32_full_const_form1", true, "8589935369");

  check_folds_to_add(R"(
define i64 @f(i64 %x) {
  %lo_add = add i64 %x, 777
  %lo = and i64 %lo_add, 4294967295
  %carry = icmp ult i64 %lo, 777
  %c_hi = select i1 %carry, i64 12884901888, i64 8589934592
  %hi_sum = add i64 %x, %c_hi
  %hi = and i64 %hi_sum, -4294967296
  %res = or i64 %lo, %hi
  ret i64 %res
})",
                     "i64_k32_full_const_select_folded", true, "8589935369");

  // 8. Full-width constant C = C_hi | C_lo in Form 2 (shifted high limb).
  check_folds_to_add(R"(
define i64 @f(i64 %x) {
  %lo_add = add i64 %x, 777
  %lo = and i64 %lo_add, 4294967295
  %carry = icmp ult i64 %lo, 777
  %c1 = zext i1 %carry to i64
  %xh = lshr i64 %x, 32
  %h0 = add i64 %xh, 2
  %h1 = add i64 %h0, %c1
  %hi = shl i64 %h1, 32
  %res = or disjoint i64 %lo, %hi
  ret i64 %res
})",
                     "i64_k32_full_const_form2", true, "8589935369");

  // --- General symbolic `add iW %x, %y` (Form 1 & Form 2) ---

  // 9. Form 1 general symbolic: one masked (`and %x, hi_mask`) + one unmasked (`%y`) + carry, outer `and hi_mask`.
  check_folds_to_add(R"(
define i64 @f(i64 %x, i64 %y) {
  %x_lo = and i64 %x, 4294967295
  %y_lo = and i64 %y, 4294967295
  %lo_add = add i64 %x_lo, %y_lo
  %lo = and i64 %lo_add, 4294967295
  %carry = icmp ult i64 %lo, %x_lo
  %c_hi = select i1 %carry, i64 4294967296, i64 0
  %x_hi = and i64 %x, -4294967296
  %h0 = add i64 %x_hi, %y
  %hi_sum = add i64 %h0, %c_hi
  %hi = and i64 %hi_sum, -4294967296
  %res = or disjoint i64 %lo, %hi
  ret i64 %res
})",
                     "i64_k32_symbolic_form1_one_masked", false);

  // 10. Form 1 general symbolic: both masked (`and %x, hi_mask`, `and %y, hi_mask`), NO outer `and hi_mask`.
  check_folds_to_add(R"(
define i64 @f(i64 %x, i64 %y) {
  %lo_add = add i64 %x, %y
  %lo = and i64 %lo_add, 65535
  %y_lo = and i64 %y, 65535
  %no_carry = icmp ule i64 %y_lo, %lo
  %c_hi = select i1 %no_carry, i64 0, i64 65536
  %x_hi = and i64 %x, -65536
  %y_hi = and i64 %y, -65536
  %h0 = add i64 %c_hi, %y_hi
  %hi = add i64 %x_hi, %h0
  %res = add i64 %lo, %hi
  ret i64 %res
})",
                     "i64_k16_symbolic_form1_both_masked_no_outer_and", false);

  // 11. Form 1 omitted-high-limb case with symbolic y whose high bits are provably zero (`and lo_mask`).
  {
    const char* ir = R"(
define i64 @f(i64 %x, i64 %z) {
  %y = and i64 %z, 65535
  %lo_add = add i64 %x, %y
  %lo = and i64 %lo_add, 65535
  %carry = icmp ult i64 %lo, %y
  %c_hi = select i1 %carry, i64 65536, i64 0
  %hi_add = add i64 %x, %c_hi
  %hi = and i64 %hi_add, -65536
  %res = or i64 %lo, %hi
  ret i64 %res
})";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GT(karyo::passes::simplify_mba(opt->module()), 0u);
    std::string verify_err;
    llvm::raw_string_ostream os(verify_err);
    EXPECT_FALSE(llvm::verifyModule(opt->module(), &os)) << verify_err;
    auto* f = opt->module().getFunction("f");
    ASSERT_NE(f, nullptr);
    auto* ret = llvm::dyn_cast<llvm::ReturnInst>(f->back().getTerminator());
    ASSERT_NE(ret, nullptr);
    auto* add = llvm::dyn_cast<llvm::BinaryOperator>(ret->getReturnValue());
    ASSERT_NE(add, nullptr) << opt->to_ir_string();
    EXPECT_EQ(add->getOpcode(), llvm::Instruction::Add);
    EXPECT_FALSE(add->hasNoUnsignedWrap());
    EXPECT_FALSE(add->hasNoSignedWrap());
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason;
    EXPECT_TRUE(eq.equivalent);
  }

  // 14. Boundary K=1 / K=W-1 (i2) and C=1 with instcombine-canonicalized `icmp eq %lo, 0` and negated carry.
  check_folds_to_add(R"(
define i2 @f(i2 %x) {
  %lo_add = add i2 %x, 1
  %lo = and i2 %lo_add, 1
  %carry = icmp eq i2 %lo, 0
  %c_hi = select i1 %carry, i2 2, i2 0
  %hi_add = add i2 %x, %c_hi
  %hi = and i2 %hi_add, 2
  %res = or i2 %lo, %hi
  ret i2 %res
})",
                     "i2_k1_eq_zero_c1", true, "1", /*run_smt=*/false);

  check_folds_to_add(R"(
define i32 @f(i32 %x) {
  %lo_add = add i32 %x, 15
  %lo = and i32 %lo_add, 255
  %no_carry = icmp uge i32 %lo, 15
  %carry = xor i1 %no_carry, true
  %c_hi = select i1 %carry, i32 256, i32 0
  %hi_add = add i32 %x, %c_hi
  %hi = and i32 %hi_add, -256
  %res = or i32 %lo, %hi
  ret i32 %res
})",
                     "i32_k8_not_uge_carry", true, "15");

  // 12. Form 2 general symbolic: shifted high-limb `ADD + ADC` with `lshr` + `zext` + `shl`.
  check_folds_to_add(R"(
define i64 @f(i64 %x, i64 %y) {
  %lo_add = add i64 %x, %y
  %lo = and i64 %lo_add, 4294967295
  %x_lo = and i64 %x, 4294967295
  %carry = icmp ult i64 %lo, %x_lo
  %c1 = zext i1 %carry to i64
  %xh = lshr i64 %x, 32
  %yh = lshr i64 %y, 32
  %h0 = add i64 %xh, %yh
  %h1 = add i64 %h0, %c1
  %hi = shl i64 %h1, 32
  %res = or disjoint i64 %lo, %hi
  ret i64 %res
})",
                     "i64_k32_symbolic_form2_lshr_shl", false);

  // 13. Form 2 narrow `trunc`/`zext` 32+32 -> 64-bit `ADD + ADC` with inverted select.
  check_folds_to_add(R"(
define i64 @f(i64 %x, i64 %y) {
  %x0 = trunc i64 %x to i32
  %y0 = trunc i64 %y to i32
  %lo32 = add i32 %x0, %y0
  %lo = zext i32 %lo32 to i64
  %no_carry = icmp uge i32 %lo32, %x0
  %c32 = select i1 %no_carry, i32 0, i32 1
  %xs = lshr i64 %x, 32
  %ys = lshr i64 %y, 32
  %x1 = trunc i64 %xs to i32
  %y1 = trunc i64 %ys to i32
  %h0 = add i32 %x1, %y1
  %h1 = add i32 %h0, %c32
  %h64 = zext i32 %h1 to i64
  %hi = shl i64 %h64, 32
  %res = or disjoint i64 %lo, %hi
  ret i64 %res
})",
                     "i64_k32_symbolic_form2_narrow_trunc_zext", false);

  // --- Exhaustive i8 (K=4) verification: all 256 x * all 16 C + SMT proof for symbolic Form 1 & Form 2 ---
  for (uint32_t c = 0; c < 16; ++c) {
    for (uint32_t x = 0; x < 256; ++x) {
      const uint8_t lo = static_cast<uint8_t>((x + c) & 0x0Fu);
      const uint8_t carry = (lo < c) ? 1u : 0u;
      const uint8_t hi = static_cast<uint8_t>((x + (carry << 4)) & 0xF0u);
      const uint8_t res = static_cast<uint8_t>(lo | hi);
      ASSERT_EQ(res, static_cast<uint8_t>(x + c)) << "x=" << x << " c=" << c;
    }

    std::ostringstream ss;
    ss << "define i8 @f(i8 %x) {\n"
       << "  %lo_add = add i8 %x, " << c << "\n"
       << "  %lo = and i8 %lo_add, 15\n"
       << "  %carry = icmp ult i8 %lo, " << c << "\n"
       << "  %c_hi = select i1 %carry, i8 16, i8 0\n"
       << "  %hi_add = add i8 %x, %c_hi\n"
       << "  %hi = and i8 %hi_add, -16\n"
       << "  %res = or disjoint i8 %lo, %hi\n"
       << "  ret i8 %res\n"
       << "}\n";
    check_folds_to_add(ss.str(), ("i8_k4_c_" + std::to_string(c)).c_str(), true, std::to_string(c),
                       /*run_smt=*/(c == 0 || c == 1 || c == 7 || c == 15));
  }

  check_folds_to_add(R"(
define i8 @f(i8 %x, i8 %y) {
  %lo_add = add i8 %x, %y
  %lo = and i8 %lo_add, 15
  %x_lo = and i8 %x, 15
  %carry = icmp ult i8 %lo, %x_lo
  %c_hi = select i1 %carry, i8 16, i8 0
  %x_hi = and i8 %x, -16
  %h0 = add i8 %x_hi, %y
  %hi_sum = add i8 %h0, %c_hi
  %hi = and i8 %hi_sum, -16
  %res = or i8 %lo, %hi
  ret i8 %res
})",
                     "i8_k4_symbolic_form1_smt", false);

  check_folds_to_add(R"(
define i8 @f(i8 %x, i8 %y) {
  %lo_add = add i8 %x, %y
  %lo = and i8 %lo_add, 15
  %x_lo = and i8 %x, 15
  %carry = icmp ult i8 %lo, %x_lo
  %c1 = zext i1 %carry to i8
  %xh = lshr i8 %x, 4
  %yh = lshr i8 %y, 4
  %h0 = add i8 %xh, %yh
  %h1 = add i8 %h0, %c1
  %hi = shl i8 %h1, 4
  %res = add i8 %lo, %hi
  ret i8 %res
})",
                     "i8_k4_symbolic_form2_smt", false);

  // --- Adversarial negative cases (MUST NOT simplify) ---

  // N1. CRITICAL double-carry: BOTH %x and %y unmasked in %hi_sum -> would double-carry!
  check_unchanged(R"(
define i64 @f(i64 %x, i64 %y) {
  %lo_add = add i64 %x, %y
  %lo = and i64 %lo_add, 4294967295
  %x_lo = and i64 %x, 4294967295
  %carry = icmp ult i64 %lo, %x_lo
  %z = zext i1 %carry to i64
  %c_hi = shl i64 %z, 32
  %xy = add i64 %x, %y
  %hi_sum = add i64 %xy, %c_hi
  %hi = and i64 %hi_sum, -4294967296
  %res = or i64 %lo, %hi
  ret i64 %res
})",
                  "neg_double_carry_both_unmasked");

  // N2. Missing outer `and hi_mask` when one summand in Form 1 is unmasked (low K bits leak into %hi).
  check_unchanged(R"(
define i64 @f(i64 %x, i64 %y) {
  %lo_add = add i64 %x, %y
  %lo = and i64 %lo_add, 4294967295
  %x_lo = and i64 %x, 4294967295
  %carry = icmp ult i64 %lo, %x_lo
  %c_hi = select i1 %carry, i64 4294967296, i64 0
  %x_hi = and i64 %x, -4294967296
  %h0 = add i64 %x_hi, %y
  %hi = add i64 %h0, %c_hi
  %res = or i64 %lo, %hi
  ret i64 %res
})",
                  "neg_unmasked_form1_leaks_low_bits");

  // N3. C >= pow_k.
  check_unchanged(R"(
define i64 @f(i64 %x) {
  %lo_add = add i64 %x, 4294967301
  %lo = and i64 %lo_add, 4294967295
  %carry = icmp ult i64 %lo, 4294967301
  %c_hi = select i1 %carry, i64 4294967296, i64 0
  %hi_add = add i64 %x, %c_hi
  %hi = and i64 %hi_add, -4294967296
  %res = or i64 %lo, %hi
  ret i64 %res
})",
                  "neg_C_ge_pow_k");

  // N4. Signed icmp slt.
  check_unchanged(R"(
define i32 @f(i32 %x) {
  %lo_add = add i32 %x, 100
  %lo = and i32 %lo_add, 255
  %carry = icmp slt i32 %lo, 100
  %c_hi = select i1 %carry, i32 256, i32 0
  %hi_add = add i32 %x, %c_hi
  %hi = and i32 %hi_add, -256
  %res = or i32 %lo, %hi
  ret i32 %res
})",
                  "neg_signed_icmp_slt");

  // N5. Mismatched %x between %lo_add and %hi_add.
  check_unchanged(R"(
define i64 @f(i64 %x, i64 %y) {
  %lo_add = add i64 %x, 123
  %lo = and i64 %lo_add, 4294967295
  %carry = icmp ult i64 %lo, 123
  %c_hi = select i1 %carry, i64 4294967296, i64 0
  %hi_add = add i64 %y, %c_hi
  %hi = and i64 %hi_add, -4294967296
  %res = or i64 %lo, %hi
  ret i64 %res
})",
                  "neg_mismatched_x");

  // N6. Non-complementary masks (hi_mask != ~lo_mask).
  check_unchanged(R"(
define i32 @f(i32 %x) {
  %lo_add = add i32 %x, 15
  %lo = and i32 %lo_add, 255
  %carry = icmp ult i32 %lo, 15
  %c_hi = select i1 %carry, i32 256, i32 0
  %hi_add = add i32 %x, %c_hi
  %hi = and i32 %hi_add, -512
  %res = or i32 %lo, %hi
  ret i32 %res
})",
                  "neg_non_complementary_masks");

  // N7. Wrong select true constant (!= pow_k).
  check_unchanged(R"(
define i32 @f(i32 %x) {
  %lo_add = add i32 %x, 15
  %lo = and i32 %lo_add, 255
  %carry = icmp ult i32 %lo, 15
  %c_hi = select i1 %carry, i32 512, i32 0
  %hi_add = add i32 %x, %c_hi
  %hi = and i32 %hi_add, -256
  %res = or i32 %lo, %hi
  ret i32 %res
})",
                  "neg_wrong_select_true_const");

  // N8. Wrong comparison constant C' != C.
  check_unchanged(R"(
define i32 @f(i32 %x) {
  %lo_add = add i32 %x, 15
  %lo = and i32 %lo_add, 255
  %carry = icmp ult i32 %lo, 14
  %c_hi = select i1 %carry, i32 256, i32 0
  %hi_add = add i32 %x, %c_hi
  %hi = and i32 %hi_add, -256
  %res = or i32 %lo, %hi
  ret i32 %res
})",
                  "neg_wrong_icmp_const");

  // N9. Missing %y_hi when %y is arbitrary symbolic (high bits not known zero).
  check_unchanged(R"(
define i64 @f(i64 %x, i64 %y) {
  %lo_add = add i64 %x, %y
  %lo = and i64 %lo_add, 4294967295
  %x_lo = and i64 %x, 4294967295
  %carry = icmp ult i64 %lo, %x_lo
  %c_hi = select i1 %carry, i64 4294967296, i64 0
  %hi_add = add i64 %x, %c_hi
  %hi = and i64 %hi_add, -4294967296
  %res = or i64 %lo, %hi
  ret i64 %res
})",
                  "neg_missing_y_hi_symbolic");

  // N10. Comparing %lo against unmasked symbolic %x (high bits not known zero).
  check_unchanged(R"(
define i64 @f(i64 %x) {
  %lo_add = add i64 %x, 15
  %lo = and i64 %lo_add, 255
  %carry = icmp ult i64 %lo, %x
  %c_hi = select i1 %carry, i64 256, i64 0
  %hi_add = add i64 %x, %c_hi
  %hi = and i64 %hi_add, -256
  %res = or i64 %lo, %hi
  ret i64 %res
})",
                  "neg_icmp_against_unmasked_x");

  // N11. C_hi with nonzero low K bits in Form 1.
  check_unchanged(R"(
define i64 @f(i64 %x) {
  %lo_add = add i64 %x, 777
  %lo = and i64 %lo_add, 4294967295
  %carry = icmp ult i64 %lo, 777
  %c_hi = select i1 %carry, i64 4294967296, i64 0
  %t = add i64 %x, 8589934593
  %hi_sum = add i64 %t, %c_hi
  %hi = and i64 %hi_sum, -4294967296
  %res = or i64 %lo, %hi
  ret i64 %res
})",
                  "neg_c_hi_nonzero_low_bits");

  // N12. `icmp eq %lo, 0` must be rejected when C != 1.
  check_unchanged(R"(
define i32 @f(i32 %x) {
  %lo_add = add i32 %x, 2
  %lo = and i32 %lo_add, 255
  %carry = icmp eq i32 %lo, 0
  %c_hi = select i1 %carry, i32 256, i32 0
  %hi_add = add i32 %x, %c_hi
  %hi = and i32 %hi_add, -256
  %res = or i32 %lo, %hi
  ret i32 %res
})",
                  "neg_eq_zero_c_ne_1");

  // N13. Off-by-one unsigned `icmp ule %lo, C` must be rejected.
  check_unchanged(R"(
define i32 @f(i32 %x) {
  %lo_add = add i32 %x, 15
  %lo = and i32 %lo_add, 255
  %carry = icmp ule i32 %lo, 15
  %c_hi = select i1 %carry, i32 256, i32 0
  %hi_add = add i32 %x, %c_hi
  %hi = and i32 %hi_add, -256
  %res = or i32 %lo, %hi
  ret i32 %res
})",
                  "neg_icmp_ule_C");
}

TEST(Phase5CobraMba, NestedEmbeddedMbasPeelingBudgetsAndFreezeGuard) {
  auto count_non_ret_insns = [](const llvm::Function& fn) -> uint32_t {
    uint32_t n = 0;
    for (const auto& bb : fn) {
      for (const auto& inst : bb) {
        if (!inst.isTerminator()) ++n;
      }
    }
    return n;
  };

  // 1. Large mixed function: 200 non-MBA ops + 20 embedded 4-op MBAs (300 ops total).
  //    Must simplify embedded MBAs cleanly without exponential DAG-to-tree blowup or IR bloat.
  {
    std::ostringstream ss;
    ss << "define i64 @big(i64 %a, i64 %b, i64 %c, i64 %d) {\n";
    std::string prev = "%a";
    const char* rhs_names[] = {"%b", "%c", "%d"};
    const char* ops[] = {"add", "xor", "mul", "sub"};
    for (int i = 0; i < 200; ++i) {
      ss << "  %n" << i << " = " << ops[i % 4] << " i64 " << prev << ", " << rhs_names[i % 3] << "\n";
      prev = "%n" + std::to_string(i);
    }
    std::string acc = prev;
    for (int j = 0; j < 20; ++j) {
      std::string x = "%n" + std::to_string(j * 5);
      std::string y = "%n" + std::to_string(j * 5 + 1);
      ss << "  %mx" << j << " = xor i64 " << x << ", " << y << "\n";
      ss << "  %ma" << j << " = and i64 " << x << ", " << y << "\n";
      ss << "  %ms" << j << " = shl i64 %ma" << j << ", 1\n";
      ss << "  %mr" << j << " = add i64 %mx" << j << ", %ms" << j << "\n";
      ss << "  %acc" << j << " = add i64 " << acc << ", %mr" << j << "\n";
      acc = "%acc" + std::to_string(j);
    }
    ss << "  ret i64 " << acc << "\n}\n";

    auto opt = karyo::LiftedModule::from_ir(ss.str(), karyo::Arch::X86_64);
    ASSERT_NE(opt, nullptr);
    auto* f = opt->module().getFunction("big");
    ASSERT_NE(f, nullptr);
    const uint32_t before_ops = count_non_ret_insns(*f);
    ASSERT_EQ(before_ops, 300u);

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t simplified = cobra::RunCobraOnFunction(*f, /*max_vars=*/16, /*min_ast_size=*/3, /*verify_smt=*/true);
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err;
    const uint32_t after_ops = count_non_ret_insns(*f);
    EXPECT_EQ(simplified, 20u);
    EXPECT_EQ(after_ops, 240u) << opt->to_ir_string();
    EXPECT_LT(elapsed_ms, 10000) << "Expected fast bounded run, took " << elapsed_ms << "ms";
  }

  // 2. Internal diamond (`~a & b` used twice inside cone, zero external users) stays intact,
  //    while Tier-2 unpeeled fallback still simplifies an MBA whose sub-expression is also
  //    used externally (`%xy` returned via store).
  {
    const char* ir_diamond = R"(
define i64 @diamond(i64 %a, i64 %b) {
  %na = xor i64 %a, -1
  %nb = xor i64 %b, -1
  %t0 = and i64 %na, %b
  %t1 = and i64 %a, %nb
  %x = or i64 %t0, %t1
  %m = shl i64 %t0, 1
  %r = sub i64 %x, %m
  ret i64 %r
})";
    auto orig = karyo::LiftedModule::from_ir(ir_diamond, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir_diamond, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    auto* f = opt->module().getFunction("diamond");
    ASSERT_NE(f, nullptr);
    const uint32_t simplified = cobra::RunCobraOnFunction(*f, /*max_vars=*/16, /*min_ast_size=*/3, /*verify_smt=*/true);
    EXPECT_EQ(simplified, 1u);
    EXPECT_EQ(count_non_ret_insns(*f), 1u) << opt->to_ir_string();
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  {
    const char* ir_shared_sub = R"(
define i64 @shared_sub(i64 %x, i64 %y, ptr %out) {
  %xy = and i64 %x, %y
  store i64 %xy, ptr %out
  %xr = xor i64 %x, %y
  %sh = shl i64 %xy, 1
  %r = add i64 %xr, %sh
  ret i64 %r
})";
    auto orig = karyo::LiftedModule::from_ir(ir_shared_sub, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir_shared_sub, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    auto* f = opt->module().getFunction("shared_sub");
    ASSERT_NE(f, nullptr);
    const uint32_t simplified = cobra::RunCobraOnFunction(*f, /*max_vars=*/16, /*min_ast_size=*/4, /*verify_smt=*/true);
    EXPECT_EQ(simplified, 1u);
    // Original 5 ops (and, store, xor, shl, add) -> 3 ops (and, store, add).
    EXPECT_EQ(count_non_ret_insns(*f), 3u) << opt->to_ir_string();
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err;
  }

  // 3. Undef-duplication freeze guard: duplicating a possibly-undef leaf inserts one `freeze`
  //    instruction, whereas a `noundef` leaf emits zero `freeze` instructions.
  {
    const char* ir_maybe_undef = R"(
define i64 @f(i64 %x, i64 %y) {
  %t1 = or i64 %x, %y
  %t2 = xor i64 %x, %y
  %nx = xor i64 %x, -1
  %t3 = and i64 %nx, %y
  %m1 = mul i64 %t1, 3
  %m2 = mul i64 %t2, -2
  %m3 = mul i64 %t3, 2
  %s1 = add i64 %m1, %m2
  %s2 = add i64 %s1, %m3
  %r = sub i64 %s2, %y
  ret i64 %r
})";
    auto orig = karyo::LiftedModule::from_ir(ir_maybe_undef, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir_maybe_undef, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    auto* f = opt->module().getFunction("f");
    ASSERT_NE(f, nullptr);
    EXPECT_EQ(cobra::RunCobraOnFunction(*f, /*max_vars=*/16, /*min_ast_size=*/3, /*verify_smt=*/true), 1u);
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err;
    const std::string ir_out = opt->to_ir_string();
    EXPECT_NE(ir_out.find("freeze i64 %y"), std::string::npos) << ir_out;
    EXPECT_EQ(ir_out.find("freeze i64 %x"), std::string::npos) << ir_out;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_TRUE(eq.equivalent) << eq.reason;

    const char* ir_noundef = R"(
define i64 @f(i64 noundef %x, i64 noundef %y) {
  %t1 = or i64 %x, %y
  %t2 = xor i64 %x, %y
  %nx = xor i64 %x, -1
  %t3 = and i64 %nx, %y
  %m1 = mul i64 %t1, 3
  %m2 = mul i64 %t2, -2
  %m3 = mul i64 %t3, 2
  %s1 = add i64 %m1, %m2
  %s2 = add i64 %s1, %m3
  %r = sub i64 %s2, %y
  ret i64 %r
})";
    auto opt_nu = karyo::LiftedModule::from_ir(ir_noundef, karyo::Arch::X86_64);
    ASSERT_NE(opt_nu, nullptr);
    auto* f_nu = opt_nu->module().getFunction("f");
    ASSERT_NE(f_nu, nullptr);
    EXPECT_EQ(cobra::RunCobraOnFunction(*f_nu, /*max_vars=*/16, /*min_ast_size=*/3, /*verify_smt=*/true), 1u);
    EXPECT_EQ(opt_nu->to_ir_string().find("freeze"), std::string::npos) << opt_nu->to_ir_string();
  }

  // 4. `max_vars` and `max_exprs` enforcement.
  {
    const char* ir_3var = R"(
define i64 @f(i64 %x, i64 %y, i64 %z) {
  %a = xor i64 %x, %y
  %b = and i64 %x, %y
  %c = shl i64 %b, 1
  %xy = add i64 %a, %c
  %d = or i64 %xy, %z
  %e = and i64 %xy, %z
  %r = add i64 %d, %e
  ret i64 %r
})";
    auto opt2 = karyo::LiftedModule::from_ir(ir_3var, karyo::Arch::X86_64);
    ASSERT_NE(opt2, nullptr);
    auto* f2 = opt2->module().getFunction("f");
    ASSERT_NE(f2, nullptr);
    // With max_vars=2, outer 3-var root cannot collapse all 3 vars in one step, while
    // inner 2-var MBA (`%xy`) still simplifies cleanly.
    const uint32_t s2 = cobra::RunCobraOnFunction(*f2, /*max_vars=*/2, /*min_ast_size=*/3, /*verify_smt=*/true);
    EXPECT_GE(s2, 1u);
    EXPECT_LT(count_non_ret_insns(*f2), 7u) << opt2->to_ir_string();

    // max_vars=0 must do zero work.
    auto opt0 = karyo::LiftedModule::from_ir(ir_3var, karyo::Arch::X86_64);
    ASSERT_NE(opt0, nullptr);
    EXPECT_EQ(cobra::RunCobraOnFunction(*opt0->module().getFunction("f"), /*max_vars=*/0, /*min_ast_size=*/3,
                                        /*verify_smt=*/true),
              0u);

    // max_exprs=1 caps simplification to at most one processed root.
    const char* ir_two_mbas = R"(
define i64 @two(i64 %x, i64 %y, i64 %z, i64 %w) {
  %a1 = xor i64 %x, %y
  %b1 = and i64 %x, %y
  %c1 = shl i64 %b1, 1
  %m1 = add i64 %a1, %c1
  %a2 = xor i64 %z, %w
  %b2 = and i64 %z, %w
  %c2 = shl i64 %b2, 1
  %m2 = add i64 %a2, %c2
  %r = mul i64 %m1, %m2
  ret i64 %r
})";
    auto opt_cap1 = karyo::LiftedModule::from_ir(ir_two_mbas, karyo::Arch::X86_64);
    ASSERT_NE(opt_cap1, nullptr);
    EXPECT_LE(cobra::RunCobraOnFunction(*opt_cap1->module().getFunction("two"), /*max_vars=*/16, /*min_ast_size=*/3,
                                        /*verify_smt=*/true, /*total_timeout_ms=*/0, /*max_exprs=*/1),
              1u);
  }

  // 5. Positive transparent diamond-PHI MBA: redirected PHI must be included in dead-tree
  //    cost accounting so `%out` simplifies and dead arm instructions are not re-visited.
  {
    const char* ir_phi_mba = R"(
define i64 @phi_mba(i64 %x, i64 %y, i1 %c) {
entry:
  br i1 %c, label %arm0, label %arm1
arm0:
  %a0 = xor i64 %x, %y
  %b0 = and i64 %x, %y
  %c0 = shl i64 %b0, 1
  %r0 = add i64 %a0, %c0
  br label %join
arm1:
  %a1 = or i64 %x, %y
  %b1 = and i64 %x, %y
  %r1 = add i64 %a1, %b1
  br label %join
join:
  %p = phi i64 [ %r0, %arm0 ], [ %r1, %arm1 ]
  %out = add i64 %p, %x
  ret i64 %out
})";
    auto orig = karyo::LiftedModule::from_ir(ir_phi_mba, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir_phi_mba, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    auto* f = opt->module().getFunction("phi_mba");
    ASSERT_NE(f, nullptr);
    const uint32_t s = cobra::RunCobraOnFunction(*f, /*max_vars=*/16, /*min_ast_size=*/3, /*verify_smt=*/true);
    EXPECT_EQ(s, 1u);
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err;
    EXPECT_EQ(opt->to_ir_string().find("phi i64"), std::string::npos) << opt->to_ir_string();
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason;
    EXPECT_TRUE(eq.equivalent);
  }

  // 6. Narrowed trunc root with a `shl` whose constant shift >= target_bw (`8 >= 8`) must
  //    treat the shifted-out subtree as constant 0 without arity mismatch or dead-leaf pollution.
  {
    const char* ir_narrow_shl = R"(
define i8 @overshift_arity(i64 %x, i64 %y, i64 %z) {
  %a = xor i64 %x, %y
  %b = and i64 %x, %y
  %c = shl i64 %b, 1
  %m = add i64 %a, %c
  %z1 = add i64 %z, 1
  %z2 = add i64 %z1, 1
  %s = shl i64 %z2, 8
  %e = add i64 %m, %s
  %r = trunc i64 %e to i8
  ret i8 %r
})";
    auto orig = karyo::LiftedModule::from_ir(ir_narrow_shl, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir_narrow_shl, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    auto* f = opt->module().getFunction("overshift_arity");
    ASSERT_NE(f, nullptr);
    const uint32_t s = cobra::RunCobraOnFunction(*f, /*max_vars=*/2, /*min_ast_size=*/3, /*verify_smt=*/true);
    EXPECT_EQ(s, 1u);
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err;
    EXPECT_TRUE(f->getArg(2)->use_empty()) << opt->to_ir_string();
    EXPECT_EQ(opt->to_ir_string().find("shl i64"), std::string::npos) << opt->to_ir_string();
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason;
    EXPECT_TRUE(eq.equivalent);
  }
}

TEST(Phase5CobraMba, StratifiedZhouSiMBALinearMbaSolverAndGuards) {
  auto count_ops = [](const llvm::Function& F) -> unsigned {
    unsigned n = 0;
    for (const auto& BB : F) {
      for (const auto& I : BB) {
        if (!I.isTerminator()) ++n;
      }
    }
    return n;
  };

  struct PosCase {
    const char* name;
    const char* ir;
    unsigned max_expected_ops;
    bool run_smt;
  };
  const PosCase pos_cases[] = {
      {"add_xor_and",
       R"(
define i64 @f(i64 %x, i64 %y) {
  %a = xor i64 %x, %y
  %b = and i64 %x, %y
  %c = shl i64 %b, 1
  %r = add i64 %a, %c
  ret i64 %r
})",
       1, true},
      {"add_or_and",
       R"(
define i64 @f(i64 %x, i64 %y) {
  %a = or i64 %x, %y
  %b = and i64 %x, %y
  %r = add i64 %a, %b
  ret i64 %r
})",
       1, true},
      {"add_2or_sub_xor",
       R"(
define i64 @f(i64 %x, i64 %y) {
  %a = or i64 %x, %y
  %b = shl i64 %a, 1
  %c = xor i64 %x, %y
  %r = sub i64 %b, %c
  ret i64 %r
})",
       1, true},
      {"sub_xor_andnot",
       R"(
define i64 @f(i64 %x, i64 %y) {
  %nx = xor i64 %x, -1
  %a = and i64 %nx, %y
  %b = shl i64 %a, 1
  %c = xor i64 %x, %y
  %r = sub i64 %c, %b
  ret i64 %r
})",
       1, true},
      {"mba_coeff_obf_add_exact",
       R"(
define i64 @f(i64 %x, i64 %y) {
  %x1 = xor i64 %x, %y
  %a1 = and i64 %x, %y
  %o1 = or i64 %x, %y
  %t1 = mul i64 %x1, 3
  %t2 = mul i64 %a1, 6
  %t3 = mul i64 %o1, 2
  %t4 = mul i64 %a1, 2
  %s1 = add i64 %t1, %t2
  %s2 = sub i64 %s1, %t3
  %r = sub i64 %s2, %t4
  ret i64 %r
})",
       1, true},
      {"mba_coeff_obf_or_plus_y",
       R"(
define i64 @f(i64 %x, i64 %y) {
  %t1 = or i64 %x, %y
  %t2 = xor i64 %x, %y
  %nx = xor i64 %x, -1
  %t3 = and i64 %nx, %y
  %m1 = mul i64 %t1, 3
  %m2 = mul i64 %t2, -2
  %m3 = mul i64 %t3, 2
  %s1 = add i64 %m1, %m2
  %s2 = add i64 %s1, %m3
  %r = sub i64 %s2, %y
  ret i64 %r
})",
       3, true},
      {"mba_coeff_obf_or_plus_y_noundef",
       R"(
define i64 @f(i64 noundef %x, i64 noundef %y) {
  %t1 = or i64 %x, %y
  %t2 = xor i64 %x, %y
  %nx = xor i64 %x, -1
  %t3 = and i64 %nx, %y
  %m1 = mul i64 %t1, 3
  %m2 = mul i64 %t2, -2
  %m3 = mul i64 %t3, 2
  %s1 = add i64 %m1, %m2
  %s2 = add i64 %s1, %m3
  %r = sub i64 %s2, %y
  ret i64 %r
})",
       2, true},
      {"mba_3var_linear",
       R"(
define i64 @f(i64 %x, i64 %y, i64 %z) {
  %xy1 = xor i64 %x, %y
  %xy2 = and i64 %x, %y
  %xy3 = shl i64 %xy2, 1
  %xy = add i64 %xy1, %xy3
  %yz1 = xor i64 %y, %z
  %yz2 = and i64 %y, %z
  %yz3 = shl i64 %yz2, 1
  %yz = add i64 %yz1, %yz3
  %s = add i64 %xy, %yz
  %r = sub i64 %s, %y
  ret i64 %r
})",
       2, true},
      {"mba_4var_linear",
       R"(
define i64 @f(i64 %x, i64 %y, i64 %z, i64 %w) {
  %a = or i64 %x, %y
  %b = and i64 %x, %y
  %xy = add i64 %a, %b
  %nz = xor i64 %z, -1
  %c = and i64 %nz, %w
  %d = shl i64 %c, 1
  %e = xor i64 %z, %w
  %zw = sub i64 %e, %d
  %r = add i64 %xy, %zw
  ret i64 %r
})",
       3, true},
      {"shift_pull_out_const_add",
       R"(
define i64 @f(i64 %x) {
  %a = xor i64 %x, 305419896
  %s = shl i64 %x, 1
  %b = and i64 %s, 610839792
  %r = add i64 %a, %b
  ret i64 %r
})",
       1, true},
      {"xor_from_or_sub_and",
       R"(
define i64 @f(i64 %x, i64 %y) {
  %a = or i64 %x, %y
  %b = and i64 %x, %y
  %r = sub i64 %a, %b
  ret i64 %r
})",
       1, true},
      {"xor_from_add_sub_2and",
       R"(
define i64 @f(i64 %x, i64 %y) {
  %a = add i64 %x, %y
  %b = and i64 %x, %y
  %c = shl i64 %b, 1
  %r = sub i64 %a, %c
  ret i64 %r
})",
       1, true},
      {"negated_and_polarity",
       R"(
define i64 @f(i64 %x, i64 %y) {
  %a = or i64 %x, %y
  %nx = xor i64 %x, -1
  %ny = xor i64 %y, -1
  %b = or i64 %nx, %ny
  %c = and i64 %a, %b
  %d = xor i64 %a, %b
  %r = sub i64 %c, %d
  ret i64 %r
})",
       4, true},
      {"family3_3var_xor_mba",
       R"(
define i64 @f(i64 %x, i64 %y, i64 %z) {
  %xy_or = or i64 %x, %y
  %xy_and = and i64 %x, %y
  %xy = xor i64 %xy_or, %xy_and
  %xyz_or = or i64 %xy, %z
  %xyz_and = and i64 %xy, %z
  %r = sub i64 %xyz_or, %xyz_and
  ret i64 %r
})",
       2, true},
      {"overlap_peel_sum_sub_and",
       R"(
define i64 @f(i64 %x, i64 %y) {
  %sum = add i64 %x, %y
  %lo = and i64 %sum, 255
  %r = sub i64 %sum, %lo
  ret i64 %r
})",
       2, true},
      {"width_i8_linear_add",
       R"(
define i8 @f(i8 %x, i8 %y) {
  %a = xor i8 %x, %y
  %b = and i8 %x, %y
  %c = shl i8 %b, 1
  %r = add i8 %a, %c
  ret i8 %r
})",
       1, true},
      {"freeze_alias_j_lt_i_2leaf",
       R"(
define i64 @f(i64 %x) {
  %f = freeze i64 %x
  %a = xor i64 %x, %f
  %b = and i64 %x, %f
  %c = shl i64 %b, 1
  %r = add i64 %a, %c
  ret i64 %r
})",
       2, true},
      {"freeze_alias_j_lt_i_3leaf",
       R"(
define i64 @f(i64 %x, i64 %y) {
  %f = freeze i64 %x
  %a = xor i64 %x, %f
  %b = and i64 %x, %f
  %c = shl i64 %b, 1
  %s = add i64 %a, %c
  %r = add i64 %s, %y
  ret i64 %r
})",
       3, true},
      {"width_i128_linear_add",
       R"(
define i128 @f(i128 %x, i128 %y) {
  %a = xor i128 %x, %y
  %b = and i128 %x, %y
  %c = shl i128 %b, 1
  %r = add i128 %a, %c
  ret i128 %r
})",
       1, false},
  };

  for (const auto& tc : pos_cases) {
    auto orig = karyo::LiftedModule::from_ir(tc.ir, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(tc.ir, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr) << tc.name;
    ASSERT_NE(opt, nullptr) << tc.name;
    EXPECT_GT(karyo::passes::simplify_mba(opt->module()), 0u) << tc.name << "\n" << opt->to_ir_string();
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << tc.name << ": " << err << "\n" << opt->to_ir_string();
    auto* f = opt->module().getFunction("f");
    ASSERT_NE(f, nullptr) << tc.name;
    EXPECT_LE(count_ops(*f), tc.max_expected_ops) << tc.name << "\n" << opt->to_ir_string();
    if (tc.run_smt) {
      karyo::EquivOptions eq_opts;
      eq_opts.timeout_ms = 5000;
      auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
      EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << tc.name << ": " << eq.reason << "\n" << opt->to_ir_string();
      EXPECT_TRUE(eq.equivalent) << tc.name << "\n" << opt->to_ir_string();
    }
  }

  // Adversarial negative cases: must NEVER miscompile on unstratified expressions,
  // overshifts, escaping `undef` intermediates, `freeze` poison flags, or repeated operands.
  {
    // Unstratified: `(x + x) & x` equals 0 on {0,1} yet equals 2 at x = 3.
    // Even if `add %x, %x` is canonicalized to `mul %x, 2`, `%r` must stay SMT-equivalent.
    {
      const char* ir = R"(
define i64 @unstrat_add_in_and(i64 %x) {
  %dbl = add i64 %x, %x
  %r = and i64 %dbl, %x
  ret i64 %r
})";
      auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
      auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
      ASSERT_NE(orig, nullptr);
      ASSERT_NE(opt, nullptr);
      karyo::passes::simplify_mba(opt->module());
      std::string err;
      ASSERT_TRUE(opt->verify(&err)) << err;
      EXPECT_EQ(opt->to_ir_string().find("ret i64 0"), std::string::npos) << opt->to_ir_string();
      auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
      EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason;
      EXPECT_TRUE(eq.equivalent);
    }

    const char* neg_cases[] = {
        // Unstratified: `((x << 1) ^ x) - x` matches `2*x` on {0,1} yet equals 2 != 6 at x = 3.
        R"(
define i64 @unstrat_shl_in_xor(i64 %x) {
  %s = shl i64 %x, 1
  %a = xor i64 %s, %x
  %r = sub i64 %a, %x
  ret i64 %r
})",
        // Overshift: `shl i8 %x, 8` is poison; must not be treated as a valid shift_k = 8.
        R"(
define i8 @overshift_i8(i8 %x) {
  %s = shl i8 %x, 8
  %a = and i8 %s, 2
  %b = xor i8 %x, 1
  %r = add i8 %b, %a
  ret i8 %r
})",
        // Escaping intermediate on non-`noundef` leaf: `%a = xor %x, %y` escapes so `%r` must not
        // break `undef` correlation between `%a` and `%r`.
        R"(
define { i64, i64 } @escaping_undef_cone(i64 %x, i64 %y) {
  %a = xor i64 %x, %y
  %b = and i64 %x, %y
  %c = shl i64 %b, 1
  %r = add i64 %a, %c
  %p0 = insertvalue { i64, i64 } poison, i64 %r, 0
  %p1 = insertvalue { i64, i64 } %p0, i64 %a, 1
  ret { i64, i64 } %p1
})",
        // Poison-flagged `is_not_of` leaf inside a `freeze` cone must not be dropped.
        R"(
define i64 @freeze_poison_is_not_of(i64 %x) {
  %a = add nsw i64 %x, 10
  %b = sub i64 -11, %x
  %m = and i64 %a, 255
  %s = add i64 %m, %b
  %fr = freeze i64 %s
  ret i64 %fr
})",
        // Bare non-`noundef` leaf replacement must NOT fold when single use is in another block/loop.
        R"(
define i64 @bare_leaf_loop_use(i64 %x) {
entry:
  %a = and i64 %x, 1
  %b = and i64 %x, -2
  %r = add i64 %a, %b
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %next, %loop ]
  %next = xor i64 %acc, %r
  %inc = add i32 %i, 1
  %cond = icmp eq i32 %inc, 2
  br i1 %cond, label %exit, label %loop
exit:
  ret i64 %next
})",
    };
    for (const char* ir : neg_cases) {
      auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
      auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
      ASSERT_NE(orig, nullptr);
      ASSERT_NE(opt, nullptr);
      EXPECT_EQ(karyo::passes::simplify_mba(opt->module()), 0u) << opt->to_ir_string();
      std::string err;
      ASSERT_TRUE(opt->verify(&err)) << err;
    }

    // Cross-block cone boundary: preheader `%c = xor i64 %x, 12345` MUST stay in `entry:`
    // (never sunk into `%loop` or collapsed via `%r -> 0`), while `%t = (%c ^ %e) ^ %e`
    // soundly folds in `%loop` to the loop-invariant preheader value `%c`.
    {
      const char* ir = R"(
define i64 @bijective_hoisted_child_loop(i64 %x) {
entry:
  %c = xor i64 %x, 12345
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %next, %loop ]
  %e = xor i64 %x, 12345
  %r = xor i64 %c, %e
  %t = xor i64 %r, %e
  %next = xor i64 %acc, %t
  %inc = add i32 %i, 1
  %cond = icmp eq i32 %inc, 2
  br i1 %cond, label %exit, label %loop
exit:
  ret i64 %next
})";
      auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
      ASSERT_NE(opt, nullptr);
      karyo::passes::simplify_mba(opt->module());
      std::string err;
      ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
      const std::string out = opt->to_ir_string();
      const auto pos_entry = out.find("entry:");
      const auto pos_loop = out.find("loop:");
      const auto pos_c = out.find("%c = xor i64 %x, 12345");
      ASSERT_NE(pos_entry, std::string::npos);
      ASSERT_NE(pos_loop, std::string::npos);
      EXPECT_NE(pos_c, std::string::npos) << out;
      EXPECT_GT(pos_c, pos_entry) << out;
      EXPECT_LT(pos_c, pos_loop) << out;
      EXPECT_NE(out.find("%next = xor i64 %acc, %c"), std::string::npos) << out;
    }

    // FreezeInst leaf aliasing must NOT blind the escaping-intermediate `undef` guard:
    // `%a = xor %f, %x` must be peeled so `%r` keeps adding `%a` (preserving LSB parity
    // between `%r` and `%a` under `%x = undef`) rather than collapsing `%r` to `shl %f, 1`.
    {
      const char* ir = R"(
define { i64, i64 } @freeze_alias_escaping_undef(i64 %x) {
  %f = freeze i64 %x
  %a = xor i64 %f, %x
  %b = and i64 %f, %x
  %c = shl i64 %b, 1
  %r = add i64 %a, %c
  %p0 = insertvalue { i64, i64 } poison, i64 %r, 0
  %p1 = insertvalue { i64, i64 } %p0, i64 %a, 1
  ret { i64, i64 } %p1
})";
      auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
      ASSERT_NE(opt, nullptr);
      karyo::passes::simplify_mba(opt->module());
      std::string err;
      ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
      const std::string out = opt->to_ir_string();
      EXPECT_NE(out.find("%a = xor i64 %f, %x"), std::string::npos) << out;
      EXPECT_NE(out.find("add i64 %a,"), std::string::npos) << out;
    }
  }

  // Regression: repeated operands in `@llvm.fshl(%x, %x, 53)` must not double-free in `maybe_dead`.
  {
    const char* ir_fshl = R"(
define i64 @fshl_repeated_op(i64 noundef %a) {
entry:
  %x = call i64 @llvm.fshl.i64(i64 %a, i64 %a, i64 11)
  %y = call i64 @llvm.fshl.i64(i64 %x, i64 %x, i64 53)
  ret i64 %y
}
declare i64 @llvm.fshl.i64(i64, i64, i64)
)";
    auto orig = karyo::LiftedModule::from_ir(ir_fshl, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir_fshl, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GT(karyo::passes::simplify_mba(opt->module()), 0u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    EXPECT_NE(opt->to_ir_string().find("ret i64 %a"), std::string::npos) << opt->to_ir_string();
  }
}

TEST(MbaSimplifyTest, CrossWidthZextToSextIdentity) {
  struct PosCase {
    const char* name;
    const char* ir;
    const char* expected_sub;
  };
  const PosCase pos_cases[] = {
      {"i8_to_i64_shl_and",
       R"(
define i64 @f(i8 %x) {
  %zx = zext i8 %x to i64
  %sh = shl i64 %zx, 1
  %m = and i64 %sh, 256
  %r = sub i64 %zx, %m
  ret i64 %r
})",
       "sext i8 %x to i64"},
      {"i16_to_i64_and_shl",
       R"(
define i64 @f(i16 %x) {
  %zx = zext i16 %x to i64
  %a = and i64 %zx, 32768
  %m = shl i64 %a, 1
  %r = sub i64 %zx, %m
  ret i64 %r
})",
       "sext i16 %x to i64"},
      {"i32_to_i64_add_base_sub_narrow_and",
       R"(
define i64 @f(i64 %base, i32 %x) {
  %zx = zext i32 %x to i64
  %sum = add i64 %base, %zx
  %sb = and i32 %x, -2147483648
  %zsb = zext i32 %sb to i64
  %m = mul i64 %zsb, 2
  %r = sub i64 %sum, %m
  ret i64 %r
})",
       "sext i32 %x to i64"},
      {"i8_to_i64_add_of_sub_base_and_self_add",
       R"(
define i64 @f(i64 %base, i8 %x) {
  %zx = zext i8 %x to i64
  %dbl = add i64 %zx, %zx
  %m = and i64 %dbl, 256
  %s = sub i64 %base, %m
  %r = add i64 %s, %zx
  ret i64 %r
})",
       "sext i8 %x to i64"},
      {"i1_to_i64_shl_and",
       R"(
define i64 @f(i1 %x) {
  %zx = zext i1 %x to i64
  %sh = shl i64 %zx, 1
  %m = and i64 %sh, 2
  %r = sub i64 %zx, %m
  ret i64 %r
})",
       "sext i1 %x to i64"},
  };

  for (const auto& tc : pos_cases) {
    auto orig = karyo::LiftedModule::from_ir(tc.ir, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(tc.ir, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr) << tc.name;
    ASSERT_NE(opt, nullptr) << tc.name;
    EXPECT_GT(karyo::passes::simplify_mba(opt->module()), 0u) << tc.name << "\n" << opt->to_ir_string();
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << tc.name << ": " << err << "\n" << opt->to_ir_string();
    EXPECT_NE(opt->to_ir_string().find(tc.expected_sub), std::string::npos) << tc.name << "\n" << opt->to_ir_string();
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 5000;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << tc.name << ": " << eq.reason;
    EXPECT_TRUE(eq.equivalent) << tc.name;
  }

  // Adversarial negative cases:
  // 1. Escaping `%zx` on non-`noundef` `%x` must NOT fold (breaks undef correlation).
  // 2. `zext nneg` inside `freeze` cone must NOT drop poison flag.
  // 3. Wrong bitmask (`128` instead of `256` for `i8`) must NOT fold.
  const char* neg_cases[] = {
      R"(
define { i64, i64 } @escaping_zext_undef(i8 %x) {
  %zx = zext i8 %x to i64
  %sh = shl i64 %zx, 1
  %m = and i64 %sh, 256
  %r = sub i64 %zx, %m
  %p0 = insertvalue { i64, i64 } poison, i64 %r, 0
  %p1 = insertvalue { i64, i64 } %p0, i64 %zx, 1
  ret { i64, i64 } %p1
})",
      R"(
define i64 @zext_nneg_freeze(i8 %x) {
  %zx = zext nneg i8 %x to i64
  %sh = shl i64 %zx, 1
  %m = and i64 %sh, 256
  %r = sub i64 %zx, %m
  %fr = freeze i64 %r
  ret i64 %fr
})",
      R"(
define i64 @wrong_mask(i8 %x) {
  %zx = zext i8 %x to i64
  %sh = shl i64 %zx, 1
  %m = and i64 %sh, 128
  %r = sub i64 %zx, %m
  ret i64 %r
})",
      // Escaping `%mid` on non-`noundef` `%base` must NOT duplicate `%base` read.
      R"(
define { i64, i64 } @escaping_mid_undef_base(i8 noundef %x, i64 %base) {
  %zx = zext i8 %x to i64
  %mid = add i64 %base, %zx
  %sh = shl i64 %zx, 1
  %m = and i64 %sh, 256
  %r = sub i64 %mid, %m
  %p0 = insertvalue { i64, i64 } poison, i64 %mid, 0
  %p1 = insertvalue { i64, i64 } %p0, i64 %r, 1
  ret { i64, i64 } %p1
})",
      // `base == %zx` on non-`noundef` `%x` must NOT keep `%zx` alive beside a fresh `sext %x`.
      R"(
define i64 @base_is_zx_undef(i8 %x) {
  %zx = zext i8 %x to i64
  %mid = add i64 %zx, %zx
  %sh = shl i64 %zx, 1
  %m = and i64 %sh, 256
  %r = sub i64 %mid, %m
  ret i64 %r
})",
  };
  for (const char* ir : neg_cases) {
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    karyo::passes::simplify_mba(opt->module());
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err;
    const std::string out = opt->to_ir_string();
    EXPECT_EQ(out.find("sext"), std::string::npos) << out;
    if (out.find("@zext_nneg_freeze") != std::string::npos) {
      EXPECT_NE(out.find("zext nneg i8 %x to i64"), std::string::npos) << out;
    }
    if (out.find("@wrong_mask") != std::string::npos) {
      auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
      EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason;
      EXPECT_TRUE(eq.equivalent) << out;
    }
  }
}
