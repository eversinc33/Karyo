#include <gtest/gtest.h>
#include <karyo/concolic_explorer.hpp>
#include <karyo/disasm.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/sleigh_engine.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>
#include <karyo/z3_engine.hpp>

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Instructions.h>
#include <opcodes.hh>

TEST(SleighLLVMTest, MBACollapsesToSingleAddAndEmitsCoff) {
  // Classic linear MBA obfuscation for (rcx + rdx):
  //   rax = (rcx ^ rdx) + 2 * (rcx & rdx)
  // x86-64 bytes:
  //   mov rax, rcx         (48 89 c8)
  //   xor rax, rdx         (48 31 d0)
  //   mov r10, rcx         (49 89 ca)
  //   and r10, rdx         (49 21 d2)
  //   shl r10, 1           (49 d1 e2)
  //   add rax, r10         (4c 01 d0)
  //   ret                  (c3)
  std::vector<uint8_t> mba_add = {
      0x48, 0x89, 0xC8, 0x48, 0x31, 0xD0, 0x49, 0x89, 0xCA, 0x49, 0x21, 0xD2, 0x49, 0xD1, 0xE2, 0x4C, 0x01, 0xD0, 0xC3,
  };

  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, mba_add, karyo::MemoryMutability::Constant);

  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(ov, 0x140001000ULL);

  karyo::LLVMLifter lifter(karyo::Arch::X86_64);

  // 1. Compare raw IR with dead-flag elimination off vs on
  karyo::LiftOptions no_opt_no_dfe;
  no_opt_no_dfe.eliminate_dead_flags = false;
  no_opt_no_dfe.promote_registers = false;
  no_opt_no_dfe.fold_overlay_constants = false;
  no_opt_no_dfe.opt_pipeline = "";
  auto raw_all = lifter.lift_cfg(cfg, ov, "mba_raw", no_opt_no_dfe);

  karyo::LiftOptions no_opt_with_dfe = no_opt_no_dfe;
  no_opt_with_dfe.eliminate_dead_flags = true;
  auto raw_dfe = lifter.lift_cfg(cfg, ov, "mba_dfe", no_opt_with_dfe);
  EXPECT_LT(raw_dfe->metrics().insn_count, raw_all->metrics().insn_count);

  // 2. Lift with Karyo's MBA simplifier + LLVM O2: (a ^ b) + 2*(a & b) -> add i64 %rcx, %rdx
  karyo::LiftOptions opt;
  opt.opt_pipeline = "default<O2>,mba_simplify,default<O2>";
  auto clean = lifter.lift_cfg(cfg, ov, "mba_clean", opt);

  std::string err;
  EXPECT_TRUE(clean->verify(&err)) << err;
  std::string ir = clean->to_ir_string();
  EXPECT_NE(ir.find("add i64"), std::string::npos) << ir;
  EXPECT_EQ(ir.find("xor"), std::string::npos) << ir;
  EXPECT_EQ(clean->metrics().block_count, 1u);
  EXPECT_EQ(clean->metrics().insn_count, 2u) << ir;  // literally: add + ret!

  // 3. Emit Windows AMD64 COFF .obj
  auto coff = clean->emit_coff_object();
  ASSERT_GT(coff.size(), 64u);
  uint16_t machine = static_cast<uint16_t>(coff[0]) | (static_cast<uint16_t>(coff[1]) << 8);
  EXPECT_EQ(machine, 0x8664u);  // IMAGE_FILE_MACHINE_AMD64
}

TEST(SleighLLVMTest, OverlayConstantFoldingEliminatesMemoryLoad) {
  // x86-64 function at 0x140001000 reading a constant 64-bit key from 0x140002000 via RIP-relative:
  //   0x140001000: mov rax, [rip + 0xff9]  -> target = 0x140001007 + 0xff9 = 0x140002000
  //                (48 8b 05 f9 0f 00 00)
  //   0x140001007: xor rax, rcx            (48 31 c8)
  //   0x14000100a: ret                     (c3)
  std::vector<uint8_t> code = {
      0x48, 0x8B, 0x05, 0xF9, 0x0F, 0x00, 0x00, 0x48, 0x31, 0xC8, 0xC3,
  };
  // Constant key 0x1122334455667788 at 0x140002000
  std::vector<uint8_t> key = {0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11};

  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant, ".text");
  ov.add_region(0x140002000ULL, key, karyo::MemoryMutability::Constant, "vm_key");

  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(ov, 0x140001000ULL);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);

  karyo::LiftOptions opts;
  opts.fold_overlay_constants = true;
  opts.opt_pipeline = "mem2reg,instcombine,dce";
  auto mod = lifter.lift_cfg(cfg, ov, "xor_const_key", opts);

  std::string err;
  ASSERT_TRUE(mod->verify(&err)) << err;
  EXPECT_EQ(mod->metrics().load_count, 0u) << mod->to_ir_string();
  // 0x1122334455667788 == 1234605616436508552 decimal
  EXPECT_NE(mod->to_ir_string().find("1234605616436508552"), std::string::npos) << mod->to_ir_string();
}

TEST(SleighLLVMTest, X86_32BitLiftAndCoffEmit) {
  // x86-32: mov eax, ecx; add eax, edx; ret
  std::vector<uint8_t> code = {0x89, 0xC8, 0x01, 0xD0, 0xC3};
  karyo::OverlayMap ov;
  ov.add_region(0x00401000ULL, code, karyo::MemoryMutability::Constant);

  karyo::Disassembler dis(karyo::Arch::X86);
  auto cfg = dis.build_cfg(ov, 0x00401000ULL);
  karyo::LLVMLifter lifter(karyo::Arch::X86);
  auto mod = lifter.lift_cfg(cfg, ov, "add32");

  std::string err;
  ASSERT_TRUE(mod->verify(&err)) << err;
  auto coff = mod->emit_coff_object();
  ASSERT_GT(coff.size(), 64u);
  uint16_t machine = static_cast<uint16_t>(coff[0]) | (static_cast<uint16_t>(coff[1]) << 8);
  EXPECT_EQ(machine, 0x014Cu);  // IMAGE_FILE_MACHINE_I386
}

TEST(SleighLLVMTest, BitscanNormalizationEliminatesIntraInsnLoops) {
  karyo::SleighEngine sleigh(karyo::Arch::X86_64);
  const std::vector<std::pair<std::string, std::vector<uint8_t>>> cases = {
      {"bsf64", {0x48, 0x0F, 0xBC, 0xC1}},
      {"bsf32", {0x0F, 0xBC, 0xC1}},
      {"bsf16", {0x66, 0x0F, 0xBC, 0xC1}},
      {"bsr64", {0x48, 0x0F, 0xBD, 0xC1}},
      {"bsr32", {0x0F, 0xBD, 0xC1}},
      {"bsr16", {0x66, 0x0F, 0xBD, 0xC1}},
      {"tzcnt64", {0xF3, 0x48, 0x0F, 0xBC, 0xC1}},
      {"tzcnt32", {0xF3, 0x0F, 0xBC, 0xC1}},
      {"tzcnt16", {0x66, 0xF3, 0x0F, 0xBC, 0xC1}},
  };
  for (const auto& [name, bytes] : cases) {
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, bytes, karyo::MemoryMutability::Constant);
    auto insn = sleigh.lift_insn(ov, 0x140001000ULL);
    bool has_branch = false;
    bool has_lzcount = false;
    std::ostringstream dump;
    for (size_t i = 0; i < insn.ops.size(); ++i) {
      const auto& op = insn.ops[i];
      const char* nm = karyo::SleighEngine::opcode_name(op.opcode);
      if (std::string(nm) == "BRANCH" || std::string(nm) == "CBRANCH") has_branch = true;
      if (std::string(nm) == "LZCOUNT") has_lzcount = true;
      dump << "  " << i << ": " << nm;
      if (op.output) {
        dump << " out=(" << static_cast<int>(op.output->space) << ":" << std::hex << op.output->offset << ":"
             << std::dec << op.output->size << ")";
      }
      for (const auto& in : op.inputs) {
        dump << " in=(" << static_cast<int>(in.space) << ":" << std::hex << in.offset << ":" << std::dec << in.size
             << ")";
      }
      dump << "\n";
    }
    EXPECT_FALSE(has_branch) << name << " still has intra-insn branch:\n" << dump.str();
    EXPECT_TRUE(has_lzcount) << name << " missing LZCOUNT:\n" << dump.str();
  }
}

TEST(SleighLLVMTest, X64SubRegister32BitWriteZeroExtendsWhile8And16BitPreserve) {
  // x86-64: `xchg [rsp], eax` writes a 4-byte EAX register varnode in SLEIGH without an
  // explicit ZEXT to RAX. Architectural x86-64 semantics require zeroing bits [32, 64) of RAX.
  //   mov rax, rcx                      (48 89 c8)
  //   mov dword ptr [rsp], 0x12345678   (c7 04 24 78 56 34 12)
  //   xchg [rsp], eax                   (87 04 24)
  //   ret                               (c3)
  std::vector<uint8_t> xchg32_code = {
      0x48, 0x89, 0xC8, 0xC7, 0x04, 0x24, 0x78, 0x56, 0x34, 0x12, 0x87, 0x04, 0x24, 0xC3,
  };

  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, xchg32_code, karyo::MemoryMutability::Constant);

  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::LiftOptions opts;
  opts.opt_pipeline = "default<O2>";
  auto lifted = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "xchg32_zext", opts);

  std::string err;
  ASSERT_TRUE(lifted->verify(&err)) << err;
  std::string ir = lifted->to_ir_string();
  // After O2, RAX must be the zero-extended 32-bit value 0x12345678 (305419896),
  // with zero dependence on upper 32 bits of %rcx (no `and i64 %rcx, -4294967296`).
  EXPECT_NE(ir.find("ret i64 305419896"), std::string::npos)
      << "32-bit GPR write failed to zero-extend RAX upper 32 bits:\n"
      << ir;
  EXPECT_EQ(ir.find("-4294967296"), std::string::npos) << "32-bit GPR write preserved upper 32 bits of RAX:\n" << ir;

  // Also verify pure register 32-bit write (`mov rax, rcx; add eax, edx; ret`) end-to-end via Z3.
  std::vector<uint8_t> add32_code = {0x48, 0x89, 0xC8, 0x01, 0xD0, 0xC3};
  karyo::OverlayMap ov_add32;
  ov_add32.add_region(0x140001800ULL, add32_code, karyo::MemoryMutability::Constant);
  auto lifted_add32 = lifter.lift_cfg(dis.build_cfg(ov_add32, 0x140001800ULL), ov_add32, "add32_zext", opts);
  ASSERT_TRUE(lifted_add32->verify(&err)) << err;

  auto expected_add32 = karyo::LiftedModule::from_ir(R"(
    define i64 @expected_add32(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
      %a = trunc i64 %rcx to i32
      %b = trunc i64 %rdx to i32
      %s = add i32 %a, %b
      %z = zext i32 %s to i64
      ret i64 %z
    }
  )",
                                                     karyo::Arch::X86_64);
  ASSERT_NE(expected_add32, nullptr);
  auto proof_add32 = karyo::Z3Engine::verify_equiv(*lifted_add32, *expected_add32);
  EXPECT_TRUE(proof_add32.equivalent) << "32-bit add failed to zero-extend RAX: " << proof_add32.reason;

  // Contrast: 8-bit (`mov al, dl`) and 16-bit (`mov ax, dx`) writes MUST preserve upper bits.
  //   mov rax, rcx   (48 89 c8)
  //   mov al, dl     (88 d0)
  //   ret            (c3)
  std::vector<uint8_t> mov8_code = {0x48, 0x89, 0xC8, 0x88, 0xD0, 0xC3};
  karyo::OverlayMap ov8;
  ov8.add_region(0x140002000ULL, mov8_code, karyo::MemoryMutability::Constant);
  auto lifted8 = lifter.lift_cfg(dis.build_cfg(ov8, 0x140002000ULL), ov8, "mov8_preserve", opts);
  ASSERT_TRUE(lifted8->verify(&err)) << err;

  auto expected8 = karyo::LiftedModule::from_ir(R"(
    define i64 @expected8(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
      %hi = and i64 %rcx, -256
      %lo = and i64 %rdx, 255
      %res = or i64 %hi, %lo
      ret i64 %res
    }
  )",
                                                karyo::Arch::X86_64);
  auto proof8 = karyo::Z3Engine::verify_equiv(*lifted8, *expected8);
  EXPECT_TRUE(proof8.equivalent) << "8-bit GPR write did not preserve upper bits: " << proof8.reason;

  //   mov rax, rcx   (48 89 c8)
  //   mov ax, dx     (66 89 d0)
  //   ret            (c3)
  std::vector<uint8_t> mov16_code = {0x48, 0x89, 0xC8, 0x66, 0x89, 0xD0, 0xC3};
  karyo::OverlayMap ov16;
  ov16.add_region(0x140003000ULL, mov16_code, karyo::MemoryMutability::Constant);
  auto lifted16 = lifter.lift_cfg(dis.build_cfg(ov16, 0x140003000ULL), ov16, "mov16_preserve", opts);
  ASSERT_TRUE(lifted16->verify(&err)) << err;

  auto expected16 = karyo::LiftedModule::from_ir(R"(
    define i64 @expected16(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
      %hi = and i64 %rcx, -65536
      %lo = and i64 %rdx, 65535
      %res = or i64 %hi, %lo
      ret i64 %res
    }
  )",
                                                 karyo::Arch::X86_64);
  auto proof16 = karyo::Z3Engine::verify_equiv(*lifted16, *expected16);
  EXPECT_TRUE(proof16.equivalent) << "16-bit GPR write did not preserve upper bits: " << proof16.reason;
}

TEST(SleighLLVMTest, PCodeLoweringPieceMasksLowOperandAndHandlesShifts) {
  auto lifted = std::make_unique<karyo::LiftedModule>(karyo::Arch::X86_64, "piece_test", 0x140001000ULL);
  auto& ctx = lifted->context();
  auto& mod = lifted->module();
  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  auto* i32_ty = llvm::Type::getInt32Ty(ctx);
  auto* i16_ty = llvm::Type::getInt16Ty(ctx);
  auto* fn_ty = llvm::FunctionType::get(i64_ty, {i64_ty, i64_ty, i64_ty, i64_ty}, false);
  auto* fn = llvm::Function::Create(fn_ty, llvm::Function::ExternalLinkage, "piece_test", mod);
  fn->getArg(0)->setName("rcx");
  fn->getArg(1)->setName("rdx");
  fn->getArg(2)->setName("r8");
  fn->getArg(3)->setName("r9");

  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> builder(bb);

  // CPUI_PIECE with hi = i16(rcx), lo = i32(rdx) (wider than aux_bytes = 2!), out_bytes = 4.
  // Upper 16 bits of lo MUST be masked off so they do not bleed into hi.
  llvm::Value* hi = builder.CreateTrunc(fn->getArg(0), i16_ty);
  llvm::Value* lo = builder.CreateTrunc(fn->getArg(1), i32_ty);
  llvm::Value* pieced = karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_PIECE), {hi, lo},
                                                   /*out_bytes=*/4, /*aux_bytes=*/2);
  ASSERT_NE(pieced, nullptr);
  builder.CreateRet(builder.CreateZExt(pieced, i64_ty));

  std::string err;
  ASSERT_TRUE(lifted->verify(&err)) << err;

  auto expected = karyo::LiftedModule::from_ir(R"(
    define i64 @expected_piece(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
      %hi16 = and i64 %rcx, 65535
      %hi_sh = shl i64 %hi16, 16
      %lo16 = and i64 %rdx, 65535
      %res = or i64 %hi_sh, %lo16
      ret i64 %res
    }
  )",
                                               karyo::Arch::X86_64);
  ASSERT_NE(expected, nullptr);

  auto proof = karyo::Z3Engine::verify_equiv(*lifted, *expected);
  EXPECT_TRUE(proof.equivalent) << "CPUI_PIECE failed to mask low operand: " << proof.reason << "\nIR:\n"
                                << lifted->to_ir_string();
}

TEST(SleighLLVMTest, Z3NonByteMultipleStoreLoadRoundTripMatchesConcrete) {
  auto mod_store = karyo::LiftedModule::from_ir(R"(
    define i64 @store_load_i12(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
      %slot = alloca i16, align 2
      store i16 0, ptr %slot, align 2
      %v12 = trunc i64 %rcx to i12
      store i12 %v12, ptr %slot, align 2
      %ld12 = load i12, ptr %slot, align 2
      %res = zext i12 %ld12 to i64
      ret i64 %res
    }
  )",
                                                karyo::Arch::X86_64);
  ASSERT_NE(mod_store, nullptr);

  auto mod_ref = karyo::LiftedModule::from_ir(R"(
    define i64 @ref_i12(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
      %res = and i64 %rcx, 4095
      ret i64 %res
    }
  )",
                                              karyo::Arch::X86_64);
  ASSERT_NE(mod_ref, nullptr);

  auto proof = karyo::Z3Engine::verify_equiv(*mod_store, *mod_ref);
  EXPECT_TRUE(proof.equivalent) << "Non-byte-multiple i12 store/load disagreed in Z3Engine: " << proof.reason;
}

TEST(SleighLLVMTest, SharedX86SemanticsPredicatesAndEvaluators) {
  // 1. Sub-register write policy
  EXPECT_TRUE(karyo::is_x64_gpr_offset(0x00));     // RAX
  EXPECT_TRUE(karyo::is_x64_gpr_offset(0xB8));     // R15
  EXPECT_FALSE(karyo::is_x64_gpr_offset(0x200));   // CF flag
  EXPECT_FALSE(karyo::is_x64_gpr_offset(0x1200));  // YMM0

  auto p_full = karyo::plan_subreg_write(karyo::Arch::X86_64, true, 8, 0, 8);
  EXPECT_EQ(p_full.policy, karyo::SubRegWritePolicy::FullReplace);

  auto p_zext = karyo::plan_subreg_write(karyo::Arch::X86_64, true, 8, 0, 4);
  EXPECT_EQ(p_zext.policy, karyo::SubRegWritePolicy::ZeroExtendFull);
  EXPECT_EQ(p_zext.zero_hi_byte_offset, 4u);
  EXPECT_EQ(p_zext.zero_hi_bytes, 4u);

  auto p_pres8 = karyo::plan_subreg_write(karyo::Arch::X86_64, true, 8, 0, 1);
  EXPECT_EQ(p_pres8.policy, karyo::SubRegWritePolicy::PreserveOuter);
  auto p_pres_ah = karyo::plan_subreg_write(karyo::Arch::X86_64, true, 8, 1, 1);
  EXPECT_EQ(p_pres_ah.policy, karyo::SubRegWritePolicy::PreserveOuter);
  EXPECT_EQ(p_pres_ah.bit_shift, 8u);
  auto p_pres_vec = karyo::plan_subreg_write(karyo::Arch::X86_64, false, 16, 0, 4);
  EXPECT_EQ(p_pres_vec.policy, karyo::SubRegWritePolicy::PreserveOuter);

  // 2. Shift count masks, range checks, and P-Code shift evaluators
  EXPECT_EQ(karyo::x86_shift_count_mask(64), 0x3FULL);
  EXPECT_EQ(karyo::x86_shift_count_mask(32), 0x1FULL);
  EXPECT_EQ(karyo::x86_shift_count_mask(16), 0x1FULL);
  EXPECT_EQ(karyo::x86_shift_count_mask(8), 0x1FULL);
  EXPECT_TRUE(karyo::is_shift_count_defined(31u, 32u));
  EXPECT_FALSE(karyo::is_shift_count_defined(32u, 32u));
  EXPECT_EQ(karyo::clamped_ashr_count(40u, 32u), 31u);

  EXPECT_EQ(karyo::eval_pcode_shl(llvm::APInt(32, 0x12345678u), llvm::APInt(32, 32u)), llvm::APInt(32, 0u));
  EXPECT_EQ(karyo::eval_pcode_lshr(llvm::APInt(32, 0x80000000u), llvm::APInt(32, 32u)), llvm::APInt(32, 0u));
  EXPECT_EQ(karyo::eval_pcode_ashr(llvm::APInt(32, 0x80000000u), llvm::APInt(32, 32u)), llvm::APInt::getAllOnes(32));
  EXPECT_EQ(karyo::eval_pcode_ashr(llvm::APInt(32, 0x7FFFFFFFu), llvm::APInt(32, 32u)), llvm::APInt(32, 0u));

  // CPUI_PIECE concrete low-operand masking
  EXPECT_EQ(karyo::eval_pcode_piece(llvm::APInt(16, 0x5678u), llvm::APInt(32, 0xDEAD1234u), 32u, 16u),
            llvm::APInt(32, 0x56781234u));
  EXPECT_EQ(karyo::eval_pcode_piece(llvm::APInt(32, 0xAAAAAAAAu), llvm::APInt(32, 0x12345678u), 32u, 32u),
            llvm::APInt(32, 0x12345678u));

  // 3. Division/remainder definedness predicates
  EXPECT_FALSE(karyo::is_udiv_defined(0u, 32u));
  EXPECT_TRUE(karyo::is_udiv_defined(1u, 32u));
  EXPECT_FALSE(karyo::is_sdiv_defined(0x80000000ULL, 0xFFFFFFFFULL, 32u));
  EXPECT_TRUE(karyo::is_sdiv_defined(0x80000000ULL, 0xFFFFFFFEULL, 32u));
  EXPECT_FALSE(karyo::is_sdiv_defined(llvm::APInt::getSignedMinValue(64), llvm::APInt::getAllOnes(64)));
  EXPECT_FALSE(karyo::is_sdiv_defined(llvm::APInt(64, 42), llvm::APInt(64, 0)));
  EXPECT_TRUE(karyo::is_sdiv_defined(llvm::APInt(64, 42), llvm::APInt(64, 7)));

  // 4. Byte-width helper
  EXPECT_EQ(karyo::bit_width_to_byte_size(1u), 1u);
  EXPECT_EQ(karyo::bit_width_to_byte_size(8u), 1u);
  EXPECT_EQ(karyo::bit_width_to_byte_size(12u), 2u);
  EXPECT_EQ(karyo::bit_width_to_byte_size(16u), 2u);
  EXPECT_EQ(karyo::bit_width_to_byte_size(64u), 8u);
}

TEST(SleighLLVMTest, FrndintInlineAsmConstraintTiesInputAndOutput) {
  auto lifted = std::make_unique<karyo::LiftedModule>(karyo::Arch::X86_64, "frndint_test", 0x140001000ULL);
  auto& ctx = lifted->context();
  auto& mod = lifted->module();
  auto* i80_ty = llvm::Type::getIntNTy(ctx, 80);
  auto* fn_ty = llvm::FunctionType::get(i80_ty, {i80_ty}, false);
  auto* fn = llvm::Function::Create(fn_ty, llvm::Function::ExternalLinkage, "frndint_test", mod);
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> builder(bb);

  llvm::Value* rounded = karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_FLOAT_ROUND),
                                                    {fn->getArg(0)}, /*out_bytes=*/10);
  ASSERT_NE(rounded, nullptr);
  builder.CreateRet(rounded);

  std::string err;
  ASSERT_TRUE(lifted->verify(&err)) << err;

  llvm::InlineAsm* found_asm = nullptr;
  for (auto& I : *bb) {
    if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
      if (auto* ia = llvm::dyn_cast<llvm::InlineAsm>(ci->getCalledOperand())) {
        found_asm = ia;
      }
    }
  }
  ASSERT_NE(found_asm, nullptr) << "Expected inline asm call for 80-bit CPUI_FLOAT_ROUND";
  EXPECT_EQ(found_asm->getAsmString(), "frndint");
  EXPECT_EQ(found_asm->getConstraintString(), "={st},0");
}

TEST(SleighLLVMTest, PCodeLoweringDivZeroAndSdivOverflowAvoidUBAndDoNotFoldToNumerator) {
  auto lifted = std::make_unique<karyo::LiftedModule>(karyo::Arch::X86_64, "div_fault_test", 0x140001000ULL);
  auto& ctx = lifted->context();
  auto& mod = lifted->module();
  auto* i32_ty = llvm::Type::getInt32Ty(ctx);
  auto* fn_ty = llvm::FunctionType::get(i32_ty, {i32_ty}, false);
  auto* fn = llvm::Function::Create(fn_ty, llvm::Function::ExternalLinkage, "div_fault_test", mod);
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> builder(bb);

  llvm::Value* num = fn->getArg(0);
  llvm::Value* zero = llvm::ConstantInt::get(i32_ty, 0);
  llvm::Value* int_min = llvm::ConstantInt::get(i32_ty, 0x80000000u);
  llvm::Value* neg_one = llvm::ConstantInt::get(i32_ty, 0xFFFFFFFFu);

  llvm::Value* udiv0 =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_DIV), {num, zero}, 4);
  llvm::Value* urem0 =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_REM), {num, zero}, 4);
  llvm::Value* sdiv_ovf =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_SDIV), {int_min, neg_one}, 4);
  llvm::Value* srem_ovf =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_SREM), {int_min, neg_one}, 4);

  ASSERT_NE(udiv0, nullptr);
  ASSERT_NE(urem0, nullptr);
  ASSERT_NE(sdiv_ovf, nullptr);
  ASSERT_NE(srem_ovf, nullptr);

  auto expect_fault_call = [](llvm::Value* v, llvm::Value* forbidden_num) {
    EXPECT_NE(v, forbidden_num) << "Faulting division must not fold to numerator";
    EXPECT_FALSE(llvm::isa<llvm::PoisonValue>(v)) << "Faulting division must not produce LLVM poison UB";
    EXPECT_FALSE(llvm::isa<llvm::UndefValue>(v)) << "Faulting division must not produce LLVM undef";
    auto* ci = llvm::dyn_cast<llvm::CallInst>(v);
    ASSERT_NE(ci, nullptr) << "Expected opaque div_fault intrinsic call";
    ASSERT_NE(ci->getCalledFunction(), nullptr);
    EXPECT_TRUE(ci->getCalledFunction()->getName().starts_with("karyo.intrinsic.div_fault"))
        << "Unexpected callee: " << ci->getCalledFunction()->getName().str();
  };

  expect_fault_call(udiv0, num);
  expect_fault_call(urem0, num);
  expect_fault_call(sdiv_ovf, int_min);
  expect_fault_call(srem_ovf, int_min);

  llvm::Value* sum = builder.CreateAdd(builder.CreateAdd(udiv0, urem0), builder.CreateAdd(sdiv_ovf, srem_ovf));
  builder.CreateRet(sum);
  std::string err;
  ASSERT_TRUE(lifted->verify(&err)) << err;
}

TEST(SleighLLVMTest, StateExprRespectsByteWidthWrapping) {
  class MockStateView : public karyo::ConcolicStateView {
   public:
    std::optional<uint64_t> read_reg(const std::string& name) const override {
      if (name == "EAX") return 0xFFFFFFFFULL;
      if (name == "EBX") return 1ULL;
      if (name == "ECX") return 0ULL;
      if (name == "EDX") return 0x100000008ULL;
      return std::nullopt;
    }
    std::optional<uint64_t> read_mem(karyo::VA, uint32_t) const override { return std::nullopt; }
  } view;

  auto eax = karyo::StateExpr::make_reg("EAX");
  auto ebx = karyo::StateExpr::make_reg("EBX");
  auto ecx = karyo::StateExpr::make_reg("ECX");
  auto edx = karyo::StateExpr::make_reg("EDX");

  auto add32 = karyo::StateExpr::make_bin(karyo::StateExprKind::Add, eax, ebx);
  add32->byte_width = 4;
  EXPECT_EQ(view.eval(*add32), std::optional<uint64_t>(0ULL));

  auto sub32 = karyo::StateExpr::make_bin(karyo::StateExprKind::Sub, ecx, ebx);
  sub32->byte_width = 4;
  EXPECT_EQ(view.eval(*sub32), std::optional<uint64_t>(0xFFFFFFFFULL));

  auto shl32 = karyo::StateExpr::make_bin(karyo::StateExprKind::Shl, ebx, karyo::StateExpr::make_const(32));
  shl32->byte_width = 4;
  EXPECT_EQ(view.eval(*shl32), std::optional<uint64_t>(0ULL));

  auto lshr32 = karyo::StateExpr::make_bin(karyo::StateExprKind::LShr, edx, ebx);
  lshr32->byte_width = 4;
  EXPECT_EQ(view.eval(*lshr32), std::optional<uint64_t>(4ULL));

  // Default 64-bit width continues to compute full 64-bit arithmetic.
  auto add64 = karyo::StateExpr::make_bin(karyo::StateExprKind::Add, eax, ebx);
  EXPECT_EQ(view.eval(*add64), std::optional<uint64_t>(0x100000000ULL));
}

TEST(SleighLLVMTest, SleighX86ShiftMasksCountBeforePCodeShift) {
  // Confirm x86 SLEIGH masks variable shift counts before emitting CPUI_INT_LEFT,
  // while raw P-Code CPUI_INT_LEFT/RIGHT follows Ghidra P-Code semantics (0 when count >= bw).
  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, {0xD3, 0xE0}, karyo::MemoryMutability::Constant);  // shl eax, cl
  karyo::SleighEngine sleigh(karyo::Arch::X86_64);
  auto pinsn = sleigh.lift_insn(ov, 0x140001000ULL);
  bool saw_mask_0x1f = false;
  bool saw_int_left = false;
  for (const auto& op : pinsn.ops) {
    auto opc = static_cast<ghidra::OpCode>(op.opcode);
    if (opc == ghidra::CPUI_INT_AND && op.inputs.size() >= 2 && op.inputs[1].space == karyo::VarnodeSpace::Const &&
        op.inputs[1].offset == 0x1f) {
      saw_mask_0x1f = true;
    }
    if (opc == ghidra::CPUI_INT_LEFT) {
      saw_int_left = true;
    }
  }
  EXPECT_TRUE(saw_mask_0x1f) << "Expected SLEIGH x86 shl eax, cl to mask count with 0x1f before INT_LEFT";
  EXPECT_TRUE(saw_int_left);
}

TEST(SleighLLVMTest, X86RegLayoutMatchesSleighAndStateOrdering) {
  auto verify_arch = [](karyo::Arch arch) {
    karyo::SleighEngine sleigh(arch);
    auto gprs = karyo::gpr_layout(arch);
    auto state_order = karyo::state_gpr_order(arch);
    ASSERT_EQ(gprs.size(), state_order.size());

    // Every GPR in gpr_layout must match SLEIGH offset & width and map to its exact state_slot.
    std::vector<bool> seen_slot(gprs.size(), false);
    for (const auto& reg : gprs) {
      auto vn = sleigh.register_varnode(reg.name);
      ASSERT_TRUE(vn.has_value()) << "Missing SLEIGH reg: " << reg.name;
      EXPECT_EQ(vn->offset, reg.sleigh_offset) << "Offset mismatch for " << reg.name;
      EXPECT_EQ(vn->size, reg.width_bytes) << "Width mismatch for " << reg.name;
      ASSERT_LT(reg.state_slot, state_order.size());
      EXPECT_FALSE(seen_slot[reg.state_slot]) << "Duplicate state_slot " << reg.state_slot;
      seen_slot[reg.state_slot] = true;
      EXPECT_STREQ(state_order[reg.state_slot], reg.name) << "state_gpr_order mismatch at slot " << reg.state_slot;
    }

    // Verify canonical SP / IP / RET register names resolve in SLEIGH.
    const uint32_t ptr_bytes = karyo::arch_ptr_size(arch);
    for (const char* special : {karyo::sp_reg_name(arch), karyo::ip_reg_name(arch), karyo::ret_reg_name(arch)}) {
      auto vn = sleigh.register_varnode(special);
      ASSERT_TRUE(vn.has_value()) << "Missing SLEIGH reg: " << special;
      EXPECT_EQ(vn->size, ptr_bytes) << "Width mismatch for " << special;
    }

    // Verify volatile GPRs are a subset of state_gpr_order.
    for (const char* vreg : karyo::volatile_gprs(arch)) {
      bool found = false;
      for (const char* sreg : state_order) {
        if (std::string_view(sreg) == vreg) {
          found = true;
          break;
        }
      }
      EXPECT_TRUE(found) << "Volatile GPR not in state_gpr_order: " << vreg;
    }

    // Verify X86FlagOffsets (including DF) match SLEIGH exactly.
    struct FlagCheck {
      const char* name;
      uint64_t expected_offset;
      bool expect_is_flag;
      bool expect_is_core;
    };
    const FlagCheck checks[] = {
        {"CF", karyo::X86FlagOffsets::kCF, true, true},   {"PF", karyo::X86FlagOffsets::kPF, true, true},
        {"AF", karyo::X86FlagOffsets::kAF, true, true},   {"ZF", karyo::X86FlagOffsets::kZF, true, true},
        {"SF", karyo::X86FlagOffsets::kSF, true, true},   {"TF", karyo::X86FlagOffsets::kTF, false, false},
        {"IF", karyo::X86FlagOffsets::kIF, false, false}, {"DF", karyo::X86FlagOffsets::kDF, true, false},
        {"OF", karyo::X86FlagOffsets::kOF, true, true},
    };
    for (const auto& fc : checks) {
      auto vn = sleigh.register_varnode(fc.name);
      ASSERT_TRUE(vn.has_value()) << "Missing SLEIGH flag: " << fc.name;
      EXPECT_EQ(vn->offset, fc.expected_offset) << "Flag offset mismatch for " << fc.name;
      EXPECT_EQ(vn->size, 1u) << "Flag size mismatch for " << fc.name;
      EXPECT_EQ(karyo::is_x86_flag_offset(vn->offset), fc.expect_is_flag) << fc.name;
      EXPECT_EQ(karyo::is_x86_core_status_flag_offset(vn->offset), fc.expect_is_core) << fc.name;
      EXPECT_EQ(karyo::is_x86_core_status_flag(fc.name), fc.expect_is_core) << fc.name;
    }
    EXPECT_FALSE(karyo::is_x86_flag_offset(gprs[0].sleigh_offset));
    EXPECT_FALSE(karyo::is_x86_core_status_flag_offset(gprs[0].sleigh_offset));

    // Verify kX86AllFlagNames, kX86LiftedFlags, and kX86CoreStatusFlags all resolve in SLEIGH.
    EXPECT_EQ(karyo::kX86CoreStatusFlags.size(), 6u);
    EXPECT_EQ(karyo::kX86LiftedFlags.size(), 7u);
    EXPECT_EQ(karyo::kX86AllFlagNames.size(), 14u);
    for (const char* fl : karyo::kX86AllFlagNames) {
      auto vn = sleigh.register_varnode(fl);
      ASSERT_TRUE(vn.has_value()) << "Missing SLEIGH flag in kX86AllFlagNames: " << fl;
      EXPECT_EQ(vn->size, 1u) << fl;
    }
    for (const char* fl : karyo::kX86LiftedFlags) {
      auto vn = sleigh.register_varnode(fl);
      ASSERT_TRUE(vn.has_value()) << "Missing SLEIGH flag in kX86LiftedFlags: " << fl;
      EXPECT_EQ(vn->size, 1u) << fl;
    }
    for (const char* fl : karyo::kX86CoreStatusFlags) {
      EXPECT_TRUE(karyo::is_x86_core_status_flag(fl)) << fl;
    }

    // Verify X86SimdLayout against SLEIGH vector and x87 registers.
    const uint32_t max_vecs = karyo::X86SimdLayout::max_vec_regs(arch);
    const uint32_t max_ymm =
        (arch == karyo::Arch::X86_64) ? karyo::X86SimdLayout::kMaxYmmRegs : karyo::X86SimdLayout::kMaxX86VecRegs;
    for (uint32_t i = 0; i < max_vecs; ++i) {
      auto zmm = sleigh.register_varnode("ZMM" + std::to_string(i));
      if (zmm) {
        EXPECT_EQ(zmm->size, karyo::X86SimdLayout::kZmmWidthBytes) << "ZMM" << i;
        EXPECT_EQ(zmm->offset, karyo::X86SimdLayout::kYmmBase + i * karyo::X86SimdLayout::kYmmStride) << "ZMM" << i;
      }
      if (i < max_ymm) {
        auto ymm = sleigh.register_varnode("YMM" + std::to_string(i));
        ASSERT_TRUE(ymm.has_value()) << "Missing YMM" << i;
        EXPECT_EQ(ymm->size, karyo::X86SimdLayout::kYmmWidthBytes) << "YMM" << i;
        EXPECT_EQ(ymm->offset, karyo::X86SimdLayout::kYmmBase + i * karyo::X86SimdLayout::kYmmStride) << "YMM" << i;

        auto xmm = sleigh.register_varnode("XMM" + std::to_string(i));
        ASSERT_TRUE(xmm.has_value()) << "Missing XMM" << i;
        EXPECT_EQ(xmm->size, karyo::X86SimdLayout::kXmmWidthBytes) << "XMM" << i;
        EXPECT_EQ(xmm->offset, ymm->offset) << "XMM" << i << " should alias low bytes of YMM" << i;
      }
    }
    for (uint32_t si = 0; si < karyo::X86SimdLayout::kX87RegCount; ++si) {
      auto st = sleigh.register_varnode("ST" + std::to_string(si));
      ASSERT_TRUE(st.has_value()) << "Missing ST" << si;
      EXPECT_EQ(st->size, karyo::X86SimdLayout::kX87WidthBytes) << "ST" << si;
    }
  };

  verify_arch(karyo::Arch::X86_64);
  verify_arch(karyo::Arch::X86);

  // Verify raw_state_abi slot ordering consistency between LLVMLifter and Z3Engine for both x64 and x86:
  // `mov rax, rbx; ret` (slot 1) vs `mov rax, rcx; ret` (slot 2) must be equivalent to themselves
  // and produce a counterexample distinguishing rbx/rcx (ebx/ecx) against each other.
  {
    std::vector<uint8_t> rbx_code = {0x48, 0x89, 0xD8, 0xC3};  // mov rax, rbx; ret
    std::vector<uint8_t> rcx_code = {0x48, 0x89, 0xC8, 0xC3};  // mov rax, rcx; ret
    karyo::OverlayMap ov_a, ov_b;
    ov_a.add_region(0x140001000ULL, rbx_code, karyo::MemoryMutability::Constant);
    ov_b.add_region(0x140001000ULL, rcx_code, karyo::MemoryMutability::Constant);
    karyo::Disassembler dis(karyo::Arch::X86_64);
    karyo::LLVMLifter lifter(karyo::Arch::X86_64);
    karyo::LiftOptions opts;
    opts.raw_state_abi = true;
    opts.opt_pipeline = "mem2reg,instcombine,dce";
    auto mod_a = lifter.lift_cfg(dis.build_cfg(ov_a, 0x140001000ULL), ov_a, "raw64_rbx", opts);
    auto mod_b = lifter.lift_cfg(dis.build_cfg(ov_b, 0x140001000ULL), ov_b, "raw64_rcx", opts);

    auto eq = karyo::Z3Engine::verify_equiv(*mod_a, *mod_a);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason;

    auto neq = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
    EXPECT_EQ(neq.status, karyo::EquivStatus::CounterexampleFound) << neq.reason;
    EXPECT_TRUE(neq.counterexample.contains("rbx"));
    EXPECT_TRUE(neq.counterexample.contains("rcx"));
    EXPECT_NE(neq.counterexample.at("rbx"), neq.counterexample.at("rcx"));
  }
  {
    std::vector<uint8_t> ebx_code = {0x89, 0xD8, 0xC3};  // mov eax, ebx; ret
    std::vector<uint8_t> ecx_code = {0x89, 0xC8, 0xC3};  // mov eax, ecx; ret
    karyo::OverlayMap ov_a, ov_b;
    ov_a.add_region(0x00401000ULL, ebx_code, karyo::MemoryMutability::Constant);
    ov_b.add_region(0x00401000ULL, ecx_code, karyo::MemoryMutability::Constant);
    karyo::Disassembler dis(karyo::Arch::X86);
    karyo::LLVMLifter lifter(karyo::Arch::X86);
    karyo::LiftOptions opts;
    opts.raw_state_abi = true;
    opts.opt_pipeline = "mem2reg,instcombine,dce";
    auto mod_a = lifter.lift_cfg(dis.build_cfg(ov_a, 0x00401000ULL), ov_a, "raw32_ebx", opts);
    auto mod_b = lifter.lift_cfg(dis.build_cfg(ov_b, 0x00401000ULL), ov_b, "raw32_ecx", opts);

    auto eq = karyo::Z3Engine::verify_equiv(*mod_a, *mod_a);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason;

    auto neq = karyo::Z3Engine::verify_equiv(*mod_a, *mod_b);
    EXPECT_EQ(neq.status, karyo::EquivStatus::CounterexampleFound) << neq.reason;
    EXPECT_TRUE(neq.counterexample.contains("ebx"));
    EXPECT_TRUE(neq.counterexample.contains("ecx"));
    EXPECT_NE(neq.counterexample.at("ebx"), neq.counterexample.at("ecx"));
  }
}

TEST(SleighLLVMTest, PCodeLoweringSymbolicDivAndRemGuardDefinednessAndAgreeWithConcrete) {
  auto lifted = std::make_unique<karyo::LiftedModule>(karyo::Arch::X86_64, "sym_div_guard_test", 0x140001000ULL);
  auto& ctx = lifted->context();
  auto& mod = lifted->module();
  auto* i32_ty = llvm::Type::getInt32Ty(ctx);
  auto* fn_ty = llvm::FunctionType::get(i32_ty, {i32_ty, i32_ty}, false);
  auto* fn = llvm::Function::Create(fn_ty, llvm::Function::ExternalLinkage, "sym_div_guard_test", mod);
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> builder(bb);

  llvm::Value* a = fn->getArg(0);
  llvm::Value* b = fn->getArg(1);
  llvm::Value* neg_one = llvm::ConstantInt::get(i32_ty, 0xFFFFFFFFu);
  llvm::Value* three = llvm::ConstantInt::get(i32_ty, 3u);

  llvm::Value* udiv_sym =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_DIV), {a, b}, 4);
  llvm::Value* urem_sym =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_REM), {a, b}, 4);
  llvm::Value* sdiv_sym =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_SDIV), {a, b}, 4);
  llvm::Value* srem_sym =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_SREM), {a, b}, 4);
  llvm::Value* sdiv_neg1 =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_SDIV), {a, neg_one}, 4);
  llvm::Value* udiv_const3 =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_DIV), {a, three}, 4);

  auto expect_guarded_div = [](llvm::Value* v, unsigned expected_opc) {
    ASSERT_NE(v, nullptr);
    auto* outer_sel = llvm::dyn_cast<llvm::SelectInst>(v);
    ASSERT_NE(outer_sel, nullptr) << "Symbolic div/rem must be guarded by select(defined, res, div_fault)";
    auto* div_op = llvm::dyn_cast<llvm::BinaryOperator>(outer_sel->getTrueValue());
    ASSERT_NE(div_op, nullptr) << "True arm of guarded div/rem must be the div/rem instruction";
    EXPECT_EQ(div_op->getOpcode(), expected_opc);
    auto* safe_divisor = llvm::dyn_cast<llvm::SelectInst>(div_op->getOperand(1));
    ASSERT_NE(safe_divisor, nullptr) << "Divisor of symbolic div/rem must be guarded with safe select(defined, b, 1)";
    auto* fault_call = llvm::dyn_cast<llvm::CallInst>(outer_sel->getFalseValue());
    ASSERT_NE(fault_call, nullptr) << "False arm of guarded div/rem must be div_fault intrinsic call";
    ASSERT_NE(fault_call->getCalledFunction(), nullptr);
    EXPECT_TRUE(fault_call->getCalledFunction()->getName().starts_with("karyo.intrinsic.div_fault"))
        << "Unexpected callee: " << fault_call->getCalledFunction()->getName().str();
  };

  expect_guarded_div(udiv_sym, llvm::Instruction::UDiv);
  expect_guarded_div(urem_sym, llvm::Instruction::URem);
  expect_guarded_div(sdiv_sym, llvm::Instruction::SDiv);
  expect_guarded_div(srem_sym, llvm::Instruction::SRem);
  expect_guarded_div(sdiv_neg1, llvm::Instruction::SDiv);

  // Known safe constant divisor (3) emits a direct UDiv without div_fault overhead.
  auto* direct_udiv = llvm::dyn_cast<llvm::BinaryOperator>(udiv_const3);
  ASSERT_NE(direct_udiv, nullptr);
  EXPECT_EQ(direct_udiv->getOpcode(), llvm::Instruction::UDiv);

  llvm::Value* acc = builder.CreateAdd(builder.CreateAdd(udiv_sym, urem_sym), builder.CreateAdd(sdiv_sym, srem_sym));
  acc = builder.CreateAdd(acc, builder.CreateAdd(sdiv_neg1, udiv_const3));
  builder.CreateRet(acc);

  std::string err;
  ASSERT_TRUE(lifted->verify(&err)) << err;
}

TEST(SleighLLVMTest, ShrByOneSetsOFToPreShiftMSBAndSarByOneClearsOF) {
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::LiftOptions opts;
  opts.opt_pipeline = "default<O2>";

  struct ShrCase {
    const char* name;
    std::vector<uint8_t> code;
    const char* expected_ir;
  };
  const std::vector<ShrCase> cases = {
      // mov al, cl; shr al, 1; seto al; movzx eax, al; ret
      {"shr1_r8",
       {0x88, 0xC8, 0xD0, 0xE8, 0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3},
       R"(
         define i64 @exp_r8(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %sh = lshr i64 %rcx, 7
           %bit = and i64 %sh, 1
           ret i64 %bit
         }
       )"},
      // mov ax, cx; shr ax, 1; seto al; movzx eax, al; ret
      {"shr1_r16",
       {0x66, 0x89, 0xC8, 0x66, 0xD1, 0xE8, 0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3},
       R"(
         define i64 @exp_r16(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %sh = lshr i64 %rcx, 15
           %bit = and i64 %sh, 1
           ret i64 %bit
         }
       )"},
      // mov eax, ecx; shr eax, 1; seto al; movzx eax, al; ret
      {"shr1_r32",
       {0x89, 0xC8, 0xD1, 0xE8, 0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3},
       R"(
         define i64 @exp_r32(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %sh = lshr i64 %rcx, 31
           %bit = and i64 %sh, 1
           ret i64 %bit
         }
       )"},
      // mov rax, rcx; shr rax, 1; seto al; movzx eax, al; ret
      {"shr1_r64",
       {0x48, 0x89, 0xC8, 0x48, 0xD1, 0xE8, 0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3},
       R"(
         define i64 @exp_r64(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %sh = lshr i64 %rcx, 63
           ret i64 %sh
         }
       )"},
      // mov [rsp-8], cl; shr byte ptr [rsp-8], 1; seto al; movzx eax, al; ret
      {"shr1_m8",
       {0x88, 0x4C, 0x24, 0xF8, 0xD0, 0x6C, 0x24, 0xF8, 0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3},
       R"(
         define i64 @exp_m8(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %sh = lshr i64 %rcx, 7
           %bit = and i64 %sh, 1
           ret i64 %bit
         }
       )"},
      // mov [rsp-8], cx; shr word ptr [rsp-8], 1; seto al; movzx eax, al; ret
      {"shr1_m16",
       {0x66, 0x89, 0x4C, 0x24, 0xF8, 0x66, 0xD1, 0x6C, 0x24, 0xF8, 0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3},
       R"(
         define i64 @exp_m16(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %sh = lshr i64 %rcx, 15
           %bit = and i64 %sh, 1
           ret i64 %bit
         }
       )"},
      // mov [rsp-8], ecx; shr dword ptr [rsp-8], 1; seto al; movzx eax, al; ret
      {"shr1_m32",
       {0x89, 0x4C, 0x24, 0xF8, 0xD1, 0x6C, 0x24, 0xF8, 0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3},
       R"(
         define i64 @exp_m32(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %sh = lshr i64 %rcx, 31
           %bit = and i64 %sh, 1
           ret i64 %bit
         }
       )"},
      // mov [rsp-8], rcx; shr qword ptr [rsp-8], 1; seto al; movzx eax, al; ret
      {"shr1_m64",
       {0x48, 0x89, 0x4C, 0x24, 0xF8, 0x48, 0xD1, 0x6C, 0x24, 0xF8, 0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3},
       R"(
         define i64 @exp_m64(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %sh = lshr i64 %rcx, 63
           ret i64 %sh
         }
       )"},
      // Contrast: SAR by 1 MUST still clear OF to 0!
      // mov eax, ecx; sar eax, 1; seto al; movzx eax, al; ret
      {"sar1_r32",
       {0x89, 0xC8, 0xD1, 0xF8, 0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3},
       R"(
         define i64 @exp_sar1(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           ret i64 0
         }
       )"},
  };

  for (const auto& tc : cases) {
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, tc.code, karyo::MemoryMutability::Constant);
    auto lifted = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, tc.name, opts);
    std::string err;
    ASSERT_TRUE(lifted->verify(&err)) << tc.name << ": " << err;
    auto expected = karyo::LiftedModule::from_ir(tc.expected_ir, karyo::Arch::X86_64);
    ASSERT_NE(expected, nullptr);
    auto proof = karyo::Z3Engine::verify_equiv(*lifted, *expected);
    EXPECT_TRUE(proof.equivalent) << tc.name << " failed Z3 equiv: " << proof.reason << "\nIR:\n"
                                  << lifted->to_ir_string();
  }
}

TEST(SleighLLVMTest, PushfSetsReservedBitOneInX64AndX86) {
  karyo::LiftOptions opts;
  opts.opt_pipeline = "default<O2>";

  // x86-64: pushfq; pop rax; and eax, 2; ret
  {
    std::vector<uint8_t> code = {0x9C, 0x58, 0x83, 0xE0, 0x02, 0xC3};
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant);
    karyo::Disassembler dis(karyo::Arch::X86_64);
    karyo::LLVMLifter lifter(karyo::Arch::X86_64);
    auto lifted = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "pushfq_bit1", opts);
    std::string err;
    ASSERT_TRUE(lifted->verify(&err)) << err;
    EXPECT_NE(lifted->to_ir_string().find("ret i64 2"), std::string::npos) << lifted->to_ir_string();
  }

  // x86-64 16-bit: pushfw (66 9C); pop ax (66 58); movzx eax, ax (0F B7 C0); and eax, 2 (83 E0 02); ret (C3)
  {
    std::vector<uint8_t> code = {0x66, 0x9C, 0x66, 0x58, 0x0F, 0xB7, 0xC0, 0x83, 0xE0, 0x02, 0xC3};
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant);
    karyo::Disassembler dis(karyo::Arch::X86_64);
    karyo::LLVMLifter lifter(karyo::Arch::X86_64);
    auto lifted = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "pushfw_bit1", opts);
    std::string err;
    ASSERT_TRUE(lifted->verify(&err)) << err;
    EXPECT_NE(lifted->to_ir_string().find("ret i64 2"), std::string::npos) << lifted->to_ir_string();
  }

  // x86-32: pushfd; pop eax; and eax, 2; ret
  {
    std::vector<uint8_t> code = {0x9C, 0x58, 0x83, 0xE0, 0x02, 0xC3};
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, code, karyo::MemoryMutability::Constant);
    karyo::Disassembler dis(karyo::Arch::X86);
    karyo::LLVMLifter lifter(karyo::Arch::X86);
    auto lifted = lifter.lift_cfg(dis.build_cfg(ov, 0x00401000ULL), ov, "pushfd_bit1", opts);
    std::string err;
    ASSERT_TRUE(lifted->verify(&err)) << err;
    EXPECT_NE(lifted->to_ir_string().find("ret i32 2"), std::string::npos) << lifted->to_ir_string();
  }
}

TEST(SleighLLVMTest, UnsupportedPCodeOpcodeThrowsInsteadOfEmittingSilentIntrinsic) {
  // Base function at 0x140001000: mov rax, rcx (48 89 C8); ret (C3)
  constexpr karyo::VA kBaseVa = 0x140001000ULL;
  constexpr karyo::VA kUnsupportedInsnVa = 0x140001003ULL;
  std::vector<uint8_t> code = {0x48, 0x89, 0xC8, 0xC3};

  karyo::OverlayMap ov;
  ov.add_region(kBaseVa, code, karyo::MemoryMutability::Constant);

  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(ov, kBaseVa);
  ASSERT_TRUE(cfg.blocks.contains(kBaseVa));

  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  const auto rax_vn = lifter.sleigh().register_varnode("RAX");
  const auto rcx_vn = lifter.sleigh().register_varnode("RCX");
  const auto ax_vn = lifter.sleigh().register_varnode("AX");
  const auto cx_vn = lifter.sleigh().register_varnode("CX");
  ASSERT_TRUE(rax_vn.has_value());
  ASSERT_TRUE(rcx_vn.has_value());
  ASSERT_TRUE(ax_vn.has_value());
  ASSERT_TRUE(cx_vn.has_value());

  karyo::PCodeBlock base_block = lifter.sleigh().lift_block(ov, cfg.blocks.at(kBaseVa));
  ASSERT_GE(base_block.insns.size(), 2u);

  struct Case {
    const char* expected_opcode;
    karyo::PCodeOp op;
  };

  karyo::PCodeOp cast_op;
  cast_op.opcode = static_cast<uint32_t>(ghidra::CPUI_CAST);
  cast_op.output = *rax_vn;
  cast_op.inputs = {*rcx_vn};

  karyo::PCodeOp phi_op;
  phi_op.opcode = static_cast<uint32_t>(ghidra::CPUI_MULTIEQUAL);
  phi_op.output = *rax_vn;
  phi_op.inputs = {*rcx_vn, *rax_vn};

  // Unsupported 2-byte float width causes lower_pure_pcode_op to return nullptr.
  karyo::PCodeOp fp16_add_op;
  fp16_add_op.opcode = static_cast<uint32_t>(ghidra::CPUI_FLOAT_ADD);
  fp16_add_op.output = *ax_vn;
  fp16_add_op.inputs = {*ax_vn, *cx_vn};

  // Unsupported opcode without an output varnode.
  karyo::PCodeOp void_op;
  void_op.opcode = static_cast<uint32_t>(ghidra::CPUI_NEW);
  void_op.inputs = {*rcx_vn};

  // Out-of-range opcode ID must not OOB-read opcode_name[] and must fail loudly.
  karyo::PCodeOp bogus_op;
  bogus_op.opcode = static_cast<uint32_t>(ghidra::CPUI_MAX) + 5u;
  bogus_op.output = *rax_vn;
  bogus_op.inputs = {*rcx_vn};

  std::vector<Case> cases = {
      {"CAST", cast_op}, {"BUILD", phi_op}, {"FLOAT_ADD", fp16_add_op}, {"NEW", void_op}, {"UNKNOWN", bogus_op},
  };

  karyo::LiftOptions opts;
  opts.eliminate_dead_flags = false;
  opts.promote_registers = false;
  opts.opt_pipeline = "";

  for (const auto& tc : cases) {
    karyo::PCodeBlock mutated = base_block;
    karyo::PCodeInsn bad_insn;
    bad_insn.va = kUnsupportedInsnVa;
    bad_insn.length = 1;
    bad_insn.ops.push_back(tc.op);
    // Insert before the final RET instruction so the op is reachable and lifted.
    mutated.insns.insert(mutated.insns.end() - 1, bad_insn);

    std::map<karyo::VA, karyo::PCodeBlock> pcode_blocks;
    pcode_blocks.emplace(kBaseVa, std::move(mutated));

    bool threw = false;
    std::string what;
    try {
      auto mod = lifter.lift_pcode_cfg(cfg, pcode_blocks, ov, "unsupported_pcode_test", opts);
      ADD_FAILURE() << "Expected std::runtime_error for unsupported opcode " << tc.expected_opcode
                    << ", but lift_pcode_cfg succeeded with IR:\n"
                    << mod->to_ir_string();
    } catch (const std::runtime_error& e) {
      threw = true;
      what = e.what();
    }
    EXPECT_TRUE(threw) << "Expected throw for opcode " << tc.expected_opcode;
    EXPECT_NE(what.find(tc.expected_opcode), std::string::npos) << "Exception missing opcode name: " << what;
    EXPECT_NE(what.find("140001003"), std::string::npos) << "Exception missing instruction VA: " << what;
  }
}
