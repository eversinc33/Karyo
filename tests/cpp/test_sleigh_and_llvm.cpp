#include <gtest/gtest.h>
#include <karyo/concolic_explorer.hpp>
#include <karyo/disasm.hpp>
#include <karyo/emulator.hpp>
#include <karyo/func_summary.hpp>
#include <karyo/iat_binding.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/pe_patcher.hpp>
#include <karyo/sleigh_engine.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>
#include <karyo/smt_engine.hpp>

#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

#include <llvm/IR/CFG.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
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
  // xchg [rsp], eax is architecturally atomic (seq_cst) and StackPromotionPass promotes both
  // [rsp] accesses onto %caller_sp_base (zero remaining addrspace(1)), with zero upper-32 dependence.
  EXPECT_NE(ir.find("atomicrmw xchg ptr"), std::string::npos) << ir;
  EXPECT_EQ(ir.find("addrspace(1)"), std::string::npos) << ir;
  EXPECT_NE(ir.find("zext i32"), std::string::npos) << ir;
  EXPECT_EQ(ir.find("-4294967296"), std::string::npos) << "32-bit GPR write preserved upper 32 bits of RAX:\n" << ir;

  // Also verify pure register 32-bit write (`mov rax, rcx; add eax, edx; ret`) end-to-end via Bitwuzla.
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
  auto proof_add32 = karyo::SmtEngine::verify_equiv(*lifted_add32, *expected_add32);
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
  auto proof8 = karyo::SmtEngine::verify_equiv(*lifted8, *expected8);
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
  auto proof16 = karyo::SmtEngine::verify_equiv(*lifted16, *expected16);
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

  auto proof = karyo::SmtEngine::verify_equiv(*lifted, *expected);
  EXPECT_TRUE(proof.equivalent) << "CPUI_PIECE failed to mask low operand: " << proof.reason << "\nIR:\n"
                                << lifted->to_ir_string();
}

TEST(SleighLLVMTest, SmtNonByteMultipleStoreLoadRoundTripMatchesConcrete) {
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

  auto proof = karyo::SmtEngine::verify_equiv(*mod_store, *mod_ref);
  EXPECT_TRUE(proof.equivalent) << "Non-byte-multiple i12 store/load disagreed in SmtEngine: " << proof.reason;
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

  auto expect_fault_trap = [&](llvm::Value* v, llvm::Value* forbidden_num, const llvm::Instruction* anchor) {
    EXPECT_NE(v, forbidden_num) << "Faulting division must not fold to numerator";
    EXPECT_FALSE(llvm::isa<llvm::PoisonValue>(v)) << "Faulting division must not produce LLVM poison UB";
    EXPECT_FALSE(llvm::isa<llvm::UndefValue>(v)) << "Faulting division must not produce LLVM undef";
    const llvm::BasicBlock* cur_bb = builder.GetInsertBlock();
    EXPECT_TRUE(llvm::pred_empty(cur_bb)) << "Constant faulting divisor must leave continuation block unreachable";
    ASSERT_NE(cur_bb->getPrevNode(), nullptr);
    const llvm::BasicBlock* trap_bb = anchor ? anchor->getParent() : cur_bb->getPrevNode();
    EXPECT_TRUE(llvm::isa<llvm::UnreachableInst>(trap_bb->getTerminator()));
    bool has_trap = false;
    for (const auto& inst : *trap_bb) {
      if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&inst); ii && ii->getIntrinsicID() == llvm::Intrinsic::trap) {
        has_trap = true;
      }
    }
    EXPECT_TRUE(has_trap) << "Expected @llvm.trap() call in faulting block";
  };

  builder.SetInsertPoint(bb);
  llvm::BasicBlock* entry_anchor = bb;
  llvm::Value* udiv0 =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_DIV), {num, zero}, 4);
  ASSERT_NE(udiv0, nullptr);
  expect_fault_trap(udiv0, num, entry_anchor->getTerminator());

  llvm::BasicBlock* urem_entry = builder.GetInsertBlock();
  llvm::Value* urem0 =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_REM), {num, zero}, 4);
  ASSERT_NE(urem0, nullptr);
  expect_fault_trap(urem0, num, urem_entry->getTerminator());

  llvm::BasicBlock* sdiv_entry = builder.GetInsertBlock();
  llvm::Value* sdiv_ovf =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_SDIV), {int_min, neg_one}, 4);
  ASSERT_NE(sdiv_ovf, nullptr);
  expect_fault_trap(sdiv_ovf, int_min, sdiv_entry->getTerminator());

  llvm::BasicBlock* srem_entry = builder.GetInsertBlock();
  llvm::Value* srem_ovf =
      karyo::lower_pure_pcode_op(builder, mod, static_cast<uint32_t>(ghidra::CPUI_INT_SREM), {int_min, neg_one}, 4);
  ASSERT_NE(srem_ovf, nullptr);
  expect_fault_trap(srem_ovf, int_min, srem_entry->getTerminator());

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

  // Verify raw_state_abi slot ordering consistency between LLVMLifter and SmtEngine for both x64 and x86:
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

    auto eq = karyo::SmtEngine::verify_equiv(*mod_a, *mod_a);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason;

    auto neq = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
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

    auto eq = karyo::SmtEngine::verify_equiv(*mod_a, *mod_a);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason;

    auto neq = karyo::SmtEngine::verify_equiv(*mod_a, *mod_b);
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
    auto* div_op = llvm::dyn_cast<llvm::BinaryOperator>(v);
    ASSERT_NE(div_op, nullptr) << "Symbolic div/rem must emit a direct div/rem inside %div_ok";
    EXPECT_EQ(div_op->getOpcode(), expected_opc);
    const llvm::BasicBlock* ok_bb = div_op->getParent();
    const llvm::BasicBlock* pred_bb = ok_bb->getSinglePredecessor();
    ASSERT_NE(pred_bb, nullptr) << "%div_ok must have a single predecessor branching on definedness";
    auto* br = llvm::dyn_cast<llvm::BranchInst>(pred_bb->getTerminator());
    ASSERT_NE(br, nullptr);
    ASSERT_TRUE(br->isConditional());
    EXPECT_EQ(br->getSuccessor(0), ok_bb);
    const llvm::BasicBlock* trap_bb = br->getSuccessor(1);
    EXPECT_TRUE(llvm::isa<llvm::UnreachableInst>(trap_bb->getTerminator()));
    bool has_trap = false;
    for (const auto& inst : *trap_bb) {
      if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&inst); ii && ii->getIntrinsicID() == llvm::Intrinsic::trap) {
        has_trap = true;
      }
    }
    EXPECT_TRUE(has_trap) << "Expected @llvm.trap() call inside %div_trap";
  };

  expect_guarded_div(udiv_sym, llvm::Instruction::UDiv);
  expect_guarded_div(urem_sym, llvm::Instruction::URem);
  expect_guarded_div(sdiv_sym, llvm::Instruction::SDiv);
  expect_guarded_div(srem_sym, llvm::Instruction::SRem);
  expect_guarded_div(sdiv_neg1, llvm::Instruction::SDiv);

  // Known safe constant divisor (3) emits a direct UDiv without branch/trap overhead.
  auto* direct_udiv = llvm::dyn_cast<llvm::BinaryOperator>(udiv_const3);
  ASSERT_NE(direct_udiv, nullptr);
  EXPECT_EQ(direct_udiv->getOpcode(), llvm::Instruction::UDiv);
  EXPECT_EQ(direct_udiv->getParent(), sdiv_neg1 ? llvm::cast<llvm::Instruction>(sdiv_neg1)->getParent() : nullptr);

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
    auto proof = karyo::SmtEngine::verify_equiv(*lifted, *expected);
    EXPECT_TRUE(proof.equivalent) << tc.name << " failed SMT equiv: " << proof.reason << "\nIR:\n"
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

namespace {

std::vector<uint8_t> build_regression_pe32(const std::vector<uint8_t>& text_code) {
  constexpr uint32_t kTextRawOff = 0x200;
  constexpr uint32_t kTextSize = 0x1000;
  constexpr uint32_t kRdataRawOff = kTextRawOff + kTextSize;
  constexpr uint32_t kRdataSize = 0x200;
  constexpr uint32_t kDataRawOff = kRdataRawOff + kRdataSize;
  constexpr uint32_t kDataSize = 0x200;
  std::vector<uint8_t> pe(kDataRawOff + kDataSize, 0);

  auto wr16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };

  pe[0] = 'M';
  pe[1] = 'Z';
  wr32(0x3C, 0x80);

  size_t off = 0x80;
  pe[off + 0] = 'P';
  pe[off + 1] = 'E';
  wr16(off + 4, 0x014C);  // I386
  wr16(off + 6, 3);       // .text + .rdata + .data
  wr16(off + 20, 0xE0);
  wr16(off + 22, 0x0102);

  size_t opt = off + 24;
  wr16(opt + 0, 0x010B);
  wr32(opt + 4, kTextSize);
  wr32(opt + 16, 0x1000);
  wr32(opt + 20, 0x1000);
  wr32(opt + 24, 0x2000);
  wr32(opt + 28, 0x00400000U);
  wr32(opt + 32, 0x1000);
  wr32(opt + 36, 0x200);
  wr16(opt + 40, 6);
  wr16(opt + 48, 6);
  wr32(opt + 56, 0x4000);
  wr32(opt + 60, 0x200);
  wr16(opt + 68, 3);
  wr32(opt + 72, 0x100000);
  wr32(opt + 76, 0x1000);
  wr32(opt + 80, 0x100000);
  wr32(opt + 84, 0x1000);
  wr32(opt + 92, 16);

  size_t sh = opt + 0xE0;
  std::memcpy(pe.data() + sh, ".text", 5);
  wr32(sh + 8, kTextSize);
  wr32(sh + 12, 0x1000);
  wr32(sh + 16, kTextSize);
  wr32(sh + 20, kTextRawOff);
  wr32(sh + 36, 0x60000020);

  size_t sh2 = sh + 40;
  std::memcpy(pe.data() + sh2, ".rdata", 6);
  wr32(sh2 + 8, kRdataSize);
  wr32(sh2 + 12, 0x2000);
  wr32(sh2 + 16, kRdataSize);
  wr32(sh2 + 20, kRdataRawOff);
  wr32(sh2 + 36, 0x40000040);

  size_t sh3 = sh2 + 40;
  std::memcpy(pe.data() + sh3, ".data", 5);
  wr32(sh3 + 8, kDataSize);
  wr32(sh3 + 12, 0x3000);
  wr32(sh3 + 16, kDataSize);
  wr32(sh3 + 20, kDataRawOff);
  wr32(sh3 + 36, 0xC0000040);

  std::memset(pe.data() + kTextRawOff, 0xCC, kTextSize);
  std::memcpy(pe.data() + kTextRawOff, text_code.data(), text_code.size());
  for (uint32_t i = 0; i < kRdataSize; ++i) {
    pe[kRdataRawOff + i] = static_cast<uint8_t>((i * 73u + 19u) ^ (i >> 2));
  }
  for (uint32_t i = 0; i < kDataSize; ++i) {
    pe[kDataRawOff + i] = static_cast<uint8_t>((i * 37u + 0xA5u) ^ (i >> 1));
  }
  return pe;
}

std::vector<uint8_t> build_regression_pe64(const std::vector<uint8_t>& text_code) {
  constexpr uint32_t kTextRawOff = 0x200;
  constexpr uint32_t kTextSize = 0x1000;
  constexpr uint32_t kRdataRawOff = kTextRawOff + kTextSize;
  constexpr uint32_t kRdataSize = 0x200;
  constexpr uint32_t kDataRawOff = kRdataRawOff + kRdataSize;
  constexpr uint32_t kDataSize = 0x200;
  std::vector<uint8_t> pe(kDataRawOff + kDataSize, 0);

  auto wr16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto wr64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  pe[0] = 'M';
  pe[1] = 'Z';
  wr32(0x3C, 0x80);

  size_t off = 0x80;
  pe[off + 0] = 'P';
  pe[off + 1] = 'E';
  wr16(off + 4, 0x8664);  // AMD64
  wr16(off + 6, 3);       // .text + .rdata + .data
  wr16(off + 20, 0xF0);
  wr16(off + 22, 0x0022);

  size_t opt = off + 24;
  wr16(opt + 0, 0x020B);
  wr32(opt + 4, kTextSize);
  wr32(opt + 16, 0x1000);
  wr32(opt + 20, 0x1000);
  wr64(opt + 24, 0x140000000ULL);
  wr32(opt + 32, 0x1000);
  wr32(opt + 36, 0x200);
  wr16(opt + 40, 6);
  wr16(opt + 48, 6);
  wr32(opt + 56, 0x4000);
  wr32(opt + 60, 0x200);
  wr16(opt + 68, 3);
  wr64(opt + 72, 0x100000);
  wr64(opt + 80, 0x1000);
  wr64(opt + 88, 0x100000);
  wr64(opt + 96, 0x1000);
  wr32(opt + 108, 16);

  size_t sh = opt + 0xF0;
  std::memcpy(pe.data() + sh, ".text", 5);
  wr32(sh + 8, kTextSize);
  wr32(sh + 12, 0x1000);
  wr32(sh + 16, kTextSize);
  wr32(sh + 20, kTextRawOff);
  wr32(sh + 36, 0x60000020);

  size_t sh2 = sh + 40;
  std::memcpy(pe.data() + sh2, ".rdata", 6);
  wr32(sh2 + 8, kRdataSize);
  wr32(sh2 + 12, 0x2000);
  wr32(sh2 + 16, kRdataSize);
  wr32(sh2 + 20, kRdataRawOff);
  wr32(sh2 + 36, 0x40000040);

  size_t sh3 = sh2 + 40;
  std::memcpy(pe.data() + sh3, ".data", 5);
  wr32(sh3 + 8, kDataSize);
  wr32(sh3 + 12, 0x3000);
  wr32(sh3 + 16, kDataSize);
  wr32(sh3 + 20, kDataRawOff);
  wr32(sh3 + 36, 0xC0000040);

  std::memset(pe.data() + kTextRawOff, 0xCC, kTextSize);
  std::memcpy(pe.data() + kTextRawOff, text_code.data(), text_code.size());
  for (uint32_t i = 0; i < kRdataSize; ++i) {
    pe[kRdataRawOff + i] = static_cast<uint8_t>((i * 73u + 19u) ^ (i >> 2));
  }
  for (uint32_t i = 0; i < kDataSize; ++i) {
    pe[kDataRawOff + i] = static_cast<uint8_t>((i * 37u + 0xA5u) ^ (i >> 1));
  }
  return pe;
}

}  // namespace

TEST(SleighLLVMTest, FuzzCrashX86LifterDataMemParity) {
  // Exact x86 function from fuzz_crashes_x86/bug_0001_lifter_data_mem_mismatch.txt:
  // reads 3 cdecl stack args ([esp+4], [esp+8], [esp+0xC]), runs cvtsi2ss/ucomiss/setnb,
  // and updates .data at 0x00403018.
  const std::vector<uint8_t> code = {
      0x8b, 0x44, 0x24, 0x04, 0x8b, 0x4c, 0x24, 0x08, 0x8b, 0x54, 0x24, 0x0c, 0x39, 0xc8, 0x83, 0xe2, 0x08, 0x66, 0x89,
      0xd1, 0x09, 0xc1, 0xf3, 0x0f, 0x2a, 0xc0, 0xf3, 0x0f, 0x2a, 0xc9, 0x0f, 0x2e, 0xc1, 0x0f, 0x93, 0xc1, 0x0f, 0xb6,
      0xc9, 0x31, 0xc8, 0xba, 0x18, 0x30, 0x40, 0x00, 0x33, 0x02, 0x01, 0x0a, 0x33, 0x02, 0x31, 0xc8, 0x01, 0xd0, 0xc3,
  };
  constexpr karyo::VA kEntryVa = 0x00401000ULL;
  constexpr karyo::VA kDataVa = 0x00403000ULL;

  const auto orig_pe_bytes = build_regression_pe32(code);
  auto orig_img = karyo::PEImage::load_bytes(orig_pe_bytes, "fuzz_x86_orig.exe");

  karyo::Disassembler dis(karyo::Arch::X86);
  karyo::LLVMLifter lifter(karyo::Arch::X86);
  auto cfg = dis.build_cfg(orig_img->base_overlay(), kEntryVa, {}, 128);
  karyo::LiftOptions lopts;
  lopts.opt_pipeline =
      "stack_promote,function(mem2reg,instcombine),overlay_fold,partial_reg_cleanup,mba_simplify,default<O2>";
  auto mod = lifter.lift_cfg(cfg, orig_img->base_overlay(), "fuzz_fn", lopts);
  std::string verr;
  ASSERT_TRUE(mod->verify(&verr)) << verr;
  // Caller-frame accesses via @llvm.addressofreturnaddress() must remain in addrspace(0),
  // never cast to target PE virtual memory addrspace(1).
  {
    const std::string ir = mod->to_ir_string();
    EXPECT_EQ(ir.find("to ptr addrspace(1),"), std::string::npos)
        << "Caller-frame pointer should stay in addrspace(0), not addrspace(1):\n"
        << ir;
  }

  karyo::FunctionPatchSpec spec;
  spec.original_va = kEntryVa;
  spec.symbol_name = "fuzz_fn";
  spec.coff_object = mod->emit_coff_object();
  auto [rep, patched_pe_bytes] = karyo::PEPatcher::patch_pe_to_memory(orig_pe_bytes, {spec});
  auto patched_img = karyo::PEImage::load_bytes(patched_pe_bytes, "fuzz_x86_patched.exe");

  const std::vector<std::array<uint64_t, 4>> inputs = {
      {0, 0, 0, 0},
      {1, 1, 1, 1},
      {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0x7FFFFFFFFFFFFFFFULL},
      {0x0123456789ABCDEFULL, 0, 0xFEDCBA9876543210ULL, 7},
      {0xDEADBEEFCAFEBABEULL, 8, 0x00000000FFFFFFFFULL, 16},
      {0x8000000000000001ULL, 31, 0x00FF00FF00FF00FFULL, 63},
      {0x5555555555555555ULL, 64, 0xAAAAAAAAAAAAAAAAULL, 0xFF},
  };

  karyo::MicroEmulator emu(karyo::Arch::X86);
  for (size_t i = 0; i < inputs.size(); ++i) {
    karyo::EmulationOptions eopts;
    eopts.max_insns = 65536;
    eopts.record_trace = false;
    eopts.stub_iat = false;
    eopts.snapshot_ranges = {{kDataVa, 64}};
    eopts.stack_args = {inputs[i][0] & 0xFFFFFFFFULL, inputs[i][1] & 0xFFFFFFFFULL, inputs[i][2] & 0xFFFFFFFFULL};
    eopts.initial_regs["EBX"] = 0x11223344ULL;
    eopts.initial_regs["EBP"] = 0x55667788ULL;
    eopts.initial_regs["ESI"] = 0x99AABBCCULL;
    eopts.initial_regs["EDI"] = 0xDDEEFF01ULL;

    auto orig_res = emu.emulate(*orig_img, kEntryVa, nullptr, eopts);
    ASSERT_TRUE(orig_res.halted_cleanly) << "orig failed on input #" << i << ": " << orig_res.error;
    auto patched_res = emu.emulate(*patched_img, kEntryVa, nullptr, eopts);
    ASSERT_TRUE(patched_res.halted_cleanly)
        << "patched failed on input #" << i << ": " << patched_res.error << "\nIR:\n"
        << mod->to_ir_string();

    ASSERT_TRUE(orig_res.final_regs.contains("eax"));
    ASSERT_TRUE(patched_res.final_regs.contains("eax"));
    EXPECT_EQ(patched_res.final_regs.at("eax") & 0xFFFFFFFFULL, orig_res.final_regs.at("eax") & 0xFFFFFFFFULL)
        << "EAX mismatch on input #" << i << "\nIR:\n"
        << mod->to_ir_string();
    EXPECT_EQ(patched_res.final_regs.at("esp") & 0xFFFFFFFFULL, orig_res.final_regs.at("esp") & 0xFFFFFFFFULL)
        << "ESP mismatch on input #" << i;
    for (const char* rn : {"ebx", "ebp", "esi", "edi"}) {
      EXPECT_EQ(patched_res.final_regs.at(rn) & 0xFFFFFFFFULL, orig_res.final_regs.at(rn) & 0xFFFFFFFFULL)
          << rn << " mismatch on input #" << i;
    }
    ASSERT_TRUE(orig_res.snapshots.contains(kDataVa));
    ASSERT_TRUE(patched_res.snapshots.contains(kDataVa));
    EXPECT_EQ(patched_res.snapshots.at(kDataVa), orig_res.snapshots.at(kDataVa))
        << ".data 64-byte snapshot mismatch on input #" << i << "\nIR:\n"
        << mod->to_ir_string();
  }
}

TEST(SleighLLVMTest, FuzzCrashX64ConcolicRepStosbDataMemParity) {
  // Exact x86-64 function from fuzz_crashes_x64/bug_0001_concolic_data_mem_mismatch.txt:
  // writes local stack slots, runs `rep stosb` over [rsp+0..rsp+rcx-1], reads [rsp+6] in a
  // diamond Jcc, shifts edx by cl, and updates .data at 0x140003008.
  const std::vector<uint8_t> code = {
      0x48, 0x83, 0xec, 0x40, 0x48, 0x89, 0x0c, 0x24, 0x48, 0x89, 0x54, 0x24, 0x08, 0x4c, 0x89, 0x44, 0x24, 0x10, 0x4c,
      0x89, 0x4c, 0x24, 0x18, 0x48, 0x89, 0x4c, 0x24, 0x20, 0x48, 0x89, 0x54, 0x24, 0x28, 0x4c, 0x89, 0x44, 0x24, 0x30,
      0x4c, 0x89, 0x4c, 0x24, 0x38, 0x48, 0x89, 0xc8, 0x49, 0x89, 0xd2, 0x4d, 0x89, 0xc3, 0x48, 0x39, 0xd1, 0x57, 0x48,
      0x8d, 0x7c, 0x24, 0x08, 0x48, 0x83, 0xe1, 0x0f, 0xfc, 0xf3, 0xaa, 0x5f, 0x48, 0x39, 0xd0, 0x7b, 0x0e, 0x03, 0x44,
      0x24, 0x06, 0x0f, 0xba, 0xe0, 0x0b, 0x49, 0x83, 0xfa, 0x80, 0xeb, 0x05, 0x66, 0x33, 0x4c, 0x24, 0x06, 0xd3, 0xca,
      0x49, 0xba, 0x08, 0x30, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00, 0x49, 0x33, 0x02, 0x49, 0x01, 0x12, 0x4d, 0x8b, 0x1a,
      0x4c, 0x31, 0xd8, 0x48, 0x31, 0xc8, 0x48, 0x01, 0xd0, 0x4c, 0x31, 0xc0, 0x4c, 0x01, 0xc8, 0x4c, 0x31, 0xd0, 0x4c,
      0x01, 0xd8, 0x48, 0x33, 0x04, 0x24, 0x48, 0x03, 0x44, 0x24, 0x10, 0x48, 0x83, 0xc4, 0x40, 0xc3,
  };
  constexpr karyo::VA kEntryVa = 0x140001000ULL;
  constexpr karyo::VA kDataVa = 0x140003000ULL;

  const auto orig_pe_bytes = build_regression_pe64(code);
  auto orig_img = karyo::PEImage::load_bytes(orig_pe_bytes, "fuzz_x64_orig.exe");

  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::ConcolicExplorer explorer(*orig_img, dis, lifter.sleigh());
  karyo::ConcolicOptions copts;
  copts.entry_va = kEntryVa;
  copts.func_name = "fuzz_fn";
  copts.post_opt.level = karyo::ConcolicOptLevel::Full;
  copts.budgets.max_nodes = 256;
  copts.num_args = 4;
  copts.symbolic_regs = {"RCX", "RDX", "R8", "R9"};

  auto concolic_rep = explorer.explore(orig_img->base_overlay(), copts);
  ASSERT_NE(concolic_rep.module, nullptr);
  std::string verr;
  ASSERT_TRUE(concolic_rep.module->verify(&verr)) << verr;

  karyo::FunctionPatchSpec spec;
  spec.original_va = kEntryVa;
  spec.symbol_name = "fuzz_fn";
  spec.coff_object = concolic_rep.module->emit_coff_object();
  auto [rep, patched_pe_bytes] = karyo::PEPatcher::patch_pe_to_memory(orig_pe_bytes, {spec});
  auto patched_img = karyo::PEImage::load_bytes(patched_pe_bytes, "fuzz_x64_patched.exe");

  const std::vector<std::array<uint64_t, 4>> inputs = {
      {0, 0, 0, 0},
      {1, 1, 1, 1},
      {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0x7FFFFFFFFFFFFFFFULL},
      {0x0123456789ABCDEFULL, 0, 0xFEDCBA9876543210ULL, 7},
      {0xDEADBEEFCAFEBABEULL, 8, 0x00000000FFFFFFFFULL, 16},
      {0x8000000000000001ULL, 31, 0x00FF00FF00FF00FFULL, 63},
      {0x5555555555555555ULL, 64, 0xAAAAAAAAAAAAAAAAULL, 0xFF},
  };

  karyo::MicroEmulator emu(karyo::Arch::X86_64);
  for (size_t i = 0; i < inputs.size(); ++i) {
    karyo::EmulationOptions eopts;
    eopts.max_insns = 65536;
    eopts.record_trace = false;
    eopts.stub_iat = false;
    eopts.snapshot_ranges = {{kDataVa, 64}};
    eopts.initial_regs["RCX"] = inputs[i][0];
    eopts.initial_regs["RDX"] = inputs[i][1];
    eopts.initial_regs["R8"] = inputs[i][2];
    eopts.initial_regs["R9"] = inputs[i][3];
    eopts.initial_regs["RBX"] = 0x1111222233334444ULL;
    eopts.initial_regs["RBP"] = 0x5555666677778888ULL;
    eopts.initial_regs["RSI"] = 0x9999AAAABBBBCCCCULL;
    eopts.initial_regs["RDI"] = 0xDDDDEEEEFFFF0001ULL;
    eopts.initial_regs["R12"] = 0x1212121234343434ULL;
    eopts.initial_regs["R13"] = 0x5656565678787878ULL;
    eopts.initial_regs["R14"] = 0x9A9A9A9ABCBCBCBCULL;
    eopts.initial_regs["R15"] = 0xDEDEDEDEF0F0F0F0ULL;

    auto orig_res = emu.emulate(*orig_img, kEntryVa, nullptr, eopts);
    ASSERT_TRUE(orig_res.halted_cleanly) << "orig failed on input #" << i << ": " << orig_res.error;
    auto patched_res = emu.emulate(*patched_img, kEntryVa, nullptr, eopts);
    ASSERT_TRUE(patched_res.halted_cleanly)
        << "patched failed on input #" << i << ": " << patched_res.error << "\nIR:\n"
        << concolic_rep.module->to_ir_string();

    ASSERT_TRUE(orig_res.final_regs.contains("rax"));
    ASSERT_TRUE(patched_res.final_regs.contains("rax"));
    EXPECT_EQ(patched_res.final_regs.at("rax"), orig_res.final_regs.at("rax"))
        << "RAX mismatch on input #" << i << "\nIR:\n"
        << concolic_rep.module->to_ir_string();
    EXPECT_EQ(patched_res.final_regs.at("rsp"), orig_res.final_regs.at("rsp")) << "RSP mismatch on input #" << i;
    for (const char* rn : {"rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15"}) {
      EXPECT_EQ(patched_res.final_regs.at(rn), orig_res.final_regs.at(rn)) << rn << " mismatch on input #" << i;
    }
    ASSERT_TRUE(orig_res.snapshots.contains(kDataVa));
    ASSERT_TRUE(patched_res.snapshots.contains(kDataVa));
    EXPECT_EQ(patched_res.snapshots.at(kDataVa), orig_res.snapshots.at(kDataVa))
        << ".data 64-byte snapshot mismatch on input #" << i << "\nIR:\n"
        << concolic_rep.module->to_ir_string();
  }
}

TEST(SleighLLVMTest, ConcolicDynamicStackStoreNoCrossSpaceAliasing) {
  // x86-64 function with a local stack slot written statically, then overwritten via a dynamic
  // register index (`[rsp + rdx]`, inputs 0..7) that must alias the same stack frame and NOT split
  // across `%karyo_cstack` (addrspace(0)) and a separate `%karyo_local_frame` (addrspace(1)):
  //   sub rsp, 0x40               ; 48 83 ec 40
  //   mov [rsp], rcx              ; 48 89 0c 24
  //   mov [rsp + rdx], r8b        ; 44 88 04 14
  //   mov rax, [rsp]              ; 48 8b 04 24
  //   add rsp, 0x40               ; 48 83 c4 40
  //   ret                         ; c3
  const std::vector<uint8_t> code = {
      0x48, 0x83, 0xec, 0x40, 0x48, 0x89, 0x0c, 0x24, 0x44, 0x88, 0x04,
      0x14, 0x48, 0x8b, 0x04, 0x24, 0x48, 0x83, 0xc4, 0x40, 0xc3,
  };
  constexpr karyo::VA kEntryVa = 0x140001000ULL;

  const auto orig_pe_bytes = build_regression_pe64(code);
  auto orig_img = karyo::PEImage::load_bytes(orig_pe_bytes, "dyn_stk_orig.exe");

  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::ConcolicExplorer explorer(*orig_img, dis, lifter.sleigh());
  karyo::ConcolicOptions copts;
  copts.entry_va = kEntryVa;
  copts.func_name = "dyn_stk_fn";
  copts.post_opt.level = karyo::ConcolicOptLevel::Full;
  copts.budgets.max_nodes = 128;
  copts.num_args = 4;
  copts.symbolic_regs = {"RCX", "RDX", "R8", "R9"};

  auto concolic_rep = explorer.explore(orig_img->base_overlay(), copts);
  ASSERT_NE(concolic_rep.module, nullptr);
  std::string verr;
  ASSERT_TRUE(concolic_rep.module->verify(&verr)) << verr;

  // Must not leave a separate %karyo_local_frame cast into addrspace(1).
  const std::string ir = concolic_rep.module->to_ir_string();
  EXPECT_EQ(ir.find("local_frame_base"), std::string::npos) << "Unexpected cross-space local_frame_base in IR:\n" << ir;

  karyo::FunctionPatchSpec spec;
  spec.original_va = kEntryVa;
  spec.symbol_name = "dyn_stk_fn";
  spec.coff_object = concolic_rep.module->emit_coff_object();
  auto [rep, patched_pe_bytes] = karyo::PEPatcher::patch_pe_to_memory(orig_pe_bytes, {spec});
  auto patched_img = karyo::PEImage::load_bytes(patched_pe_bytes, "dyn_stk_patched.exe");

  const std::vector<std::array<uint64_t, 4>> inputs = {
      {0x1122334455667788ULL, 0, 0xAA, 0},
      {0x1122334455667788ULL, 1, 0xBB, 0},
      {0x1122334455667788ULL, 3, 0xCC, 0},
      {0x1122334455667788ULL, 7, 0xDD, 0},
  };

  karyo::MicroEmulator emu(karyo::Arch::X86_64);
  for (size_t i = 0; i < inputs.size(); ++i) {
    karyo::EmulationOptions eopts;
    eopts.max_insns = 65536;
    eopts.record_trace = false;
    eopts.stub_iat = false;
    eopts.initial_regs["RCX"] = inputs[i][0];
    eopts.initial_regs["RDX"] = inputs[i][1];
    eopts.initial_regs["R8"] = inputs[i][2];
    eopts.initial_regs["R9"] = inputs[i][3];

    auto orig_res = emu.emulate(*orig_img, kEntryVa, nullptr, eopts);
    ASSERT_TRUE(orig_res.halted_cleanly) << orig_res.error;
    auto patched_res = emu.emulate(*patched_img, kEntryVa, nullptr, eopts);
    ASSERT_TRUE(patched_res.halted_cleanly) << patched_res.error << "\nIR:\n" << ir;
    EXPECT_EQ(patched_res.final_regs.at("rax"), orig_res.final_regs.at("rax"))
        << "RAX mismatch on input #" << i << " (stale stack load across dynamic store!)\nIR:\n"
        << ir;
  }
}

TEST(SleighLLVMTest, DeadFlagElimPreservesFlagsAcrossDirectAndIndirectCallsInReturnBlock) {
  auto check_case = [](const std::vector<uint8_t>& code, const std::string& name, const std::string& expected_callee) {
    constexpr karyo::VA kEntryVa = 0x140001000ULL;
    karyo::OverlayMap ov;
    ov.add_region(kEntryVa, code, karyo::MemoryMutability::Constant);

    karyo::Disassembler dis(karyo::Arch::X86_64);
    auto cfg = dis.build_cfg(ov, kEntryVa);
    ASSERT_EQ(cfg.blocks.size(), 1u) << name;
    ASSERT_TRUE(cfg.blocks.at(kEntryVa).is_return_block) << name;

    karyo::LLVMLifter lifter(karyo::Arch::X86_64);
    karyo::LiftOptions opts;
    opts.eliminate_dead_flags = true;
    opts.promote_registers = false;
    opts.fold_overlay_constants = false;
    opts.opt_pipeline = "";

    auto mod = lifter.lift_cfg(cfg, ov, name, opts);
    ASSERT_NE(mod, nullptr) << name;
    std::string verr;
    ASSERT_TRUE(mod->verify(&verr)) << name << ": " << verr;

    llvm::Function* fn = mod->module().getFunction(name);
    ASSERT_NE(fn, nullptr) << name;

    bool saw_cf_set_before_call = false;
    bool saw_call = false;
    for (const auto& BB : *fn) {
      if (BB.getName() == "entry") continue;
      for (const auto& I : BB) {
        if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (st->getPointerOperand()->getName() == "CF") {
            if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(st->getValueOperand())) {
              if (ci->getZExtValue() == 1 && !saw_call) {
                saw_cf_set_before_call = true;
              }
            }
          }
        }
        if (const auto* call = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (const auto* callee = call->getCalledFunction()) {
            if (callee->getName().contains(expected_callee)) {
              saw_call = true;
            }
          }
        }
      }
    }

    EXPECT_TRUE(saw_call) << name << " missing expected call\n" << mod->to_ir_string();
    EXPECT_TRUE(saw_cf_set_before_call) << name << ": CF=1 store before call was deleted by dead-flag elimination!\n"
                                        << mod->to_ir_string();
  };

  // Direct call in return block: stc; call +0x10; ret
  check_case({0xF9, 0xE8, 0x10, 0x00, 0x00, 0x00, 0xC3}, "stc_call_direct_ret", "__karyo_va_");
  // Indirect call in return block: stc; call rcx; ret
  check_case({0xF9, 0xFF, 0xD1, 0xC3}, "stc_call_indirect_ret", "karyo.call_indirect");
}

TEST(SleighLLVMTest, DeadFlagElimPreservesLoadProducingFlagInReturnBlock) {
  constexpr karyo::VA kEntryVa = 0x140001000ULL;
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);

  auto cf_vn = lifter.sleigh().register_varnode("CF");
  auto rcx_vn = lifter.sleigh().register_varnode("RCX");
  auto rip_vn = lifter.sleigh().register_varnode("RIP");
  ASSERT_TRUE(cf_vn.has_value());
  ASSERT_TRUE(rcx_vn.has_value());
  ASSERT_TRUE(rip_vn.has_value());

  karyo::PCodeOp load_to_cf;
  load_to_cf.opcode = static_cast<uint32_t>(ghidra::CPUI_LOAD);
  load_to_cf.output = *cf_vn;
  load_to_cf.inputs = {
      karyo::PCodeVarnode{karyo::VarnodeSpace::Const, 0, 8, ""},
      *rcx_vn,
  };

  karyo::PCodeOp ret_op;
  ret_op.opcode = static_cast<uint32_t>(ghidra::CPUI_RETURN);
  ret_op.inputs = {*rip_vn};

  karyo::PCodeInsn insn;
  insn.va = kEntryVa;
  insn.length = 1;
  insn.ops = {load_to_cf, ret_op};

  karyo::PCodeBlock pblock;
  pblock.start_va = kEntryVa;
  pblock.insns = {insn};

  karyo::BasicBlock bb;
  bb.start_va = kEntryVa;
  bb.end_va = kEntryVa + 1;
  bb.is_return_block = true;

  karyo::CFG cfg;
  cfg.entry_va = kEntryVa;
  cfg.blocks[kEntryVa] = bb;

  std::map<karyo::VA, karyo::PCodeBlock> pcode_blocks;
  pcode_blocks[kEntryVa] = pblock;

  karyo::OverlayMap ov;
  karyo::LiftOptions opts;
  opts.eliminate_dead_flags = true;
  opts.promote_registers = false;
  opts.fold_overlay_constants = false;
  opts.opt_pipeline = "";

  auto mod = lifter.lift_pcode_cfg(cfg, pcode_blocks, ov, "load_flag_ret", opts);
  ASSERT_NE(mod, nullptr);
  std::string verr;
  ASSERT_TRUE(mod->verify(&verr)) << verr;

  llvm::Function* fn = mod->module().getFunction("load_flag_ret");
  ASSERT_NE(fn, nullptr);

  bool saw_target_mem_load = false;
  for (const auto& BB : *fn) {
    if (BB.getName() == "entry") continue;
    for (const auto& I : BB) {
      if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        if (ld->getPointerAddressSpace() == 1) {
          saw_target_mem_load = true;
        }
      }
    }
  }

  EXPECT_TRUE(saw_target_mem_load) << "CPUI_LOAD producing flag CF was dropped by dead-flag elimination!\n"
                                   << mod->to_ir_string();
}

TEST(SleighLLVMTest, LiftUnmappedAndBoundaryBytes) {
  karyo::SleighEngine sleigh(karyo::Arch::X86_64);

  // 1. Unmapped VA must throw instead of silently zero-filling (which would decode `00 00` = `add [rax], al`).
  karyo::OverlayMap empty_ov;
  EXPECT_THROW(sleigh.lift_insn(empty_ov, 0x140009000ULL), std::runtime_error);

  // 2. Truncated multi-byte instruction at end of mapped region (`48 8B` needs ModRM byte past end) must throw.
  karyo::OverlayMap trunc_ov;
  trunc_ov.add_region(0x140001FFEULL, {0x48, 0x8B}, karyo::MemoryMutability::Constant, "trunc");
  EXPECT_THROW(sleigh.lift_insn(trunc_ov, 0x140001FFEULL), std::runtime_error);

  // 3. Valid 1-byte `ret` (`0xC3`) at the very last byte of a mapped region must still succeed.
  karyo::OverlayMap boundary_ov;
  boundary_ov.add_region(0x140001FFFULL, {0xC3}, karyo::MemoryMutability::Constant, "boundary_ret");
  auto insn = sleigh.lift_insn(boundary_ov, 0x140001FFFULL);
  EXPECT_EQ(insn.va, 0x140001FFFULL);
  EXPECT_EQ(insn.length, 1u);
  EXPECT_FALSE(insn.ops.empty());
}

TEST(SleighLLVMTest, ConcurrentLiftInsnThreadSafe) {
  karyo::SleighEngine sleigh(karyo::Arch::X86_64);

  // Distinct instruction encodings with known byte lengths:
  //   mov rax, rcx (3), xor rax, rdx (3), bsf rax, rcx (4), ret (1)
  const std::vector<std::pair<std::vector<uint8_t>, uint32_t>> samples = {
      {{0x48, 0x89, 0xC8}, 3},
      {{0x48, 0x31, 0xD0}, 3},
      {{0x48, 0x0F, 0xBC, 0xC1}, 4},
      {{0xC3}, 1},
  };

  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  constexpr int kThreads = 4;
  constexpr int kIters = 200;

  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      for (int i = 0; i < kIters; ++i) {
        const auto& [bytes, expected_len] = samples[static_cast<size_t>((t + i) % samples.size())];
        karyo::OverlayMap ov;
        const karyo::VA va = 0x140010000ULL + static_cast<karyo::VA>(t * 0x1000 + i * 16);
        ov.add_region(va, bytes, karyo::MemoryMutability::Constant, "mt");
        try {
          auto insn = sleigh.lift_insn(ov, va);
          if (insn.length != expected_len || insn.ops.empty()) {
            ++failures;
          }
        } catch (...) {
          ++failures;
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_EQ(failures.load(), 0);
}

TEST(SleighLLVMTest, PostLiftNoLeakedPoisonInvariant) {
  auto parse_and_check = [](const std::string& ir, bool expect_ok, const char* label) {
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr) << label;
    std::string verr;
    ASSERT_TRUE(mod->verify(&verr)) << label << " LLVM verify failed: " << verr;

    std::string perr;
    bool ok_member = mod->verify_no_leaked_poison(&perr);
    std::string perr_free;
    bool ok_free = karyo::verify_no_leaked_poison(mod->module(), &perr_free);
    EXPECT_EQ(ok_member, ok_free) << label;
    EXPECT_EQ(ok_member, expect_ok) << label << " err=" << perr;
    if (!expect_ok) {
      EXPECT_FALSE(perr.empty()) << label << " should report diagnostic context";
    }
  };

  // 1. Direct `ret i32 poison` -> rejected.
  parse_and_check(R"(
    define i32 @ret_poison() {
    entry:
      ret i32 poison
    }
  )",
                  false, "ret_poison");

  // 2. Arithmetic operand `add i32 %x, poison` -> rejected.
  parse_and_check(R"(
    define i32 @add_poison(i32 %x) {
    entry:
      %r = add i32 %x, poison
      ret i32 %r
    }
  )",
                  false, "add_poison");

  // 3. Constant aggregate / vector containing poison -> rejected.
  parse_and_check(R"(
    define <2 x i32> @const_vec_poison() {
    entry:
      ret <2 x i32> <i32 1, i32 poison>
    }
  )",
                  false, "const_vec_poison");

  parse_and_check(R"(
    define { i32, i32 } @const_struct_poison() {
    entry:
      ret { i32, i32 } { i32 1, i32 poison }
    }
  )",
                  false, "const_struct_poison");

  // 4. Partially-overwritten insertelement <4 x i32> poison (lanes 0, 1, 2 only — lane 3 missing) -> rejected.
  parse_and_check(R"(
    define <4 x i32> @partial_ie(i32 %a, i32 %b, i32 %c) {
    entry:
      %v0 = insertelement <4 x i32> poison, i32 %a, i32 0
      %v1 = insertelement <4 x i32> %v0, i32 %b, i32 1
      %v2 = insertelement <4 x i32> %v1, i32 %c, i32 2
      ret <4 x i32> %v2
    }
  )",
                  false, "partial_ie");

  // 5. Duplicate lane insertelement (4 inserts, lane 3 still missing) -> rejected.
  parse_and_check(R"(
    define <4 x i32> @dup_lane_ie(i32 %a, i32 %b, i32 %c, i32 %d) {
    entry:
      %v0 = insertelement <4 x i32> poison, i32 %a, i32 0
      %v1 = insertelement <4 x i32> %v0, i32 %b, i32 0
      %v2 = insertelement <4 x i32> %v1, i32 %c, i32 1
      %v3 = insertelement <4 x i32> %v2, i32 %d, i32 2
      ret <4 x i32> %v3
    }
  )",
                  false, "dup_lane_ie");

  // 6. Dynamic index insertelement -> rejected.
  parse_and_check(R"(
    define <2 x i32> @dyn_idx_ie(i32 %a, i32 %b, i32 %idx) {
    entry:
      %v0 = insertelement <2 x i32> poison, i32 %a, i32 %idx
      %v1 = insertelement <2 x i32> %v0, i32 %b, i32 1
      ret <2 x i32> %v1
    }
  )",
                  false, "dyn_idx_ie");

  // 7. Partially-overwritten insertvalue {i32, i32} poison (index 0 only) -> rejected.
  parse_and_check(R"(
    define { i32, i32 } @partial_iv(i32 %a) {
    entry:
      %s0 = insertvalue { i32, i32 } poison, i32 %a, 0
      ret { i32, i32 } %s0
    }
  )",
                  false, "partial_iv");

  // 8. Mid-chain leak on insertelement (v0 stored before lane 1 written) -> rejected.
  parse_and_check(R"(
    define <2 x i32> @mid_chain_ie_leak(i32 %a, i32 %b, ptr %p) {
    entry:
      %v0 = insertelement <2 x i32> poison, i32 %a, i32 0
      store <2 x i32> %v0, ptr %p
      %v1 = insertelement <2 x i32> %v0, i32 %b, i32 1
      ret <2 x i32> %v1
    }
  )",
                  false, "mid_chain_ie_leak");

  // 9. Mid-chain leak on insertvalue -> rejected.
  parse_and_check(R"(
    define { i32, i32 } @mid_chain_iv_leak(i32 %a, i32 %b, ptr %p) {
    entry:
      %s0 = insertvalue { i32, i32 } poison, i32 %a, 0
      store { i32, i32 } %s0, ptr %p
      %s1 = insertvalue { i32, i32 } %s0, i32 %b, 1
      ret { i32, i32 } %s1
    }
  )",
                  false, "mid_chain_iv_leak");

  // 10. Completely-overwritten insertelement <4 x i32> poison (lanes 0..3) -> accepted.
  parse_and_check(R"(
    define <4 x i32> @complete_ie(i32 %a, i32 %b, i32 %c, i32 %d) {
    entry:
      %v0 = insertelement <4 x i32> poison, i32 %a, i32 0
      %v1 = insertelement <4 x i32> %v0, i32 %b, i32 1
      %v2 = insertelement <4 x i32> %v1, i32 %c, i32 2
      %v3 = insertelement <4 x i32> %v2, i32 %d, i32 3
      ret <4 x i32> %v3
    }
  )",
                  true, "complete_ie");

  // 11. Completely-overwritten insertvalue {i32, i32} poison and nested {i32, {i16, i16}} -> accepted.
  parse_and_check(R"(
    define { i32, i32 } @complete_iv(i32 %a, i32 %b) {
    entry:
      %s0 = insertvalue { i32, i32 } poison, i32 %a, 0
      %s1 = insertvalue { i32, i32 } %s0, i32 %b, 1
      ret { i32, i32 } %s1
    }
  )",
                  true, "complete_iv");

  parse_and_check(R"(
    define { i32, { i16, i16 } } @complete_nested_iv(i32 %a, i16 %b, i16 %c) {
    entry:
      %s0 = insertvalue { i32, { i16, i16 } } poison, i32 %a, 0
      %s1 = insertvalue { i32, { i16, i16 } } %s0, i16 %b, 1, 0
      %s2 = insertvalue { i32, { i16, i16 } } %s1, i16 %c, 1, 1
      ret { i32, { i16, i16 } } %s2
    }
  )",
                  true, "complete_nested_iv");

  // 12. Real freshly lifted x86-64 SIMD function (`movdqu xmm0, [rcx]; pxor xmm0, xmm1; paddd xmm0, xmm1; ret`)
  // must pass the automatic post-lift invariant check inside LLVMLifter::lift_pcode_cfg() and explicit check.
  const std::vector<uint8_t> simd_code = {
      0xF3, 0x0F, 0x6F, 0x01,  // movdqu xmm0, [rcx]
      0x66, 0x0F, 0xEF, 0xC1,  // pxor xmm0, xmm1
      0x66, 0x0F, 0xFE, 0xC1,  // paddd xmm0, xmm1
      0xC3,                    // ret
  };
  constexpr karyo::VA kSimdVa = 0x140020000ULL;
  karyo::OverlayMap ov;
  ov.add_region(kSimdVa, simd_code, karyo::MemoryMutability::Constant, "simd_fn");

  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::CFG cfg = dis.build_cfg(ov, kSimdVa);

  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::LiftOptions opts;
  opts.promote_registers = false;
  opts.fold_overlay_constants = false;
  opts.opt_pipeline = "";

  auto lifted = lifter.lift_cfg(cfg, ov, "simd_poison_check", opts);
  ASSERT_NE(lifted, nullptr);
  std::string perr;
  EXPECT_TRUE(lifted->verify_no_leaked_poison(&perr)) << perr;
}

TEST(SleighLLVMTest, ConcolicOptionsNormalizeForX86FixesStackSentinelAndTeb) {
  karyo::ConcolicOptions opts;
  opts.normalize_for_arch(karyo::Arch::X86_64);
  EXPECT_EQ(opts.stack_base, 0x5000000F0000ULL);
  EXPECT_EQ(opts.stack_top, 0x500000100000ULL);
  EXPECT_EQ(opts.sentinel_va, 0x000000500000FFFFULL);
  EXPECT_EQ(opts.teb_base, 0x7FFDF0000000ULL);

  opts.normalize_for_arch(karyo::Arch::X86);
  EXPECT_EQ(opts.stack_base, 0x500F0000ULL);
  EXPECT_EQ(opts.stack_top, 0x50100000ULL);
  EXPECT_EQ(opts.sentinel_va, 0x5000FFFFULL);
  EXPECT_EQ(opts.teb_base, 0x7FFDF000ULL);
  EXPECT_LE(opts.teb_base, UINT32_MAX);

  // Explicit custom values must not be overwritten.
  karyo::ConcolicOptions custom;
  custom.stack_base = 0x10000000ULL;
  custom.stack_top = 0x10010000ULL;
  custom.sentinel_va = 0x1000FFFFULL;
  custom.teb_base = 0x7FFE0000ULL;
  custom.normalize_for_arch(karyo::Arch::X86);
  EXPECT_EQ(custom.stack_base, 0x10000000ULL);
  EXPECT_EQ(custom.stack_top, 0x10010000ULL);
  EXPECT_EQ(custom.sentinel_va, 0x1000FFFFULL);
  EXPECT_EQ(custom.teb_base, 0x7FFE0000ULL);

  // End-to-end 32-bit x86 concolic exploration reading fs:[0x30] with default ConcolicOptions
  // must automatically normalize teb_base/stack/sentinel and lower to addrspace(257).
  const std::vector<uint8_t> code = {
      0x64, 0xA1, 0x30, 0x00, 0x00, 0x00,  // mov eax, dword ptr fs:[0x30]
      0xC3,                                // ret
  };
  auto img = karyo::PEImage::from_raw_code(karyo::Arch::X86, 0x00400000ULL, 0x00401000ULL, code);
  karyo::Disassembler dis(karyo::Arch::X86);
  karyo::SleighEngine sleigh(karyo::Arch::X86);
  karyo::ConcolicExplorer explorer(*img, dis, sleigh);

  karyo::ConcolicOptions run_opts;
  run_opts.entry_va = 0x00401000ULL;
  auto rep = explorer.explore(img->base_overlay(), run_opts);
  ASSERT_NE(rep.module, nullptr);
  std::string err;
  EXPECT_TRUE(rep.module->verify(&err)) << err;
  std::string ir = rep.module->to_ir_string();
  EXPECT_NE(ir.find("addrspace(257)"), std::string::npos) << ir;
}

TEST(SleighLLVMTest, UnifiedPCodeDCEPreservesLoadsAndByteGranularUniques) {
  constexpr uint64_t kZF = 0x206ULL;
  constexpr uint64_t kCF = 0x200ULL;
  std::unordered_set<uint64_t> flags = {kZF, kCF};

  karyo::PCodeVarnode ram_space{karyo::VarnodeSpace::Const, 1, 8};
  karyo::PCodeVarnode addr_reg{karyo::VarnodeSpace::Register, 0, 8};
  karyo::PCodeVarnode dead_uniq{karyo::VarnodeSpace::Unique, 0x1000, 4};
  karyo::PCodeVarnode dead_zf{karyo::VarnodeSpace::Register, kZF, 1};
  karyo::PCodeVarnode uniq_wide{karyo::VarnodeSpace::Unique, 0x2000, 4};
  karyo::PCodeVarnode uniq_mid_byte{karyo::VarnodeSpace::Unique, 0x2002, 1};
  karyo::PCodeVarnode dst_reg{karyo::VarnodeSpace::Register, 8, 1};
  karyo::PCodeVarnode const_one{karyo::VarnodeSpace::Const, 1, 4};

  auto make_block = [&]() {
    karyo::PCodeBlock blk;
    blk.start_va = 0x140001000ULL;

    karyo::PCodeInsn insn0;
    insn0.va = 0x140001000ULL;
    insn0.length = 4;
    // Op 0: CPUI_LOAD into dead unique -> MUST be kept (LOAD is impure).
    insn0.ops.push_back(karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_LOAD), dead_uniq, {ram_space, addr_reg}});
    // Op 1: CPUI_LOAD into dead flag -> MUST be kept (LOAD is impure).
    insn0.ops.push_back(karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_LOAD), dead_zf, {ram_space, addr_reg}});
    // Op 2: Pure op writing 4-byte Unique[0x2000..0x2004) whose byte 0x2002 is read by Op 3 -> MUST be kept!
    insn0.ops.push_back(karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_INT_ADD), uniq_wide, {addr_reg, const_one}});
    // Op 3: Copy middle byte Unique[0x2002] to non-flag register -> kept.
    insn0.ops.push_back(karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), dst_reg, {uniq_mid_byte}});
    // Op 4: Pure dead flag write overwritten by Op 5 -> MUST be eliminated!
    insn0.ops.push_back(karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), dead_zf, {const_one}});
    // Op 5: Final flag write -> kept when flags_live_at_exit=true, eliminated when flags_live_at_exit=false.
    insn0.ops.push_back(karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), dead_zf, {const_one}});
    blk.insns.push_back(std::move(insn0));
    return blk;
  };

  // Mode 1: flags_live_at_exit = false (e.g., returning block in LLVMLifter)
  {
    auto blk = make_block();
    karyo::eliminate_dead_pcode_ops(blk, flags, /*flags_live_at_exit=*/false);
    ASSERT_EQ(blk.insns.size(), 1u);
    // Ops 0, 1 (LOADs), 2 (wide unique), 3 (copy to reg) kept; Ops 4 & 5 (pure dead ZF writes) eliminated.
    ASSERT_EQ(blk.insns[0].ops.size(), 4u);
    EXPECT_EQ(blk.insns[0].ops[0].opcode, static_cast<uint32_t>(ghidra::CPUI_LOAD));
    EXPECT_EQ(blk.insns[0].ops[1].opcode, static_cast<uint32_t>(ghidra::CPUI_LOAD));
    EXPECT_EQ(blk.insns[0].ops[2].opcode, static_cast<uint32_t>(ghidra::CPUI_INT_ADD));
    EXPECT_EQ(blk.insns[0].ops[3].opcode, static_cast<uint32_t>(ghidra::CPUI_COPY));
  }

  // Mode 2: flags_live_at_exit = true (e.g., ConcolicExplorer / non-returning block)
  {
    auto blk = make_block();
    karyo::eliminate_dead_pcode_ops(blk, flags, /*flags_live_at_exit=*/true);
    ASSERT_EQ(blk.insns.size(), 1u);
    // Ops 0, 1 (LOADs), 2, 3, and 5 kept; Op 4 (overwritten pure ZF write) eliminated.
    ASSERT_EQ(blk.insns[0].ops.size(), 5u);
    EXPECT_EQ(blk.insns[0].ops[0].opcode, static_cast<uint32_t>(ghidra::CPUI_LOAD));
    EXPECT_EQ(blk.insns[0].ops[1].opcode, static_cast<uint32_t>(ghidra::CPUI_LOAD));
    EXPECT_EQ(blk.insns[0].ops[2].opcode, static_cast<uint32_t>(ghidra::CPUI_INT_ADD));
    EXPECT_EQ(blk.insns[0].ops[3].opcode, static_cast<uint32_t>(ghidra::CPUI_COPY));
    EXPECT_EQ(blk.insns[0].ops[4].opcode, static_cast<uint32_t>(ghidra::CPUI_COPY));
  }
}

TEST(SleighLLVMTest, EmitCoffObjectUsesAuthoritativeImageBoundsAcross256MBBoundary) {
  // Image spans [0x14FF00000, 0x150002000), crossing the 256 MB boundary 0x150000000.
  // Function at 0x14FF01000 loads a mutable global at 0x150001000 (RIP-relative disp = 0xFFFF9):
  //   0x14FF01000: mov rax, [rip + 0xFFFF9]  ; target = 0x14FF01007 + 0xFFFF9 = 0x150001000
  //   0x14FF01007: ret
  constexpr karyo::VA kImageBase = 0x14FF00000ULL;
  constexpr karyo::VA kEntryVa = 0x14FF01000ULL;
  constexpr karyo::VA kDataVa = 0x150001000ULL;
  constexpr karyo::VA kImageEnd = 0x150002000ULL;

  const std::vector<uint8_t> code = {
      0x48, 0x8B, 0x05, 0xF9, 0xFF, 0x0F, 0x00,  // mov rax, [rip + 0xFFFF9]
      0xC3,                                      // ret
  };
  const std::vector<uint8_t> data(8, 0x42);

  karyo::OverlayMap ov;
  ov.add_region(kEntryVa, code, karyo::MemoryMutability::Constant, ".text");
  ov.add_region(kDataVa, data, karyo::MemoryMutability::Mutable, ".data");

  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(ov, kEntryVa);

  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::LiftOptions opts;
  opts.image_base = kImageBase;
  opts.image_end = kImageEnd;
  auto lm = lifter.lift_cfg(cfg, ov, "cross_256mb_fn", opts);
  ASSERT_NE(lm, nullptr);
  EXPECT_EQ(lm->image_base(), kImageBase);
  EXPECT_EQ(lm->image_end(), kImageEnd);

  auto coff = lm->emit_coff_object();
  ASSERT_GT(coff.size(), 64u);
  std::string coff_str(reinterpret_cast<const char*>(coff.data()), coff.size());
  EXPECT_NE(coff_str.find("__karyo_va_150001000"), std::string::npos)
      << "Expected __karyo_va_150001000 COFF symbol across 256MB boundary";
}

TEST(SleighLLVMTest, StackProbeChkstkDetectedViaStructuredOperands) {
  // x86-64:
  //   0x140001000: mov eax, 0x2000       (B8 00 20 00 00)
  //   0x140001005: call 0x140002000      (E8 F6 0F 00 00)
  //   0x14000100A: sub rsp, rax          (48 29 C4)
  //   0x14000100D: add rsp, 0x2000       (48 81 C4 00 20 00 00)
  //   0x140001014: mov rax, rcx          (48 89 C8)
  //   0x140001017: ret                   (C3)
  const std::vector<uint8_t> chkstk_code = {
      0xB8, 0x00, 0x20, 0x00, 0x00, 0xE8, 0xF6, 0x0F, 0x00, 0x00, 0x48, 0x29,
      0xC4, 0x48, 0x81, 0xC4, 0x00, 0x20, 0x00, 0x00, 0x48, 0x89, 0xC8, 0xC3,
  };
  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, chkstk_code, karyo::MemoryMutability::Constant, ".text");
  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(ov, 0x140001000ULL);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::LiftOptions opts;
  opts.model_stack_probes = true;
  auto lm = lifter.lift_cfg(cfg, ov, "chkstk_fn", opts);
  ASSERT_NE(lm, nullptr);
  std::string ir = lm->to_ir_string();
  EXPECT_EQ(ir.find("__karyo_va_140002000"), std::string::npos) << ir;

  // Negative case: `call 0x140002000; sub rsp, rdx` must NOT be treated as __chkstk!
  const std::vector<uint8_t> non_chkstk_code = {
      0xB8, 0x00, 0x20, 0x00, 0x00, 0xE8, 0xF6, 0x0F, 0x00, 0x00, 0x48, 0x29,
      0xD4, 0x48, 0x81, 0xC4, 0x00, 0x20, 0x00, 0x00, 0x48, 0x89, 0xC8, 0xC3,
  };
  karyo::OverlayMap ov2;
  ov2.add_region(0x140001000ULL, non_chkstk_code, karyo::MemoryMutability::Constant, ".text");
  auto cfg2 = dis.build_cfg(ov2, 0x140001000ULL);
  auto lm2 = lifter.lift_cfg(cfg2, ov2, "non_chkstk_fn", opts);
  ASSERT_NE(lm2, nullptr);
  std::string ir2 = lm2->to_ir_string();
  EXPECT_NE(ir2.find("__karyo_va_140002000"), std::string::npos) << ir2;
}

TEST(SleighLLVMTest, FuncSummaryPrefixedStdcallRetAndCanonicalGpr) {
  karyo::Disassembler dis32(karyo::Arch::X86);

  // Prefixed `rep ret 0x10` (F3 C2 10 00): must extract stdcall_pop_bytes == 16 via decoded operands.
  {
    const std::vector<uint8_t> rep_ret16 = {
        0xB8, 0x01, 0x00, 0x00, 0x00,  // mov eax, 1
        0xF3, 0xC2, 0x10, 0x00,        // rep ret 0x10
    };
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, rep_ret16, karyo::MemoryMutability::Constant, ".text");
    auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(sum.analyzed);
    EXPECT_FALSE(sum.is_noreturn);
    EXPECT_EQ(sum.stdcall_pop_bytes, 16u);
  }

  // Operand-size prefixed `66 C2 08 00` (`ret 0x08`): must extract stdcall_pop_bytes == 8.
  {
    const std::vector<uint8_t> pref_ret8 = {
        0x31, 0xC0,              // xor eax, eax
        0x66, 0xC2, 0x08, 0x00,  // data16 ret 0x08
    };
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, pref_ret8, karyo::MemoryMutability::Constant, ".text");
    auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(sum.analyzed);
    EXPECT_FALSE(sum.is_noreturn);
    EXPECT_EQ(sum.stdcall_pop_bytes, 8u);
  }

  // `__fastfail` (`int 0x29`, CD 29): must be recognized structurally as noreturn trap.
  {
    const std::vector<uint8_t> fastfail = {
        0xB9, 0x05, 0x00, 0x00, 0x00,  // mov ecx, 5
        0xCD, 0x29,                    // int 0x29
    };
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, fastfail, karyo::MemoryMutability::Constant, ".text");
    auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(sum.analyzed);
    EXPECT_TRUE(sum.is_noreturn);
  }

  // Canonical GPR mapping lives in x86_reg_layout.hpp.
  EXPECT_EQ(karyo::canonical_gpr("eax", karyo::Arch::X86_64), "RAX");
  EXPECT_EQ(karyo::canonical_gpr("AL", karyo::Arch::X86_64), "RAX");
  EXPECT_EQ(karyo::canonical_gpr("ah", karyo::Arch::X86_64), "RAX");
  EXPECT_EQ(karyo::canonical_gpr("sil", karyo::Arch::X86_64), "RSI");
  EXPECT_EQ(karyo::canonical_gpr("r8d", karyo::Arch::X86_64), "R8");
  EXPECT_EQ(karyo::canonical_gpr("R15b", karyo::Arch::X86_64), "R15");
  EXPECT_EQ(karyo::canonical_gpr("ax", karyo::Arch::X86), "EAX");
  EXPECT_EQ(karyo::canonical_gpr("dl", karyo::Arch::X86), "EDX");
  EXPECT_EQ(karyo::canonical_gpr("xmm0", karyo::Arch::X86_64), "");
  EXPECT_EQ(karyo::canonical_gpr("r8", karyo::Arch::X86), "");
}

TEST(SleighLLVMTest, X86SetccDeclarativeTableAndFlagCorrelation) {
  // Reject non-SETcc mnemonics (including CET `setssbsy`).
  EXPECT_FALSE(karyo::is_x86_setcc_mnemonic("setssbsy"));
  EXPECT_FALSE(karyo::is_x86_setcc_mnemonic("set"));
  EXPECT_FALSE(karyo::is_x86_setcc_mnemonic("mov"));
  EXPECT_FALSE(karyo::is_x86_setcc_mnemonic(""));
  EXPECT_TRUE(karyo::x86_setcc_implied_flags("setssbsy", true).empty());
  EXPECT_TRUE(karyo::x86_setcc_implied_flags("setssbsy", false).empty());

  // Accept all x86 SETcc forms and aliases.
  const std::array<const char*, 30> all_setcc = {
      "seto",  "setno", "setb",  "setc",   "setnae", "setae",  "setnb", "setnc", "sete", "setz",
      "setne", "setnz", "setbe", "setna",  "seta",   "setnbe", "sets",  "setns", "setp", "setpe",
      "setnp", "setpo", "setl",  "setnge", "setge",  "setnl",  "setle", "setng", "setg", "setnle",
  };
  for (const char* mn : all_setcc) {
    EXPECT_TRUE(karyo::is_x86_setcc_mnemonic(mn)) << "Expected SETcc: " << mn;
  }

  auto expect_flags = [](std::string_view mn, bool taken,
                         std::initializer_list<std::pair<const char*, uint8_t>> expected) {
    auto got = karyo::x86_setcc_implied_flags(mn, taken);
    ASSERT_EQ(got.size(), expected.size()) << mn << " taken=" << taken;
    size_t i = 0;
    for (const auto& [ename, eval] : expected) {
      EXPECT_STREQ(got[i].name, ename) << mn;
      EXPECT_EQ(got[i].value, eval) << mn;
      ++i;
    }
  };

  expect_flags("sete", true, {{"ZF", 1}});
  expect_flags("setz", false, {{"ZF", 0}});
  expect_flags("setne", true, {{"ZF", 0}});
  expect_flags("setnz", false, {{"ZF", 1}});
  expect_flags("setb", true, {{"CF", 1}});
  expect_flags("setc", false, {{"CF", 0}});
  expect_flags("setae", true, {{"CF", 0}});
  expect_flags("setnc", false, {{"CF", 1}});
  expect_flags("sets", true, {{"SF", 1}});
  expect_flags("setns", true, {{"SF", 0}});
  expect_flags("seto", true, {{"OF", 1}});
  expect_flags("setno", true, {{"OF", 0}});
  expect_flags("setp", true, {{"PF", 1}});
  expect_flags("setpo", true, {{"PF", 0}});
  expect_flags("setbe", true, {});
  expect_flags("setbe", false, {{"CF", 0}, {"ZF", 0}});
  expect_flags("seta", true, {{"CF", 0}, {"ZF", 0}});
  expect_flags("seta", false, {});
  expect_flags("setle", true, {});
  expect_flags("setle", false, {{"ZF", 0}});
  expect_flags("setg", true, {{"ZF", 0}});
  expect_flags("setg", false, {});
  expect_flags("setl", true, {});
  expect_flags("setge", false, {});
}

TEST(SleighLLVMTest, DivUnderO2LoopAndCSEDoesNotEmitUnconditionalTrap) {
  // 1. Loop with loop-invariant symbolic division (`a / b`): under `default<O2>`, LICM must NOT
  //    cause COFF lowering to emit an unconditional trap.
  const std::vector<uint8_t> loop_code = {
      0x41, 0x89, 0xCA,  // mov r10d, ecx  (a)
      0x41, 0x89, 0xD3,  // mov r11d, edx  (b)
      0x45, 0x31, 0xC9,  // xor r9d, r9d   (sum = 0)
      0x45, 0x85, 0xC0,  // test r8d, r8d
      0x74, 0x10,        // jz done (+16)
      // loop (offset 14):
      0x44, 0x89, 0xD0,  // mov eax, r10d
      0x31, 0xD2,        // xor edx, edx
      0x41, 0xF7, 0xF3,  // div r11d
      0x41, 0x01, 0xC1,  // add r9d, eax
      0x41, 0xFF, 0xC8,  // dec r8d
      0x75, 0xF0,        // jnz loop (-16 -> offset 14)
      // done (offset 30):
      0x44, 0x89, 0xC8,  // mov eax, r9d
      0xC3               // ret
  };
  constexpr karyo::VA kEntryVa = 0x140001000ULL;
  const auto orig_pe = build_regression_pe64(loop_code);
  auto orig_img = karyo::PEImage::load_bytes(orig_pe, "div_o2_loop_orig.exe");
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(orig_img->base_overlay(), kEntryVa);
  karyo::LiftOptions lopts;
  lopts.opt_pipeline = "default<O2>";
  auto mod = lifter.lift_cfg(cfg, orig_img->base_overlay(), "div_loop", lopts);
  std::string verr;
  ASSERT_TRUE(mod->verify(&verr)) << verr;

  karyo::FunctionPatchSpec spec;
  spec.original_va = kEntryVa;
  spec.symbol_name = "div_loop";
  spec.coff_object = mod->emit_coff_object();
  auto [rep, patched_pe] = karyo::PEPatcher::patch_pe_to_memory(orig_pe, {spec});
  auto patched_img = karyo::PEImage::load_bytes(patched_pe, "div_o2_loop_patched.exe");

  karyo::MicroEmulator emu(karyo::Arch::X86_64);
  karyo::EmulationOptions eopts;
  eopts.initial_regs = {{"RCX", 20}, {"RDX", 5}, {"R8", 3}};
  auto r_ok = emu.emulate(*patched_img, kEntryVa, nullptr, eopts);
  ASSERT_TRUE(r_ok.halted_cleanly) << "Valid division trapped under default<O2>: " << r_ok.error << "\n"
                                   << mod->to_ir_string();
  EXPECT_EQ(r_ok.final_regs.at("rax") & 0xFFFFFFFFULL, 12ULL);

  karyo::EmulationOptions eopts_zero;
  eopts_zero.initial_regs = {{"RCX", 20}, {"RDX", 0}, {"R8", 1}};
  auto r_zero = emu.emulate(*patched_img, kEntryVa, nullptr, eopts_zero);
  EXPECT_FALSE(r_zero.halted_cleanly) << "Division by zero must still trap";

  // 2. Conditional division inside a loop (`if (i & 1) acc += a / b`) where LICM hoists
  //    speculative `div_fault(a, b)` into `entry` while leaving `select` inside the loop body:
  //    must NEVER compile to an unconditional trap in `entry`.
  auto lm = std::make_unique<karyo::LiftedModule>(karyo::Arch::X86_64, "div_licm", kEntryVa);
  auto& ctx = lm->context();
  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  auto* fn = llvm::Function::Create(llvm::FunctionType::get(i64_ty, {i64_ty, i64_ty, i64_ty}, false),
                                    llvm::Function::ExternalLinkage, "div_licm", lm->module());
  auto* entry_bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  auto* loop_bb = llvm::BasicBlock::Create(ctx, "loop", fn);
  auto* then_bb = llvm::BasicBlock::Create(ctx, "then", fn);
  auto* latch_bb = llvm::BasicBlock::Create(ctx, "latch", fn);
  auto* exit_bb = llvm::BasicBlock::Create(ctx, "exit", fn);

  llvm::IRBuilder<> eb(entry_bb);
  llvm::Value* guard_slot = eb.CreateAlloca(i64_ty);
  eb.CreateStore(eb.getInt64(0), guard_slot);
  eb.CreateBr(loop_bb);

  llvm::IRBuilder<> lpb(loop_bb);
  auto* idx_phi = lpb.CreatePHI(i64_ty, 2);
  auto* acc_phi = lpb.CreatePHI(i64_ty, 2);
  idx_phi->addIncoming(lpb.getInt64(0), entry_bb);
  acc_phi->addIncoming(lpb.getInt64(0), entry_bb);
  llvm::Value* is_odd = lpb.CreateICmpNE(lpb.CreateAnd(idx_phi, lpb.getInt64(1)), lpb.getInt64(0));
  lpb.CreateCondBr(is_odd, then_bb, latch_bb);

  llvm::IRBuilder<> tb(then_bb);
  (void)tb.CreateLoad(i64_ty, guard_slot, /*isVolatile=*/true);
  llvm::Value* q = karyo::lower_pure_pcode_op(tb, lm->module(), static_cast<uint32_t>(ghidra::CPUI_INT_DIV),
                                              {fn->getArg(0), fn->getArg(1)}, 8);
  llvm::Value* next_acc_then = tb.CreateAdd(acc_phi, q);
  llvm::BasicBlock* then_cont_bb = tb.GetInsertBlock();
  tb.CreateBr(latch_bb);

  llvm::IRBuilder<> lcb(latch_bb);
  auto* next_acc = lcb.CreatePHI(i64_ty, 2);
  next_acc->addIncoming(acc_phi, loop_bb);
  next_acc->addIncoming(next_acc_then, then_cont_bb);
  llvm::Value* next_idx = lcb.CreateAdd(idx_phi, lcb.getInt64(1));
  idx_phi->addIncoming(next_idx, latch_bb);
  acc_phi->addIncoming(next_acc, latch_bb);
  lcb.CreateCondBr(lcb.CreateICmpULT(next_idx, fn->getArg(2)), loop_bb, exit_bb);

  llvm::IRBuilder<> exb(exit_bb);
  exb.CreateRet(next_acc);

  ASSERT_TRUE(lm->verify(&verr)) << verr;
  lm->run_passes("default<O2>");
  karyo::FunctionPatchSpec cse_spec;
  cse_spec.original_va = kEntryVa;
  cse_spec.symbol_name = "div_licm";
  cse_spec.coff_object = lm->emit_coff_object();
  auto [cse_rep, cse_pe] = karyo::PEPatcher::patch_pe_to_memory(orig_pe, {cse_spec});
  auto cse_img = karyo::PEImage::load_bytes(cse_pe, "div_licm.exe");
  karyo::EmulationOptions cse_opts;
  cse_opts.initial_regs = {{"RCX", 42}, {"RDX", 7}, {"R8", 4}};
  auto cse_ok = emu.emulate(*cse_img, kEntryVa, nullptr, cse_opts);
  ASSERT_TRUE(cse_ok.halted_cleanly) << "LICM-hoisted division trapped on valid inputs: " << cse_ok.error << "\n"
                                     << lm->to_ir_string();
  EXPECT_EQ(cse_ok.final_regs.at("rax"), 12ULL);

  // When R8 == 0, the loop executes 0 iterations (then_bb is never entered), so even RDX == 0 must not trap!
  karyo::EmulationOptions skip_opts;
  skip_opts.initial_regs = {{"RCX", 42}, {"RDX", 0}, {"R8", 0}};
  auto skip_ok = emu.emulate(*cse_img, kEntryVa, nullptr, skip_opts);
  ASSERT_TRUE(skip_ok.halted_cleanly) << "Zero-trip loop trapped eagerly on unused div_fault:\n" << lm->to_ir_string();
  EXPECT_EQ(skip_ok.final_regs.at("rax"), 0ULL);

  // When R8 == 4 and RDX == 0, iteration 1 enters then_bb and MUST trap on division by zero.
  karyo::EmulationOptions trap_opts;
  trap_opts.initial_regs = {{"RCX", 42}, {"RDX", 0}, {"R8", 4}};
  auto trap_res = emu.emulate(*cse_img, kEntryVa, nullptr, trap_opts);
  EXPECT_FALSE(trap_res.halted_cleanly) << "Conditional div-by-zero did not trap:\n" << lm->to_ir_string();

  // 3. InstCombine's foldOpIntoSelect pushes `add(select(def, 0, div_fault(0, b)), 1)` into
  //    `select(def, 1, add(div_fault(0, b), 1))`, breaking matching_select so lower_div_faults_to_traps
  //    emits an unconditional trap even for valid non-zero divisors under `default<O2>`.
  const std::vector<uint8_t> inc_div_code = {
      0x31, 0xC0,  // xor eax, eax
      0x31, 0xD2,  // xor edx, edx
      0xF7, 0xF1,  // div ecx
      0xFF, 0xC0,  // inc eax
      0xC3         // ret
  };
  const auto inc_pe = build_regression_pe64(inc_div_code);
  auto inc_img = karyo::PEImage::load_bytes(inc_pe, "inc_div_orig.exe");
  auto inc_cfg = dis.build_cfg(inc_img->base_overlay(), kEntryVa);
  auto inc_mod = lifter.lift_cfg(inc_cfg, inc_img->base_overlay(), "inc_div", lopts);
  ASSERT_TRUE(inc_mod->verify(&verr)) << verr;
  karyo::FunctionPatchSpec inc_spec;
  inc_spec.original_va = kEntryVa;
  inc_spec.symbol_name = "inc_div";
  inc_spec.coff_object = inc_mod->emit_coff_object();
  auto [inc_rep, inc_patched_pe] = karyo::PEPatcher::patch_pe_to_memory(inc_pe, {inc_spec});
  auto inc_patched_img = karyo::PEImage::load_bytes(inc_patched_pe, "inc_div_patched.exe");

  karyo::EmulationOptions inc_ok_opts;
  inc_ok_opts.initial_regs = {{"RCX", 5}};
  auto inc_ok = emu.emulate(*inc_patched_img, kEntryVa, nullptr, inc_ok_opts);
  ASSERT_TRUE(inc_ok.halted_cleanly) << "Valid divisor RCX=5 trapped unconditionally under default<O2>: "
                                     << inc_ok.error << "\n"
                                     << inc_mod->to_ir_string();
  EXPECT_EQ(inc_ok.final_regs.at("rax") & 0xFFFFFFFFULL, 1ULL);

  karyo::EmulationOptions inc_zero_opts;
  inc_zero_opts.initial_regs = {{"RCX", 0}};
  auto inc_zero = emu.emulate(*inc_patched_img, kEntryVa, nullptr, inc_zero_opts);
  EXPECT_FALSE(inc_zero.halted_cleanly) << "Zero divisor RCX=0 must still trap";
}

TEST(SleighLLVMTest, ClobberRegNotHoistedOutOfLoopByO2) {
  const std::string ir = R"(
declare void @ext_tick()
declare i64 @karyo.intrinsic.clobber_reg.i64(i32, i64)

define i64 @loop_clobber(i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %acc_next, %loop ]
  call void @ext_tick()
  %c = call i64 @karyo.intrinsic.clobber_reg.i64(i32 0, i64 1)
  %dead = call i64 @karyo.intrinsic.clobber_reg.i64(i32 8, i64 2)
  %acc_next = xor i64 %acc, %c
  %next = add i64 %i, 1
  %cond = icmp ult i64 %next, %n
  br i1 %cond, label %loop, label %exit

exit:
  ret i64 %acc_next
}
)";
  // Build through karyo::intrinsics so the canonical declaration attributes are applied.
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  auto* old_fn = mod->module().getFunction("karyo.intrinsic.clobber_reg.i64");
  ASSERT_NE(old_fn, nullptr);
  old_fn->setName("old_clob");
  auto canon = karyo::intrinsics::get_or_insert_clobber_reg(mod->module(), 64);
  for (llvm::User* u : llvm::make_early_inc_range(old_fn->users())) {
    if (auto* ci = llvm::dyn_cast<llvm::CallInst>(u)) {
      ci->setCalledFunction(canon);
    }
  }
  old_fn->eraseFromParent();

  mod->run_passes("default<O2>");
  auto* fn = mod->module().getFunction("loop_clobber");
  ASSERT_NE(fn, nullptr);
  auto* entry_bb = &fn->getEntryBlock();
  for (auto& I : *entry_bb) {
    if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
      if (ci->getCalledFunction() && ci->getCalledFunction()->getName().starts_with("karyo.intrinsic.clobber_reg")) {
        FAIL() << "clobber_reg was hoisted into entry block by default<O2>:\n" << mod->to_ir_string();
      }
    }
  }
  uint32_t remaining = 0;
  for (auto& bb : *fn) {
    for (auto& I : bb) {
      if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
        if (ci->getCalledFunction() && ci->getCalledFunction()->getName().starts_with("karyo.intrinsic.clobber_reg")) {
          ++remaining;
        }
      }
    }
  }
  EXPECT_EQ(remaining, 1u) << "Expected live clobber kept in loop and dead clobber DCE'd:\n" << mod->to_ir_string();
}

TEST(SleighLLVMTest, UnloweredUseropRejectedByCoffAndPatcher) {
  // `rdmsr` (`0F 32`) lowers via SLEIGH CPUI_CALLOTHER userop; must be rejected fail-closed at COFF & PEPatcher.
  const std::vector<uint8_t> rdmsr_code = {
      0x0F, 0x32,  // rdmsr
      0xC3,        // ret
  };
  constexpr karyo::VA kEntryVa = 0x140001000ULL;
  const auto pe_bytes = build_regression_pe64(rdmsr_code);
  auto img = karyo::PEImage::load_bytes(pe_bytes, "rdmsr.exe");
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(img->base_overlay(), kEntryVa);
  auto mod = lifter.lift_cfg(cfg, img->base_overlay(), "sub_rdmsr");
  ASSERT_NE(mod, nullptr);
  EXPECT_THROW((void)mod->emit_coff_object(), std::runtime_error)
      << "emit_coff_object must reject unlowered SLEIGH userop:\n"
      << mod->to_ir_string();

  const std::string raw_ir = R"(
declare i64 @karyo.intrinsic.rdmsr()
define i64 @sub_140001000() {
entry:
  %v = call i64 @karyo.intrinsic.rdmsr()
  ret i64 %v
}
)";
  auto raw_mod = karyo::LiftedModule::from_ir(raw_ir, karyo::Arch::X86_64, kEntryVa);
  ASSERT_NE(raw_mod, nullptr);
  EXPECT_THROW((void)raw_mod->emit_coff_object(), std::runtime_error)
      << "emit_coff_object must fail closed on unknown karyo.intrinsic.* declarations";

  // Also verify PEPatcher independently rejects unlowered karyo.intrinsic.* symbols in COFF
  // (synthesize an unlowered symbol in COFF bytes to test PEPatcher isolation cleanly).
  const std::string ext_ir = R"(
declare i64 @placeholder_intr_op()
define i64 @sub_140001000() {
entry:
  %v = call i64 @placeholder_intr_op()
  ret i64 %v
}
)";
  auto ext_mod = karyo::LiftedModule::from_ir(ext_ir, karyo::Arch::X86_64, kEntryVa);
  ASSERT_NE(ext_mod, nullptr);
  karyo::FunctionPatchSpec spec;
  spec.original_va = kEntryVa;
  spec.symbol_name = "sub_140001000";
  spec.coff_object = ext_mod->emit_coff_object();
  const std::string needle = "placeholder_intr_op";
  const std::string repl = "karyo.intrinsic.foo";
  static_assert(19 == 19);
  auto it = std::search(spec.coff_object.begin(), spec.coff_object.end(), needle.begin(), needle.end());
  ASSERT_NE(it, spec.coff_object.end()) << "Expected placeholder symbol in COFF bytes";
  std::copy(repl.begin(), repl.end(), it);
  EXPECT_THROW((void)karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {spec}), std::runtime_error)
      << "PEPatcher must fail closed on unlowered karyo.intrinsic.* symbols instead of linking intr_noop";
}

TEST(SleighLLVMTest, LifterClobbersCallerSavedRegsAcrossCalls) {
  // x64: mov ecx, 0x1234; call 0x140002000; mov eax, ecx; ret
  const std::vector<uint8_t> x64_read_clobbered = {
      0xB9, 0x34, 0x12, 0x00, 0x00,  // mov ecx, 0x1234
      0xE8, 0xF6, 0x0F, 0x00, 0x00,  // call 0x140002000
      0x89, 0xC8,                    // mov eax, ecx
      0xC3,                          // ret
  };
  karyo::OverlayMap ov64;
  ov64.add_region(0x140001000ULL, x64_read_clobbered, karyo::MemoryMutability::Constant, ".text");
  karyo::Disassembler dis64(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter64(karyo::Arch::X86_64);
  karyo::LiftOptions opts64;
  opts64.opt_pipeline = "default<O2>";
  auto lm64 = lifter64.lift_cfg(dis64.build_cfg(ov64, 0x140001000ULL), ov64, "caller_clobber_x64", opts64);
  ASSERT_NE(lm64, nullptr);
  std::string ir64 = lm64->to_ir_string();
  EXPECT_EQ(ir64.find("ret i64 4660"), std::string::npos) << "LLVMLifter failed to clobber volatile RCX across call:\n"
                                                          << ir64;

  // Well-formed x64 caller ignoring RCX post-call must still emit COFF cleanly.
  const std::vector<uint8_t> x64_clean = {
      0xB9, 0x34, 0x12, 0x00, 0x00,  // mov ecx, 0x1234
      0xE8, 0xF6, 0x0F, 0x00, 0x00,  // call 0x140002000
      0xB8, 0x2A, 0x00, 0x00, 0x00,  // mov eax, 42
      0xC3,                          // ret
  };
  karyo::OverlayMap ov64_ok;
  ov64_ok.add_region(0x140001000ULL, x64_clean, karyo::MemoryMutability::Constant, ".text");
  auto lm64_ok = lifter64.lift_cfg(dis64.build_cfg(ov64_ok, 0x140001000ULL), ov64_ok, "caller_ok_x64", opts64);
  ASSERT_NE(lm64_ok, nullptr);
  EXPECT_FALSE(lm64_ok->emit_coff_object().empty());

  // x86: mov ecx, 0x1234; call 0x00402000; mov eax, ecx; ret
  const std::vector<uint8_t> x86_read_clobbered = {
      0xB9, 0x34, 0x12, 0x00, 0x00,  // mov ecx, 0x1234
      0xE8, 0xF6, 0x0F, 0x00, 0x00,  // call 0x00402000
      0x89, 0xC8,                    // mov eax, ecx
      0xC3,                          // ret
  };
  karyo::OverlayMap ov32;
  ov32.add_region(0x00401000ULL, x86_read_clobbered, karyo::MemoryMutability::Constant, ".text");
  karyo::Disassembler dis32(karyo::Arch::X86);
  karyo::LLVMLifter lifter32(karyo::Arch::X86);
  karyo::LiftOptions opts32;
  opts32.opt_pipeline = "default<O2>";
  auto lm32 = lifter32.lift_cfg(dis32.build_cfg(ov32, 0x00401000ULL), ov32, "caller_clobber_x86", opts32);
  ASSERT_NE(lm32, nullptr);
  std::string ir32 = lm32->to_ir_string();
  EXPECT_EQ(ir32.find("ret i32 4660"), std::string::npos) << "LLVMLifter failed to clobber volatile ECX across call:\n"
                                                          << ir32;
}

TEST(SleighLLVMTest, LifterLowersGsAndFsSegmentAccessesToAddressSpaces) {
  // x64: mov rax, gs:[0x60]; ret
  const std::vector<uint8_t> gs_code = {0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00, 0xC3};
  karyo::OverlayMap ov64;
  ov64.add_region(0x140001000ULL, gs_code, karyo::MemoryMutability::Constant, ".text");
  karyo::Disassembler dis64(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter64(karyo::Arch::X86_64);
  auto lm64 = lifter64.lift_cfg(dis64.build_cfg(ov64, 0x140001000ULL), ov64, "gs_read_fn");
  ASSERT_NE(lm64, nullptr);
  std::string ir64 = lm64->to_ir_string();
  EXPECT_NE(ir64.find("addrspace(256)"), std::string::npos) << "Expected gs: access in addrspace(256):\n" << ir64;
  EXPECT_EQ(ir64.find("addrspace(1)"), std::string::npos) << "Must not dereference flat addrspace(1) for gs:[0x60]:\n"
                                                          << ir64;
  EXPECT_FALSE(lm64->emit_coff_object().empty());

  // x86: mov eax, fs:[0x30]; ret
  const std::vector<uint8_t> fs_code = {0x64, 0xA1, 0x30, 0x00, 0x00, 0x00, 0xC3};
  karyo::OverlayMap ov32;
  ov32.add_region(0x00401000ULL, fs_code, karyo::MemoryMutability::Constant, ".text");
  karyo::Disassembler dis32(karyo::Arch::X86);
  karyo::LLVMLifter lifter32(karyo::Arch::X86);
  auto lm32 = lifter32.lift_cfg(dis32.build_cfg(ov32, 0x00401000ULL), ov32, "fs_read_fn");
  ASSERT_NE(lm32, nullptr);
  std::string ir32 = lm32->to_ir_string();
  EXPECT_NE(ir32.find("addrspace(257)"), std::string::npos) << "Expected fs: access in addrspace(257):\n" << ir32;
  EXPECT_EQ(ir32.find("addrspace(1)"), std::string::npos) << "Must not dereference flat addrspace(1) for fs:[0x30]:\n"
                                                          << ir32;
  EXPECT_FALSE(lm32->emit_coff_object().empty());
}

TEST(SleighLLVMTest, LifterSelfLoopCondBranchPreservesFallthroughEdge) {
  // 0x140001000: test ecx, ecx  (85 C9)
  // 0x140001002: je 0x140001002 (74 FE)
  // 0x140001004: mov eax, 42    (B8 2A 00 00 00)
  // 0x140001009: ret            (C3)
  const std::vector<uint8_t> self_loop = {0x85, 0xC9, 0x74, 0xFE, 0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3};
  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, self_loop, karyo::MemoryMutability::Constant, ".text");
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::LiftOptions opts;
  opts.opt_pipeline = "default<O2>";
  auto lm = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "self_loop_fn", opts);
  ASSERT_NE(lm, nullptr);
  std::string ir = lm->to_ir_string();
  EXPECT_NE(ir.find("ret i64 42"), std::string::npos) << "74 FE self-loop clobbered its fallthrough edge:\n" << ir;
}

TEST(SleighLLVMTest, LifterModelStackProbesCrossBlockAndRequiresProbeSize) {
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::LiftOptions opts;
  opts.model_stack_probes = true;
  opts.opt_pipeline = "default<O2>";

  // Cross-block __chkstk: sub rsp, rax is in its own CFG block because jz targets it.
  // 0x00: mov eax, 0x1000   (B8 00 10 00 00)
  // 0x05: test ecx, ecx     (85 C9)
  // 0x07: jz 0x15           (74 0C)
  // 0x09: mov eax, 0x2000   (B8 00 20 00 00)
  // 0x0E: call 0x140002000  (E8 ED 0F 00 00)
  // 0x15: sub rsp, rax      (48 29 C4)  [Wait: 0x0E + 5 = 0x13! Adjust jz disp to 0x0A -> 0x09+0x0A=0x13]
  const std::vector<uint8_t> cross_chkstk = {
      0xB8, 0x00, 0x10, 0x00, 0x00,  // mov eax, 0x1000
      0x85, 0xC9,                    // test ecx, ecx
      0x74, 0x0A,                    // jz +0x0A -> 0x13
      0xB8, 0x00, 0x20, 0x00, 0x00,  // mov eax, 0x2000
      0xE8, 0xE8, 0x0F, 0x00, 0x00,  // call 0x140002000 (0x13 + 0x0FE8 = 0x1000 -> +0x140001000 = 0x140002000)
      0x48, 0x29, 0xC4,              // sub rsp, rax (@ 0x13)
      0x48, 0x01, 0xC4,              // add rsp, rax
      0xC3,                          // ret
  };
  karyo::OverlayMap ov1;
  ov1.add_region(0x140001000ULL, cross_chkstk, karyo::MemoryMutability::Constant, ".text");
  auto lm1 = lifter.lift_cfg(dis.build_cfg(ov1, 0x140001000ULL), ov1, "cross_chkstk", opts);
  ASSERT_NE(lm1, nullptr);
  std::string ir1 = lm1->to_ir_string();
  EXPECT_EQ(ir1.find("__karyo_va_140002000"), std::string::npos) << ir1;

  // Negative case: call without constant >= 0x1000 stack-probe size setup before it MUST NOT be stripped.
  const std::vector<uint8_t> no_probe_size = {
      0x48, 0x89, 0xD1,                          // mov rcx, rdx
      0xE8, 0xF8, 0x0F, 0x00, 0x00,              // call 0x140002000
      0x48, 0x29, 0xC4,                          // sub rsp, rax
      0x48, 0x81, 0xC4, 0x00, 0x20, 0x00, 0x00,  // add rsp, 0x2000
      0xC3,                                      // ret
  };
  karyo::OverlayMap ov2;
  ov2.add_region(0x140001000ULL, no_probe_size, karyo::MemoryMutability::Constant, ".text");
  auto lm2 = lifter.lift_cfg(dis.build_cfg(ov2, 0x140001000ULL), ov2, "not_chkstk", opts);
  ASSERT_NE(lm2, nullptr);
  std::string ir2 = lm2->to_ir_string();
  EXPECT_NE(ir2.find("__karyo_va_140002000"), std::string::npos)
      << "Call without probe size setup was mistakenly elided as __chkstk:\n"
      << ir2;
}

TEST(SleighLLVMTest, LifterAliasesOverlappingExtraRegAndUniqueVarnodes) {
  constexpr karyo::VA kEntryVa = 0x140001000ULL;
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  auto rax_vn = lifter.sleigh().register_varnode("RAX");
  auto rip_vn = lifter.sleigh().register_varnode("RIP");
  ASSERT_TRUE(rax_vn.has_value());
  ASSERT_TRUE(rip_vn.has_value());

  karyo::CFG cfg;
  cfg.entry_va = kEntryVa;
  karyo::BasicBlock bb;
  bb.start_va = kEntryVa;
  bb.end_va = kEntryVa + 1;
  bb.is_return_block = true;
  cfg.blocks[kEntryVa] = bb;

  // Non-canonical register offset 0x280: write 8 bytes, read high 4 bytes at 0x284, write Unique 8 bytes, read high 4
  // bytes.
  const karyo::PCodeVarnode extra8{karyo::VarnodeSpace::Register, 0x280, 8, "EXTRA8"};
  const karyo::PCodeVarnode extra4{karyo::VarnodeSpace::Register, 0x284, 4, "EXTRA4"};
  const karyo::PCodeVarnode uniq8{karyo::VarnodeSpace::Unique, 0x1000, 8, ""};
  const karyo::PCodeVarnode uniq4{karyo::VarnodeSpace::Unique, 0x1004, 4, ""};
  const karyo::PCodeVarnode eax_vn{rax_vn->space, rax_vn->offset, 4, "EAX"};

  karyo::PCodeInsn insn;
  insn.va = kEntryVa;
  insn.length = 1;
  insn.ops = {
      karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY),
                     extra8,
                     {karyo::PCodeVarnode{karyo::VarnodeSpace::Const, 0x1122334455667788ULL, 8,
                                          ""}}},  // KARYO-ALLOW: test pattern
      karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY),
                     uniq8,
                     {karyo::PCodeVarnode{karyo::VarnodeSpace::Const, 0x0102030400000000ULL, 8,
                                          ""}}},  // KARYO-ALLOW: test pattern
      karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_INT_ADD), eax_vn, {extra4, uniq4}},
      karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_RETURN), std::nullopt, {*rip_vn}},
  };

  std::map<karyo::VA, karyo::PCodeBlock> pblocks;
  pblocks[kEntryVa].start_va = kEntryVa;
  pblocks[kEntryVa].insns.push_back(std::move(insn));

  karyo::OverlayMap ov;
  karyo::LiftOptions opts;
  opts.eliminate_dead_flags = false;
  opts.opt_pipeline = "default<O2>";
  auto lm = lifter.lift_pcode_cfg(cfg, pblocks, ov, "overlap_extra_unique", opts);
  ASSERT_NE(lm, nullptr);
  std::string ir = lm->to_ir_string();
  // 0x11223344 + 0x01020304 = 0x12243648 = 304363080
  EXPECT_NE(ir.find("ret i64 304363080"), std::string::npos)
      << "Overlapping non-canonical register or Unique slices did not alias:\n"
      << ir;
}

TEST(SleighLLVMTest, ConcolicCmovccAtEndOfCachedBlockPreservesFalseArm) {
  // Construct a block exceeding 256 instructions so `cmove rax, rdx` sits at index 255 (`has_more_insns == false`):
  //   0..253: nop (0x90)
  //   254:    test ecx, ecx (85 C9)
  //   255:    cmove rax, rdx (48 0F 44 C2)
  //   256:    ret (C3)
  std::vector<uint8_t> code(254, 0x90);
  code.insert(code.end(), {0x85, 0xC9});              // test ecx, ecx
  code.insert(code.end(), {0x48, 0x0F, 0x44, 0xC2});  // cmove rax, rdx
  code.push_back(0xC3);                               // ret

  const auto pe_bytes = build_regression_pe64(code);
  auto img = karyo::PEImage::load_bytes(pe_bytes, "cmov_end_block.exe");
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::OverlayMap ov = img->base_overlay();

  karyo::SleighEngine sleigh(karyo::Arch::X86_64);
  karyo::ConcolicExplorer explorer(*img, dis, sleigh);
  karyo::ConcolicOptions copts;
  copts.entry_va = 0x140001000ULL;
  copts.func_name = "cmov_end_block";
  copts.initial_regs = {{"RAX", 100}};
  copts.symbolic_regs = {"RCX", "RDX"};
  copts.num_args = 2;
  auto rep = explorer.explore(ov, copts);
  ASSERT_NE(rep.module, nullptr);

  auto expected = karyo::LiftedModule::from_ir(R"(
define i64 @expected(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
  %c32 = trunc i64 %rcx to i32
  %z = icmp eq i32 %c32, 0
  %res = select i1 %z, i64 %rdx, i64 100
  ret i64 %res
}
)",
                                               karyo::Arch::X86_64);
  ASSERT_NE(expected, nullptr);
  auto eq = karyo::SmtEngine::verify_equiv(*rep.module, *expected);
  EXPECT_TRUE(eq.equivalent) << eq.reason << "\n" << rep.module->to_ir_string();
}

TEST(SleighLLVMTest, ConcolicCallotherInvalidatesVolatileStateAndWritableMem) {
  // sub rsp, 8; mov eax, 1; mov ecx, 77; mov dword ptr [rsp], 55; mov rdx, 0x140003000; mov dword ptr [rdx], 42;
  // syscall (0F 05, CALLOTHER clobbering RCX/R11/flags/mem/stack);
  // mov eax, [rdx]; add eax, [rsp]; add eax, ecx; add rsp, 8; ret
  const std::vector<uint8_t> code = {
      0x48, 0x83, 0xEC, 0x08,                                      // sub rsp, 8
      0xB8, 0x01, 0x00, 0x00, 0x00,                                // mov eax, 1
      0xB9, 0x4D, 0x00, 0x00, 0x00,                                // mov ecx, 77
      0xC7, 0x04, 0x24, 0x37, 0x00, 0x00, 0x00,                    // mov dword ptr [rsp], 55
      0x48, 0xBA, 0x00, 0x30, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,  // mov rdx, 0x140003000
      0xC7, 0x02, 0x2A, 0x00, 0x00, 0x00,                          // mov dword ptr [rdx], 42
      0x0F, 0x05,                                                  // syscall
      0x8B, 0x02,                                                  // mov eax, [rdx]
      0x03, 0x04, 0x24,                                            // add eax, [rsp]
      0x01, 0xC8,                                                  // add eax, ecx
      0x48, 0x83, 0xC4, 0x08,                                      // add rsp, 8
      0xC3,                                                        // ret
  };
  const auto pe_bytes = build_regression_pe64(code);
  auto img = karyo::PEImage::load_bytes(pe_bytes, "callother_inv.exe");
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::OverlayMap ov = img->base_overlay();

  karyo::SleighEngine sleigh(karyo::Arch::X86_64);
  karyo::ConcolicExplorer explorer(*img, dis, sleigh);
  karyo::ConcolicOptions copts;
  copts.entry_va = 0x140001000ULL;
  copts.func_name = "callother_inv";
  auto rep = explorer.explore(ov, copts);
  ASSERT_NE(rep.module, nullptr);
  EXPECT_EQ(rep.vm_exits, 1u);
  std::string ir = rep.module->to_ir_string();
  EXPECT_EQ(ir.find("ret i64 174"), std::string::npos)
      << "ConcolicExplorer kept stale concrete ECX/[0x140003000]/[rsp] across CPUI_CALLOTHER:\n"
      << ir;
  EXPECT_NE(ir.find("load i32, ptr"), std::string::npos)
      << "Expected live loads after stack/writable-mem invalidation across syscall:\n"
      << ir;
}

TEST(SleighLLVMTest, MergeVarnodeByteIntervalsUnifiesOverlaps) {
  std::vector<karyo::VarnodeByteSlot> raw = {
      {0x284, 4, "hi"},   {0x280, 8, "full"},   {0x290, 4, "adj"},    {0x300, 2, "lo2"},
      {0x301, 4, "mid4"}, {0x400, 40, "wide1"}, {0x420, 40, "wide2"},
  };
  auto merged = karyo::merge_varnode_byte_intervals(std::move(raw));
  ASSERT_EQ(merged.size(), 4u);
  EXPECT_EQ(merged[0].offset, 0x280u);
  EXPECT_EQ(merged[0].size, 8u);
  EXPECT_EQ(merged[1].offset, 0x290u);
  EXPECT_EQ(merged[1].size, 4u);
  EXPECT_EQ(merged[2].offset, 0x300u);
  EXPECT_EQ(merged[2].size, 5u);
  EXPECT_EQ(merged[3].offset, 0x400u);
  EXPECT_EQ(merged[3].size, 72u);
}

TEST(SleighLLVMTest, ShiftWidthPreservationInLoweringAndSmt) {
  const std::vector<std::pair<uint32_t, uint64_t>> const_cases = {
      {static_cast<uint32_t>(ghidra::CPUI_INT_LEFT), 0x00ULL},
      {static_cast<uint32_t>(ghidra::CPUI_INT_RIGHT), 0x00ULL},
      {static_cast<uint32_t>(ghidra::CPUI_INT_SRIGHT), 0xFFULL},
  };
  for (const auto& [opc, expected_bits] : const_cases) {
    auto lm = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
  ret i64 0
})",
                                           karyo::Arch::X86_64);
    ASSERT_NE(lm, nullptr);
    auto* f = lm->module().getFunction("f");
    llvm::IRBuilder<> B(&f->getEntryBlock().front());
    llvm::Value* lhs = B.getInt8(0x81);
    llvm::Value* rhs = B.getInt32(0x101);  // Truncating to i8 would yield shift by 1 instead of 257 >= 8!
    llvm::Value* sh = karyo::lower_pure_pcode_op(B, lm->module(), opc, {lhs, rhs}, 1);
    ASSERT_NE(sh, nullptr);
    llvm::Value* res = B.CreateZExt(sh, B.getInt64Ty());
    f->getEntryBlock().getTerminator()->eraseFromParent();
    B.SetInsertPoint(&f->getEntryBlock());
    B.CreateRet(res);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;

    auto exp_lm = karyo::LiftedModule::from_ir(
        "define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) { ret i64 " + std::to_string(expected_bits) + " }",
        karyo::Arch::X86_64);
    ASSERT_NE(exp_lm, nullptr);
    auto eq = karyo::SmtEngine::verify_equiv(*lm, *exp_lm);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason << "\n" << lm->to_ir_string();
    EXPECT_TRUE(eq.equivalent);
  }

  // Symbolic i32 shift amount on i8 operand must compare < 8 at i32 width (not trunc i32 to i8).
  for (uint32_t opc : {static_cast<uint32_t>(ghidra::CPUI_INT_LEFT), static_cast<uint32_t>(ghidra::CPUI_INT_RIGHT),
                       static_cast<uint32_t>(ghidra::CPUI_INT_SRIGHT)}) {
    auto lm = karyo::LiftedModule::from_ir(R"(
define i64 @f(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
  ret i64 0
})",
                                           karyo::Arch::X86_64);
    ASSERT_NE(lm, nullptr);
    auto* f = lm->module().getFunction("f");
    llvm::IRBuilder<> B(&f->getEntryBlock().front());
    llvm::Value* lhs = B.CreateTrunc(f->getArg(0), B.getInt8Ty());
    llvm::Value* rhs = B.CreateTrunc(f->getArg(1), B.getInt32Ty());
    llvm::Value* sh = karyo::lower_pure_pcode_op(B, lm->module(), opc, {lhs, rhs}, 1);
    ASSERT_NE(sh, nullptr);
    llvm::Value* res = B.CreateZExt(sh, B.getInt64Ty());
    f->getEntryBlock().getTerminator()->eraseFromParent();
    B.SetInsertPoint(&f->getEntryBlock());
    B.CreateRet(res);

    const char* ref_ir = (opc == ghidra::CPUI_INT_LEFT)    ? R"(
define i64 @ref(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
  %a = trunc i64 %rcx to i8
  %b = trunc i64 %rdx to i32
  %ok = icmp ult i32 %b, 8
  %b8 = trunc i32 %b to i8
  %sb = select i1 %ok, i8 %b8, i8 0
  %sh = shl i8 %a, %sb
  %r8v = select i1 %ok, i8 %sh, i8 0
  %r = zext i8 %r8v to i64
  ret i64 %r
})"
                         : (opc == ghidra::CPUI_INT_RIGHT) ? R"(
define i64 @ref(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
  %a = trunc i64 %rcx to i8
  %b = trunc i64 %rdx to i32
  %ok = icmp ult i32 %b, 8
  %b8 = trunc i32 %b to i8
  %sb = select i1 %ok, i8 %b8, i8 0
  %sh = lshr i8 %a, %sb
  %r8v = select i1 %ok, i8 %sh, i8 0
  %r = zext i8 %r8v to i64
  ret i64 %r
})"
                                                           : R"(
define i64 @ref(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
  %a = trunc i64 %rcx to i8
  %b = trunc i64 %rdx to i32
  %ok = icmp ult i32 %b, 8
  %b8 = trunc i32 %b to i8
  %sb = select i1 %ok, i8 %b8, i8 0
  %sh = ashr i8 %a, %sb
  %sf = ashr i8 %a, 7
  %r8v = select i1 %ok, i8 %sh, i8 %sf
  %r = zext i8 %r8v to i64
  ret i64 %r
})";
    auto ref_lm = karyo::LiftedModule::from_ir(ref_ir, karyo::Arch::X86_64);
    ASSERT_NE(ref_lm, nullptr);
    auto eq = karyo::SmtEngine::verify_equiv(*lm, *ref_lm);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason << "\n" << lm->to_ir_string();
    EXPECT_TRUE(eq.equivalent);
  }
}

TEST(SleighLLVMTest, X86DivIdivQuotientOverflowTraps) {
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);

  // 1. Concrete overflowing idiv: EDX:EAX = -2^31 (0xFFFFFFFF_80000000), ECX = -1 -> must #DE trap!
  const std::vector<uint8_t> idiv_ovf_code = {
      0xBA, 0xFF, 0xFF, 0xFF, 0xFF,  // mov edx, 0xffffffff
      0xB8, 0x00, 0x00, 0x00, 0x80,  // mov eax, 0x80000000
      0xB9, 0xFF, 0xFF, 0xFF, 0xFF,  // mov ecx, 0xffffffff
      0xF7, 0xF9,                    // idiv ecx
      0xC3,                          // ret
  };
  {
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, idiv_ovf_code, karyo::MemoryMutability::Constant);
    karyo::LiftOptions lopts;
    lopts.opt_pipeline = "mem2reg,instcombine<max-iterations=4>,simplifycfg,dce";
    auto lifted = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "idiv_ovf", lopts);
    ASSERT_NE(lifted, nullptr);
    const std::string lir = lifted->to_ir_string();
    EXPECT_NE(lir.find("@llvm.trap"), std::string::npos) << lir;
    EXPECT_EQ(lir.find("ret i64 2147483648"), std::string::npos) << lir;

    auto pe_bytes = build_regression_pe64(idiv_ovf_code);
    auto img = karyo::PEImage::load_bytes(pe_bytes, "idiv_ovf.exe");
    karyo::ConcolicExplorer explorer(*img, dis, lifter.sleigh());
    karyo::ConcolicOptions copts;
    copts.entry_va = 0x140001000ULL;
    copts.func_name = "idiv_ovf_concolic";
    auto rep = explorer.explore(img->base_overlay(), copts);
    ASSERT_NE(rep.module, nullptr);
    const std::string cir = rep.module->to_ir_string();
    EXPECT_NE(cir.find("@llvm.trap"), std::string::npos) << cir;
    EXPECT_EQ(cir.find("ret i64 2147483648"), std::string::npos) << cir;
  }

  // 2. Concrete overflowing unsigned div: EDX:EAX = 0x1_00000000, ECX = 1 -> quotient > 32-bit -> must #DE trap!
  const std::vector<uint8_t> udiv_ovf_code = {
      0xBA, 0x01, 0x00, 0x00, 0x00,  // mov edx, 1
      0x31, 0xC0,                    // xor eax, eax
      0xB9, 0x01, 0x00, 0x00, 0x00,  // mov ecx, 1
      0xF7, 0xF1,                    // div ecx
      0xC3,                          // ret
  };
  {
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, udiv_ovf_code, karyo::MemoryMutability::Constant);
    karyo::LiftOptions lopts;
    lopts.opt_pipeline = "mem2reg,instcombine<max-iterations=4>,simplifycfg,dce";
    auto lifted = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "udiv_ovf", lopts);
    ASSERT_NE(lifted, nullptr);
    const std::string lir = lifted->to_ir_string();
    EXPECT_NE(lir.find("@llvm.trap"), std::string::npos) << lir;

    auto pe_bytes = build_regression_pe64(udiv_ovf_code);
    auto img = karyo::PEImage::load_bytes(pe_bytes, "udiv_ovf.exe");
    karyo::ConcolicExplorer explorer(*img, dis, lifter.sleigh());
    karyo::ConcolicOptions copts;
    copts.entry_va = 0x140001000ULL;
    copts.func_name = "udiv_ovf_concolic";
    auto rep = explorer.explore(img->base_overlay(), copts);
    ASSERT_NE(rep.module, nullptr);
    const std::string cir = rep.module->to_ir_string();
    EXPECT_NE(cir.find("@llvm.trap"), std::string::npos) << cir;
  }

  // 3. Valid in-range unsigned div: 10 / 3 == 3 without trapping, SMT-equivalent between lifter and concolic.
  const std::vector<uint8_t> udiv_ok_code = {
      0x31, 0xD2,                    // xor edx, edx
      0xB8, 0x0A, 0x00, 0x00, 0x00,  // mov eax, 10
      0xB9, 0x03, 0x00, 0x00, 0x00,  // mov ecx, 3
      0xF7, 0xF1,                    // div ecx
      0xC3,                          // ret
  };
  {
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, udiv_ok_code, karyo::MemoryMutability::Constant);
    karyo::LiftOptions lopts;
    lopts.opt_pipeline = "default<O2>";
    auto lifted = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "udiv_ok", lopts);
    ASSERT_NE(lifted, nullptr);
    EXPECT_NE(lifted->to_ir_string().find("ret i64 3"), std::string::npos) << lifted->to_ir_string();
  }
}

TEST(SleighLLVMTest, FloatTruncPoisonFreeAndLibcallFreeRounding) {
  auto make_win64_fp_mod = [](uint32_t opc, uint32_t bytes, bool is_trunc_i32) -> std::unique_ptr<karyo::LiftedModule> {
    auto lm = karyo::LiftedModule::from_ir(R"(
define i64 @fp_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
  ret i64 0
})",
                                           karyo::Arch::X86_64);
    auto* f = lm->module().getFunction("fp_fn");
    llvm::IRBuilder<> B(&f->getEntryBlock().front());
    llvm::Value* in_val =
        (bytes == 4) ? B.CreateTrunc(f->getArg(0), B.getInt32Ty()) : static_cast<llvm::Value*>(f->getArg(0));
    llvm::Value* out_v = karyo::lower_pure_pcode_op(B, lm->module(), opc, {in_val}, is_trunc_i32 ? 4u : bytes);
    if (!out_v) return nullptr;
    llvm::Value* ret_v = (out_v->getType()->getIntegerBitWidth() < 64) ? B.CreateZExt(out_v, B.getInt64Ty()) : out_v;
    f->getEntryBlock().getTerminator()->eraseFromParent();
    B.SetInsertPoint(&f->getEntryBlock());
    B.CreateRet(ret_v);
    return lm;
  };

  auto f64_to_u64 = [](double d) -> uint64_t {
    uint64_t u = 0;
    std::memcpy(&u, &d, sizeof(u));
    return u;
  };

  // 1. CPUI_FLOAT_TRUNC (f64 -> i32): NaN, +-Inf, OOB, -2^31 -> INT32_MIN; zero PoisonValue after O2; execute via PE +
  // Unicorn.
  {
    auto lm = make_win64_fp_mod(static_cast<uint32_t>(ghidra::CPUI_FLOAT_TRUNC), 8, true);
    ASSERT_NE(lm, nullptr);
    std::string perr;
    EXPECT_TRUE(lm->verify_no_leaked_poison(&perr)) << perr;

    const auto pe_bytes = build_regression_pe64({0xC3});
    karyo::FunctionPatchSpec spec;
    spec.original_va = 0x140001000ULL;
    spec.symbol_name = "fp_fn";
    spec.coff_object = lm->emit_coff_object();
    auto [rep, patched_bytes] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {spec});
    auto img = karyo::PEImage::load_bytes(patched_bytes, "fp_trunc.exe");
    karyo::MicroEmulator emu(karyo::Arch::X86_64);

    const std::vector<std::pair<double, int32_t>> cases = {
        {42.9, 42},
        {-42.9, -42},
        {-2147483648.0, INT32_MIN},
        {2147483648.0, INT32_MIN},
        {1e20, INT32_MIN},
        {-1e20, INT32_MIN},
        {std::numeric_limits<double>::infinity(), INT32_MIN},
        {-std::numeric_limits<double>::infinity(), INT32_MIN},
        {std::numeric_limits<double>::quiet_NaN(), INT32_MIN},
    };
    for (const auto& [dv, expected_i32] : cases) {
      karyo::EmulationOptions eopts;
      eopts.initial_regs["RCX"] = f64_to_u64(dv);
      auto res = emu.emulate(*img, 0x140001000ULL, nullptr, eopts);
      ASSERT_TRUE(res.halted_cleanly) << res.error;
      EXPECT_EQ(static_cast<uint32_t>(res.final_regs.at("rax")), static_cast<uint32_t>(expected_i32)) << "dv=" << dv;
    }
  }

  // 2. CPUI_FLOAT_{ROUND,CEIL,FLOOR} must emit zero libcalls on both x86_64 & x86 and compute exact IEEE-754 bits.
  for (uint32_t opc : {static_cast<uint32_t>(ghidra::CPUI_FLOAT_ROUND), static_cast<uint32_t>(ghidra::CPUI_FLOAT_CEIL),
                       static_cast<uint32_t>(ghidra::CPUI_FLOAT_FLOOR)}) {
    for (karyo::Arch arch : {karyo::Arch::X86_64, karyo::Arch::X86}) {
      for (uint32_t sz : {4u, 8u, 10u}) {
        auto lm = karyo::LiftedModule::from_ir("define void @g(ptr %p) {\n  ret void\n}", arch);
        ASSERT_NE(lm, nullptr);
        auto* f = lm->module().getFunction("g");
        llvm::IRBuilder<> B(&f->getEntryBlock().front());
        llvm::Type* ity = B.getIntNTy(sz * 8);
        llvm::Value* in_v = B.CreateLoad(ity, f->getArg(0));
        llvm::Value* out_v = karyo::lower_pure_pcode_op(B, lm->module(), opc, {in_v}, sz);
        ASSERT_NE(out_v, nullptr);
        B.CreateStore(out_v, f->getArg(0));
        const std::string ir = lm->to_ir_string();
        EXPECT_EQ(ir.find("llvm.nearbyint"), std::string::npos) << ir;
        EXPECT_EQ(ir.find("llvm.ceil"), std::string::npos) << ir;
        EXPECT_EQ(ir.find("llvm.floor"), std::string::npos) << ir;
        auto coff = lm->emit_coff_object();
        EXPECT_GT(coff.size(), 64u);
      }
    }

    auto lm = make_win64_fp_mod(opc, 8, false);
    ASSERT_NE(lm, nullptr);
    const auto pe_bytes = build_regression_pe64({0xC3});
    karyo::FunctionPatchSpec spec;
    spec.original_va = 0x140001000ULL;
    spec.symbol_name = "fp_fn";
    spec.coff_object = lm->emit_coff_object();
    auto [rep, patched_bytes] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {spec});
    auto img = karyo::PEImage::load_bytes(patched_bytes, "fp_round.exe");
    karyo::MicroEmulator emu(karyo::Arch::X86_64);

    const std::vector<double> vals = {0.0,
                                      -0.0,
                                      0.5,
                                      -0.5,
                                      2.5,
                                      3.5,
                                      -2.5,
                                      -3.5,
                                      -0.25,
                                      -0.75,
                                      42.3,
                                      std::numeric_limits<double>::infinity(),
                                      -std::numeric_limits<double>::infinity(),
                                      std::numeric_limits<double>::quiet_NaN()};
    for (double x : vals) {
      double expected = 0.0;
      if (std::isnan(x) || std::isinf(x)) {
        expected = x;
      } else if (opc == static_cast<uint32_t>(ghidra::CPUI_FLOAT_ROUND)) {
        expected = std::nearbyint(x);
      } else if (opc == static_cast<uint32_t>(ghidra::CPUI_FLOAT_CEIL)) {
        expected = std::ceil(x);
      } else {
        expected = std::floor(x);
      }
      karyo::EmulationOptions eopts;
      eopts.initial_regs["RCX"] = f64_to_u64(x);
      auto res = emu.emulate(*img, 0x140001000ULL, nullptr, eopts);
      ASSERT_TRUE(res.halted_cleanly) << res.error;
      const uint64_t got = res.final_regs.at("rax");
      if (std::isnan(x)) {
        EXPECT_NE((got & 0x7FF0000000000000ULL), 0u);
        EXPECT_NE((got & 0x000FFFFFFFFFFFFFULL), 0u);
      } else {
        EXPECT_EQ(got, f64_to_u64(expected)) << "opc=" << opc << " x=" << x;
      }
    }
  }
}

TEST(SleighLLVMTest, FencesAndLockAtomicsLowering) {
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::LiftOptions lopts;
  lopts.opt_pipeline = "";

  // 1. MFENCE / LFENCE / SFENCE lower to LLVM fence instructions.
  {
    const std::vector<uint8_t> code = {
        0x0F, 0xAE, 0xF0,  // mfence
        0x0F, 0xAE, 0xE8,  // lfence
        0x0F, 0xAE, 0xF8,  // sfence
        0xC3,              // ret
    };
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant);
    auto lm = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "fences", lopts);
    const std::string ir = lm->to_ir_string();
    EXPECT_NE(ir.find("fence seq_cst"), std::string::npos) << ir;
    EXPECT_NE(ir.find("fence acquire"), std::string::npos) << ir;
    EXPECT_NE(ir.find("fence release"), std::string::npos) << ir;
    EXPECT_GT(lm->emit_coff_object().size(), 64u);
  }

  // 2. lock inc, lock xadd, lock cmpxchg emit LLVM atomicrmw / cmpxchg and valid COFF objects.
  {
    const std::vector<std::pair<std::vector<uint8_t>, const char*>> atom_cases = {
        {{0xF0, 0x48, 0xFF, 0x01, 0xC3}, "atomicrmw add"},        // lock inc qword [rcx]
        {{0xF0, 0x48, 0x0F, 0xC1, 0x11, 0xC3}, "atomicrmw add"},  // lock xadd [rcx], rdx
        {{0xF0, 0x48, 0x0F, 0xB1, 0x11, 0xC3}, "cmpxchg ptr"},    // lock cmpxchg [rcx], rdx
    };
    for (const auto& [code, needle] : atom_cases) {
      karyo::OverlayMap ov;
      ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant);
      auto lm = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "atomic_op", lopts);
      const std::string ir = lm->to_ir_string();
      EXPECT_NE(ir.find(needle), std::string::npos) << ir;
      EXPECT_EQ(ir.find("karyo.x86.userop.LOCK"), std::string::npos) << ir;
      EXPECT_GT(lm->emit_coff_object().size(), 64u);
    }
  }

  // 3. Unmatched LOCK instruction (`lock bts [rcx], rdx`) fails closed at COFF policy instead of dropping LOCK.
  {
    const std::vector<uint8_t> code = {0xF0, 0x48, 0x0F, 0xAB, 0x11, 0xC3};  // lock bts [rcx], rdx; ret
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant);
    auto lm = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "lock_bts", lopts);
    const std::string ir = lm->to_ir_string();
    EXPECT_NE(ir.find("karyo.x86.userop.LOCK"), std::string::npos) << ir;
    EXPECT_TRUE(karyo::intrinsics::is_forbidden_in_coff("karyo.x86.userop.LOCK"));
  }

  // 4. Verify runtime execution of lifted/patched stack `xchg [rsp], eax` zero-extends EAX -> RAX.
  {
    const std::vector<uint8_t> xchg_rt_code = {
        0x48, 0x83, 0xEC, 0x08,                    // sub rsp, 8
        0x48, 0x89, 0xC8,                          // mov rax, rcx
        0xC7, 0x04, 0x24, 0x78, 0x56, 0x34, 0x12,  // mov dword ptr [rsp], 0x12345678
        0x87, 0x04, 0x24,                          // xchg [rsp], eax
        0x48, 0x83, 0xC4, 0x08,                    // add rsp, 8
        0xC3,                                      // ret
    };
    const auto rt_pe = build_regression_pe64(xchg_rt_code);
    karyo::OverlayMap ov_rt;
    ov_rt.add_region(0x140001000ULL, xchg_rt_code, karyo::MemoryMutability::Constant);
    karyo::LiftOptions opts_o2;
    opts_o2.opt_pipeline = "default<O2>";
    auto lifted_rt = lifter.lift_cfg(dis.build_cfg(ov_rt, 0x140001000ULL), ov_rt, "xchg32_rt", opts_o2);
    std::string verr;
    ASSERT_TRUE(lifted_rt->verify(&verr)) << verr;
    EXPECT_EQ(lifted_rt->to_ir_string().find("addrspace(1)"), std::string::npos) << lifted_rt->to_ir_string();
    karyo::FunctionPatchSpec rt_spec;
    rt_spec.original_va = 0x140001000ULL;
    rt_spec.symbol_name = "xchg32_rt";
    rt_spec.coff_object = lifted_rt->emit_coff_object();
    auto [rt_rep, rt_patched] = karyo::PEPatcher::patch_pe_to_memory(rt_pe, {rt_spec});
    auto rt_img = karyo::PEImage::load_bytes(rt_patched, "xchg32_rt.exe");
    karyo::MicroEmulator emu_rt(karyo::Arch::X86_64);
    karyo::EmulationOptions eopts_rt;
    eopts_rt.initial_regs["RCX"] = 0xDEADBEEF11223344ULL;
    auto rt_res = emu_rt.emulate(*rt_img, 0x140001000ULL, nullptr, eopts_rt);
    ASSERT_TRUE(rt_res.halted_cleanly) << rt_res.error;
    EXPECT_EQ(rt_res.final_regs.at("rax"), 0x0000000012345678ULL);
  }

  // 5. ConcolicExplorer lowers shared LOCK RMW / cmpxchg cleanly without spurious fences
  //    and emits valid COFF objects.
  {
    const std::vector<std::pair<std::vector<uint8_t>, const char*>> concolic_cases = {
        {{0x31, 0xC0, 0xF0, 0x48, 0xFF, 0x01, 0xC3}, "atomicrmw add"},  // xor eax, eax; lock inc qword [rcx]; ret
        {{0x4C, 0x89, 0xC0, 0xF0, 0x48, 0x0F, 0xB1, 0x11, 0xC3},
         "cmpxchg ptr"},  // mov rax, r8; lock cmpxchg [rcx], rdx; ret
    };
    for (const auto& [code, needle] : concolic_cases) {
      auto pe_bytes = build_regression_pe64(code);
      auto img = karyo::PEImage::load_bytes(pe_bytes, "concolic_atomic.exe");
      karyo::ConcolicExplorer explorer(*img, dis, lifter.sleigh());
      karyo::ConcolicOptions copts;
      copts.entry_va = 0x140001000ULL;
      copts.func_name = "concolic_atomic";
      copts.post_opt.pipeline = "default<O2>";
      auto rep = explorer.explore(img->base_overlay(), copts);
      ASSERT_NE(rep.module, nullptr);
      const std::string ir = rep.module->to_ir_string();
      EXPECT_NE(ir.find(needle), std::string::npos) << ir;
      EXPECT_EQ(ir.find("fence "), std::string::npos) << ir;
      EXPECT_EQ(ir.find("karyo.x86.userop.LOCK"), std::string::npos) << ir;
      EXPECT_GT(rep.module->emit_coff_object().size(), 64u);
    }
  }

  // 6. ConcolicExplorer scalarizes private local-stack `xchg [rsp], rax` with zero fences/atomics
  //    and preserves pure `memory(none)` verifiable by SmtEngine.
  {
    const std::vector<uint8_t> stack_xchg_code = {
        0x48, 0x83, 0xEC, 0x10,  // sub rsp, 16
        0x48, 0x89, 0x0C, 0x24,  // mov [rsp], rcx
        0x48, 0x89, 0xD0,        // mov rax, rdx
        0x48, 0x87, 0x04, 0x24,  // xchg [rsp], rax
        0x48, 0x83, 0xC4, 0x10,  // add rsp, 16
        0xC3,                    // ret
    };
    auto pe_bytes = build_regression_pe64(stack_xchg_code);
    auto img = karyo::PEImage::load_bytes(pe_bytes, "concolic_stack_xchg.exe");
    karyo::ConcolicExplorer explorer(*img, dis, lifter.sleigh());
    karyo::ConcolicOptions copts;
    copts.entry_va = 0x140001000ULL;
    copts.func_name = "concolic_stack_xchg";
    copts.post_opt.pipeline = "default<O2>";
    auto rep = explorer.explore(img->base_overlay(), copts);
    ASSERT_NE(rep.module, nullptr);
    const std::string ir = rep.module->to_ir_string();
    EXPECT_EQ(ir.find("fence "), std::string::npos) << ir;
    EXPECT_EQ(ir.find("atomicrmw"), std::string::npos) << ir;
    const auto* fn = rep.module->module().getFunction("concolic_stack_xchg");
    ASSERT_NE(fn, nullptr);
    EXPECT_TRUE(fn->doesNotAccessMemory()) << ir;

    auto ref_lm = karyo::LiftedModule::from_ir(
        "define i64 @ref_stack_xchg(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) { ret i64 %rcx }", karyo::Arch::X86_64);
    ASSERT_NE(ref_lm, nullptr);
    auto eq = karyo::SmtEngine::verify_equiv(*rep.module, *ref_lm);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\n" << ir;
  }

  // 7. Odd-offset local-stack atomic (`[rsp + 2]`) promotes onto `stack_alloca` with sound align 2
  //    (zero addrspace(1) split-brain aliasing, zero align-4 atomic UB, and never folds stale 5).
  {
    const std::vector<uint8_t> odd_stack_atomic = {
        0x48, 0x83, 0xEC, 0x10,                    // sub rsp, 16
        0xC7, 0x44, 0x24, 0x02, 0x05, 0,    0, 0,  // mov dword ptr [rsp + 2], 5
        0xF0, 0x83, 0x44, 0x24, 0x02, 0x01,        // lock add dword ptr [rsp + 2], 1
        0x8B, 0x44, 0x24, 0x02,                    // mov eax, dword ptr [rsp + 2]
        0x48, 0x83, 0xC4, 0x10,                    // add rsp, 16
        0xC3,                                      // ret
    };
    karyo::OverlayMap ov_odd;
    ov_odd.add_region(0x140001000ULL, odd_stack_atomic, karyo::MemoryMutability::Constant);
    karyo::LiftOptions opts_o2;
    opts_o2.opt_pipeline = "default<O2>";
    auto lifted_odd = lifter.lift_cfg(dis.build_cfg(ov_odd, 0x140001000ULL), ov_odd, "odd_stack_atomic", opts_o2);
    std::string verr;
    ASSERT_TRUE(lifted_odd->verify(&verr)) << verr;
    const std::string ir = lifted_odd->to_ir_string();
    EXPECT_EQ(ir.find("addrspace(1)"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("ret i64 5"), std::string::npos) << ir;
    const auto* fn = lifted_odd->module().getFunction("odd_stack_atomic");
    ASSERT_NE(fn, nullptr);
    bool found_rmw = false;
    for (const auto& BB : *fn) {
      for (const auto& I : BB) {
        if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
          found_rmw = true;
          EXPECT_EQ(rmw->getAlign().value(), 2ULL) << ir;
        }
      }
    }
    EXPECT_TRUE(found_rmw) << ir;
  }

  // 8. analyze_locked_atomic::is_early_rhs must select pre-load Unique def (`u1`), never post-load COPY (`u2`).
  {
    karyo::OverlayMap ov_sample;
    ov_sample.add_region(0x140001000ULL, {0xF0, 0x48, 0xFF, 0x01, 0xC3}, karyo::MemoryMutability::Constant);
    karyo::PCodeInsn sample = lifter.sleigh().lift_insn(ov_sample, 0x140001000ULL);
    karyo::PCodeOp lock_op;
    karyo::PCodeOp unlock_op;
    bool got_lock = false;
    bool got_unlock = false;
    for (const auto& op : sample.ops) {
      if (op.opcode == ghidra::CPUI_CALLOTHER && !op.inputs.empty()) {
        std::string nm = lifter.sleigh().userop_name(static_cast<uint32_t>(op.inputs[0].offset));
        if (nm == "LOCK") {
          lock_op = op;
          got_lock = true;
        } else if (nm == "UNLOCK") {
          unlock_op = op;
          got_unlock = true;
        }
      }
    }
    ASSERT_TRUE(got_lock && got_unlock);

    auto rcx_vn = lifter.sleigh().register_varnode("RCX");
    auto rbp_vn = lifter.sleigh().register_varnode("RBP");
    ASSERT_TRUE(rcx_vn.has_value() && rbp_vn.has_value());

    const karyo::PCodeVarnode u1{karyo::VarnodeSpace::Unique, 0x1000, 8, {}};
    const karyo::PCodeVarnode old_vn{karyo::VarnodeSpace::Unique, 0x1008, 8, {}};
    const karyo::PCodeVarnode u2{karyo::VarnodeSpace::Unique, 0x1010, 8, {}};
    const karyo::PCodeVarnode sum_vn{karyo::VarnodeSpace::Unique, 0x1018, 8, {}};
    const karyo::PCodeVarnode c8{karyo::VarnodeSpace::Const, 8, 8, {}};
    const karyo::PCodeVarnode ram_spc{karyo::VarnodeSpace::Const, 0, 4, {}};

    karyo::PCodeInsn syn;
    syn.va = 0x140001000ULL;
    syn.length = 4;
    syn.ops = {
        karyo::PCodeOp{ghidra::CPUI_INT_ADD, u1, {*rbp_vn, c8}},
        lock_op,
        karyo::PCodeOp{ghidra::CPUI_LOAD, old_vn, {ram_spc, *rcx_vn}},
        karyo::PCodeOp{ghidra::CPUI_COPY, u2, {u1}},
        karyo::PCodeOp{ghidra::CPUI_INT_ADD, sum_vn, {old_vn, u2}},
        karyo::PCodeOp{ghidra::CPUI_STORE, std::nullopt, {ram_spc, *rcx_vn, sum_vn}},
        unlock_op,
    };

    const karyo::LockedAtomicPlan plan = karyo::analyze_locked_atomic(syn, lifter.sleigh());
    EXPECT_EQ(plan.kind, karyo::LockedAtomicKind::Rmw);
    EXPECT_EQ(plan.rmw_op, llvm::AtomicRMWInst::Add);
    EXPECT_EQ(plan.rmw_rhs, u1);
    EXPECT_FALSE(plan.rmw_rhs == u2);
  }
}

TEST(SleighLLVMTest, UnifiedTrapRdsspJumpIndirectAndRelBranchWiden) {
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);

  // 1. ud2 and int3 lower identically to @llvm.trap() + unreachable in both LLVMLifter and ConcolicExplorer.
  for (const std::vector<uint8_t>& trap_code : {std::vector<uint8_t>{0x0F, 0x0B}, std::vector<uint8_t>{0xCC}}) {
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, trap_code, karyo::MemoryMutability::Constant);
    karyo::LiftOptions lopts;
    lopts.opt_pipeline = "";
    auto lifted = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "trap_fn", lopts);
    const std::string lir = lifted->to_ir_string();
    EXPECT_NE(lir.find("@llvm.trap"), std::string::npos) << lir;
    EXPECT_NE(lir.find("unreachable"), std::string::npos) << lir;
    EXPECT_EQ(lir.find("invalidInstructionException"), std::string::npos) << lir;

    auto pe_bytes = build_regression_pe64(trap_code);
    auto img = karyo::PEImage::load_bytes(pe_bytes, "trap.exe");
    karyo::ConcolicExplorer explorer(*img, dis, lifter.sleigh());
    karyo::ConcolicOptions copts;
    copts.entry_va = 0x140001000ULL;
    copts.func_name = "trap_concolic";
    auto rep = explorer.explore(img->base_overlay(), copts);
    const std::string cir = rep.module->to_ir_string();
    EXPECT_NE(cir.find("@llvm.trap"), std::string::npos) << cir;
    EXPECT_EQ(cir.find("ret i64 0"), std::string::npos) << cir;
  }

  // 2. rdsspq / rdsspd are NOT treated as silent no-ops by classify_special_insn.
  karyo::InstructionInfo rdssp_q;
  rdssp_q.mnemonic = "rdsspq";
  EXPECT_EQ(karyo::classify_special_insn(rdssp_q), karyo::SpecialInsnKind::None);
  karyo::InstructionInfo rdssp_d;
  rdssp_d.mnemonic = "rdsspd";
  EXPECT_EQ(karyo::classify_special_insn(rdssp_d), karyo::SpecialInsnKind::None);

  // 3. Indirect jmp emits canonical 3-arg @karyo.jump_indirect(i64, i64, i64).
  {
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, {0xFF, 0xE1}, karyo::MemoryMutability::Constant);  // jmp rcx
    karyo::LiftOptions lopts;
    lopts.opt_pipeline = "";
    auto lifted = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "ind_jmp", lopts);
    const std::string ir = lifted->to_ir_string();
    EXPECT_NE(ir.find("declare void @karyo.jump_indirect(i64, i64, i64)"), std::string::npos) << ir;
  }

  // 4. adjust_relative_pcode_branches_on_insert widens 1-byte delta 127 -> 8-byte 128 on +1 insert.
  {
    std::vector<karyo::PCodeOp> ops(135);
    ops[0].opcode = static_cast<uint32_t>(ghidra::CPUI_BRANCH);
    karyo::PCodeVarnode rel;
    rel.space = karyo::VarnodeSpace::Const;
    rel.offset = 127;
    rel.size = 1;
    ops[0].inputs.push_back(rel);
    karyo::adjust_relative_pcode_branches_on_insert(ops, 10, 1);
    EXPECT_EQ(ops[0].inputs[0].size, 8u);
    EXPECT_EQ(karyo::sext_pcode_rel(ops[0].inputs[0]), 128);
  }
}

TEST(SleighLLVMTest, FromIrAndFromBitcodeStampWindowsTripleAndDataLayout) {
  for (karyo::Arch arch : {karyo::Arch::X86_64, karyo::Arch::X86}) {
    const std::string ir_text = (arch == karyo::Arch::X86_64) ? "define i64 @f() {\nentry:\n  ret i64 42\n}\n"
                                                              : "define i32 @f() {\nentry:\n  ret i32 42\n}\n";
    auto from_ir_mod = karyo::LiftedModule::from_ir(ir_text, arch);
    ASSERT_NE(from_ir_mod, nullptr);
    const std::string expected_triple =
        (arch == karyo::Arch::X86_64) ? "x86_64-pc-windows-msvc" : "i386-pc-windows-msvc";
    const unsigned expected_ptr_sz = karyo::arch_ptr_size(arch);
#if LLVM_VERSION_MAJOR >= 21
    EXPECT_EQ(from_ir_mod->module().getTargetTriple().str(), expected_triple);
#else
    EXPECT_EQ(from_ir_mod->module().getTargetTriple(), expected_triple);
#endif
    EXPECT_FALSE(from_ir_mod->module().getDataLayoutStr().empty());
    EXPECT_TRUE(from_ir_mod->module().getDataLayout().isLittleEndian());
    EXPECT_EQ(from_ir_mod->module().getDataLayout().getPointerSize(0), expected_ptr_sz);

    // Clear Triple and DataLayout, serialize to bitcode, and verify from_bitcode restores them cleanly.
#if LLVM_VERSION_MAJOR >= 21
    from_ir_mod->module().setTargetTriple(llvm::Triple());
#else
    from_ir_mod->module().setTargetTriple("");
#endif
    from_ir_mod->module().setDataLayout("");
    auto bc = from_ir_mod->to_bitcode();
    auto from_bc_mod = karyo::LiftedModule::from_bitcode(bc, arch);
    ASSERT_NE(from_bc_mod, nullptr);
#if LLVM_VERSION_MAJOR >= 21
    EXPECT_EQ(from_bc_mod->module().getTargetTriple().str(), expected_triple);
#else
    EXPECT_EQ(from_bc_mod->module().getTargetTriple(), expected_triple);
#endif
    EXPECT_FALSE(from_bc_mod->module().getDataLayoutStr().empty());
    EXPECT_TRUE(from_bc_mod->module().getDataLayout().isLittleEndian());
    EXPECT_EQ(from_bc_mod->module().getDataLayout().getPointerSize(0), expected_ptr_sz);
  }
}

TEST(SleighLLVMTest, LargeStackFrameEmitsChkstkWithoutNoStackArgProbe) {
  // Without optimization, `%karyo_stack` (`[65536 x i8]`) triggers native Windows stack probing
  // (`__chkstk` on x64, `_chkstk` on x86) rather than suppressing it with `"no-stack-arg-probe"`.
  {
    const std::vector<uint8_t> code64 = {0x48, 0x89, 0xC8, 0xC3};  // mov rax, rcx; ret
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, code64, karyo::MemoryMutability::Constant, ".text");
    karyo::Disassembler dis(karyo::Arch::X86_64);
    karyo::LLVMLifter lifter(karyo::Arch::X86_64);
    karyo::LiftOptions opts;
    opts.promote_registers = false;
    opts.opt_pipeline = "";
    auto lm = lifter.lift_cfg(dis.build_cfg(ov, 0x140001000ULL), ov, "large_frame_x64", opts);
    ASSERT_NE(lm, nullptr);
    auto* fn = lm->module().getFunction("large_frame_x64");
    ASSERT_NE(fn, nullptr);
    EXPECT_FALSE(fn->hasFnAttribute("no-stack-arg-probe"));
    auto coff = lm->emit_coff_object();
    std::string coff_str(reinterpret_cast<const char*>(coff.data()), coff.size());
    EXPECT_NE(coff_str.find("__chkstk"), std::string::npos);

    auto pe_bytes = build_regression_pe64(code64);
    karyo::FunctionPatchSpec spec;
    spec.original_va = 0x140001000ULL;
    spec.symbol_name = "large_frame_x64";
    spec.coff_object = std::move(coff);
    auto [rep, patched_pe] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {spec});
    auto pimg = karyo::PEImage::load_bytes(patched_pe, "large_frame_x64.exe");
    karyo::MicroEmulator emu(karyo::Arch::X86_64);
    karyo::EmulationOptions eopts;
    eopts.initial_regs["RCX"] = 0x123456789ABCDEF0ULL;
    auto er = emu.emulate(*pimg, 0x140001000ULL, nullptr, eopts);
    ASSERT_TRUE(er.halted_cleanly) << er.error;
    EXPECT_EQ(er.final_regs.at("rax"), 0x123456789ABCDEF0ULL);
  }
  {
    const std::vector<uint8_t> code32 = {0x89, 0xC8, 0xC3};  // mov eax, ecx; ret
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, code32, karyo::MemoryMutability::Constant, ".text");
    karyo::Disassembler dis(karyo::Arch::X86);
    karyo::LLVMLifter lifter(karyo::Arch::X86);
    karyo::LiftOptions opts;
    opts.promote_registers = false;
    opts.opt_pipeline = "";
    auto lm = lifter.lift_cfg(dis.build_cfg(ov, 0x00401000ULL), ov, "large_frame_x86", opts);
    ASSERT_NE(lm, nullptr);
    auto* fn = lm->module().getFunction("large_frame_x86");
    ASSERT_NE(fn, nullptr);
    EXPECT_FALSE(fn->hasFnAttribute("no-stack-arg-probe"));
    auto coff = lm->emit_coff_object();
    std::string coff_str(reinterpret_cast<const char*>(coff.data()), coff.size());
    EXPECT_NE(coff_str.find("_chkstk"), std::string::npos);

    auto pe_bytes = build_regression_pe32(code32);
    karyo::FunctionPatchSpec spec;
    spec.original_va = 0x00401000ULL;
    spec.symbol_name = "large_frame_x86";
    spec.coff_object = std::move(coff);
    auto [rep, patched_pe] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {spec});
    auto pimg = karyo::PEImage::load_bytes(patched_pe, "large_frame_x86.exe");
    karyo::MicroEmulator emu(karyo::Arch::X86);
    karyo::EmulationOptions eopts;
    eopts.initial_regs["ECX"] = 0x0BADF00DULL;
    auto er = emu.emulate(*pimg, 0x00401000ULL, nullptr, eopts);
    ASSERT_TRUE(er.halted_cleanly) << er.error;
    EXPECT_EQ(er.final_regs.at("eax"), 0x0BADF00DULL);
  }
}

TEST(SleighLLVMTest, RawStateAbiCallerStackArgAccessViaStateSp) {
  // x64: mov rax, [rsp + 0x28]; ret
  {
    const std::vector<uint8_t> code64 = {0x48, 0x8B, 0x44, 0x24, 0x28, 0xC3};
    const auto pe_bytes = build_regression_pe64(code64);
    auto img = karyo::PEImage::load_bytes(pe_bytes, "raw_stk64.exe");
    karyo::Disassembler dis(karyo::Arch::X86_64);
    karyo::LLVMLifter lifter(karyo::Arch::X86_64);
    karyo::LiftOptions opts;
    opts.raw_state_abi = true;
    opts.opt_pipeline = "default<O2>";
    auto lm =
        lifter.lift_cfg(dis.build_cfg(img->base_overlay(), 0x140001000ULL), img->base_overlay(), "raw_stk64", opts);
    ASSERT_NE(lm, nullptr);
    const std::string ir = lm->to_ir_string();
    EXPECT_EQ(ir.find("addressofreturnaddress"), std::string::npos) << ir;
    EXPECT_NE(ir.find("raw_entry_sp"), std::string::npos) << ir;
    EXPECT_NE(ir.find("addrspace(1)"), std::string::npos) << ir;

    karyo::FunctionPatchSpec spec;
    spec.original_va = 0x140001000ULL;
    spec.symbol_name = "raw_stk64";
    spec.coff_object = lm->emit_coff_object();
    spec.use_raw_state_shim = true;
    auto [rep, patched_pe] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {spec});
    auto pimg = karyo::PEImage::load_bytes(patched_pe, "raw_stk64_patched.exe");
    karyo::MicroEmulator emu(karyo::Arch::X86_64);
    karyo::EmulationOptions eopts;
    eopts.stack_args = {0x1122334455667788ULL};
    auto er = emu.emulate(*pimg, 0x140001000ULL, nullptr, eopts);
    ASSERT_TRUE(er.halted_cleanly) << er.error;
    EXPECT_EQ(er.final_regs.at("rax"), 0x1122334455667788ULL);
  }
  // x86: mov eax, [esp + 4]; ret
  {
    const std::vector<uint8_t> code32 = {0x8B, 0x44, 0x24, 0x04, 0xC3};
    const auto pe_bytes = build_regression_pe32(code32);
    auto img = karyo::PEImage::load_bytes(pe_bytes, "raw_stk32.exe");
    karyo::Disassembler dis(karyo::Arch::X86);
    karyo::LLVMLifter lifter(karyo::Arch::X86);
    karyo::LiftOptions opts;
    opts.raw_state_abi = true;
    opts.opt_pipeline = "default<O2>";
    auto lm =
        lifter.lift_cfg(dis.build_cfg(img->base_overlay(), 0x00401000ULL), img->base_overlay(), "raw_stk32", opts);
    ASSERT_NE(lm, nullptr);
    const std::string ir = lm->to_ir_string();
    EXPECT_EQ(ir.find("addressofreturnaddress"), std::string::npos) << ir;
    EXPECT_NE(ir.find("raw_entry_sp"), std::string::npos) << ir;
    EXPECT_NE(ir.find("addrspace(1)"), std::string::npos) << ir;

    karyo::FunctionPatchSpec spec;
    spec.original_va = 0x00401000ULL;
    spec.symbol_name = "raw_stk32";
    spec.coff_object = lm->emit_coff_object();
    spec.use_raw_state_shim = true;
    auto [rep, patched_pe] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {spec});
    auto pimg = karyo::PEImage::load_bytes(patched_pe, "raw_stk32_patched.exe");
    karyo::MicroEmulator emu(karyo::Arch::X86);
    karyo::EmulationOptions eopts;
    eopts.stack_args = {0xCAFEBABEULL};
    auto er = emu.emulate(*pimg, 0x00401000ULL, nullptr, eopts);
    ASSERT_TRUE(er.halted_cleanly) << er.error;
    EXPECT_EQ(er.final_regs.at("eax"), 0xCAFEBABEULL);
  }
}

TEST(SleighLLVMTest, TruncatedCfgEmitsUnexploredAndRejectsCoff) {
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::LiftOptions opts;
  opts.opt_pipeline = "default<O2>";

  // 1. CFG truncated at max_blocks=1 on a conditional branch (`test ecx, ecx; jz +6; mov eax, 1; ret; mov eax, 2;
  // ret`).
  {
    const std::vector<uint8_t> code = {
        0x85, 0xC9,                    // test ecx, ecx
        0x74, 0x06,                    // jz +6
        0xB8, 0x01, 0x00, 0x00, 0x00,  // mov eax, 1
        0xC3,                          // ret
        0xB8, 0x02, 0x00, 0x00, 0x00,  // mov eax, 2
        0xC3,                          // ret
    };
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant, ".text");
    auto cfg = dis.build_cfg(ov, 0x140001000ULL, {}, /*max_blocks=*/1);
    auto lm = lifter.lift_cfg(cfg, ov, "trunc_branch", opts);
    ASSERT_NE(lm, nullptr);
    const std::string ir = lm->to_ir_string();
    EXPECT_NE(ir.find("@karyo.intrinsic.unexplored"), std::string::npos) << ir;
    EXPECT_NE(ir.find("unreachable"), std::string::npos) << ir;
    EXPECT_THROW(lm->emit_coff_object(), std::runtime_error);
  }

  // 2. Block falling off the end without `ret` fails closed with @karyo.intrinsic.unexplored + unreachable.
  {
    const std::vector<uint8_t> falloff = {0xB8, 0x07, 0x00, 0x00, 0x00};  // mov eax, 7 (no terminator)
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, falloff, karyo::MemoryMutability::Constant, ".text");
    karyo::CFG cfg;
    cfg.entry_va = 0x140001000ULL;
    karyo::BasicBlock bb;
    bb.start_va = 0x140001000ULL;
    bb.end_va = 0x140001000ULL + falloff.size();
    cfg.blocks[bb.start_va] = bb;
    auto lm = lifter.lift_cfg(cfg, ov, "falloff_fn", opts);
    ASSERT_NE(lm, nullptr);
    const std::string ir = lm->to_ir_string();
    EXPECT_NE(ir.find("@karyo.intrinsic.unexplored"), std::string::npos) << ir;
    EXPECT_NE(ir.find("unreachable"), std::string::npos) << ir;
    EXPECT_THROW(lm->emit_coff_object(), std::runtime_error);
  }
}

TEST(SleighLLVMTest, SegValPropagationAndCallIndIatByteOverlap) {
  // Part A: SegVal propagation through CPUI_INT_ZEXT and CPUI_SUBPIECE(aux=0) preserves GS/FS address space.
  {
    constexpr karyo::VA kEntryVa = 0x140001000ULL;
    karyo::LLVMLifter lifter(karyo::Arch::X86_64);
    auto gs_vn = lifter.sleigh().register_varnode("GS_OFFSET");
    auto rax_vn = lifter.sleigh().register_varnode("RAX");
    auto rip_vn = lifter.sleigh().register_varnode("RIP");
    ASSERT_TRUE(gs_vn.has_value());
    ASSERT_TRUE(rax_vn.has_value());
    ASSERT_TRUE(rip_vn.has_value());

    karyo::CFG cfg;
    cfg.entry_va = kEntryVa;
    karyo::BasicBlock bb;
    bb.start_va = kEntryVa;
    bb.end_va = kEntryVa + 1;
    bb.is_return_block = true;
    cfg.blocks[kEntryVa] = bb;

    const karyo::PCodeVarnode gs_lo{karyo::VarnodeSpace::Unique, 0x2000, 4, ""};
    const karyo::PCodeVarnode gs_ext{karyo::VarnodeSpace::Unique, 0x2010, 8, ""};
    const karyo::PCodeVarnode gs_ptr{karyo::VarnodeSpace::Unique, 0x2020, 8, ""};
    const karyo::PCodeVarnode space_id{karyo::VarnodeSpace::Const, 0, 4, ""};
    const karyo::PCodeVarnode zero4{karyo::VarnodeSpace::Const, 0, 4, ""};
    const karyo::PCodeVarnode off60{karyo::VarnodeSpace::Const, 0x60, 8, ""};

    karyo::PCodeInsn insn;
    insn.va = kEntryVa;
    insn.length = 1;
    insn.ops = {
        karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), gs_lo, {*gs_vn, zero4}},
        karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), gs_ext, {gs_lo}},
        karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_INT_ADD), gs_ptr, {gs_ext, off60}},
        karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_LOAD), *rax_vn, {space_id, gs_ptr}},
        karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_RETURN), std::nullopt, {*rip_vn}},
    };
    std::map<karyo::VA, karyo::PCodeBlock> pblocks;
    pblocks[kEntryVa].start_va = kEntryVa;
    pblocks[kEntryVa].insns.push_back(std::move(insn));

    karyo::OverlayMap ov;
    karyo::LiftOptions opts;
    opts.eliminate_dead_flags = false;
    auto lm = lifter.lift_pcode_cfg(cfg, pblocks, ov, "seg_prop_fn", opts);
    ASSERT_NE(lm, nullptr);
    const std::string ir = lm->to_ir_string();
    EXPECT_NE(ir.find("addrspace(256)"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("addrspace(1)"), std::string::npos) << ir;
  }

  // Part B: x86 CPUI_CALLIND IAT scanner fails closed on partial sub-register overwrites (`mov ah, 1`).
  {
    constexpr karyo::VA kEntryVa = 0x00401000ULL;
    constexpr karyo::VA kIatSlot = 0x00402000ULL;
    // mov ebx, esp; mov eax, [0x00402000]; call eax; mov eax, esp; sub eax, ebx; mov esp, ebx; ret
    const std::vector<uint8_t> code_clean = {
        0x89, 0xE3,                    // mov ebx, esp
        0xA1, 0x00, 0x20, 0x40, 0x00,  // mov eax, [0x00402000]
        0xFF, 0xD0,                    // call eax
        0x89, 0xE0,                    // mov eax, esp
        0x29, 0xD8,                    // sub eax, ebx
        0x89, 0xDC,                    // mov esp, ebx
        0xC3,                          // ret
    };
    // Same, with `mov ah, 1` inserted before `call eax`.
    const std::vector<uint8_t> code_clobbered = {
        0x89, 0xE3,                    // mov ebx, esp
        0xA1, 0x00, 0x20, 0x40, 0x00,  // mov eax, [0x00402000]
        0xB4, 0x01,                    // mov ah, 1
        0xFF, 0xD0,                    // call eax
        0x89, 0xE0,                    // mov eax, esp
        0x29, 0xD8,                    // sub eax, ebx
        0x89, 0xDC,                    // mov esp, ebx
        0xC3,                          // ret
    };

    karyo::Disassembler dis32(karyo::Arch::X86);
    karyo::LLVMLifter lifter32(karyo::Arch::X86);
    karyo::LiftOptions lopts;
    lopts.opt_pipeline = "default<O2>";
    karyo::IATImportBinding sleep_imp;
    sleep_imp.dll = "KERNEL32.dll";
    sleep_imp.name = "Sleep";
    sleep_imp.iat_va = kIatSlot;
    sleep_imp.synth_va = karyo::PEImage::kSyntheticImportBase;
    sleep_imp.stdcall_bytes = 4;
    lopts.iat_imports[kIatSlot] = sleep_imp;
    lopts.synth_imports[sleep_imp.synth_va] = sleep_imp;

    karyo::OverlayMap ov_clean;
    ov_clean.add_region(kEntryVa, code_clean, karyo::MemoryMutability::Constant, ".text");
    auto lm_clean = lifter32.lift_cfg(dis32.build_cfg(ov_clean, kEntryVa), ov_clean, "callind_clean", lopts);
    EXPECT_NE(lm_clean->to_ir_string().find("ret i32 4"), std::string::npos) << lm_clean->to_ir_string();

    karyo::OverlayMap ov_clob;
    ov_clob.add_region(kEntryVa, code_clobbered, karyo::MemoryMutability::Constant, ".text");
    auto lm_clob = lifter32.lift_cfg(dis32.build_cfg(ov_clob, kEntryVa), ov_clob, "callind_clob", lopts);
    EXPECT_NE(lm_clob->to_ir_string().find("ret i32 0"), std::string::npos) << lm_clob->to_ir_string();
  }
}

TEST(SleighLLVMTest, IatTraceSafetyAndSegValScoping) {
  // 1. P-code IAT call tracing: SP-derived stack stores (push arg) succeed, while unknown stores,
  // direct IAT writes, and CPUID register clobbers fail closed.
  {
    constexpr karyo::VA kEntryVa = 0x401000ULL;
    constexpr karyo::VA kIatSlot = 0x402000ULL;

    karyo::Disassembler dis32(karyo::Arch::X86);
    karyo::LLVMLifter lifter32(karyo::Arch::X86);
    karyo::LiftOptions lopts;
    karyo::IATImportBinding sleep_imp;
    sleep_imp.dll = "kernel32.dll";
    sleep_imp.name = "Sleep";
    sleep_imp.iat_va = kIatSlot;
    sleep_imp.synth_va = karyo::PEImage::kSyntheticImportBase;
    sleep_imp.stdcall_bytes = 4;
    lopts.iat_imports[kIatSlot] = sleep_imp;
    lopts.synth_imports[sleep_imp.synth_va] = sleep_imp;

    auto lift_delta_ir = [&](const std::vector<uint8_t>& code, const char* fn_name) {
      karyo::OverlayMap ov;
      ov.add_region(kEntryVa, code, karyo::MemoryMutability::Constant, ".text");
      auto lm = lifter32.lift_cfg(dis32.build_cfg(ov, kEntryVa), ov, fn_name, lopts);
      return lm->to_ir_string();
    };

    // push 0; mov ebx, esp; call [0x402000]; mov eax, esp; sub eax, ebx; ret
    const std::vector<uint8_t> code_push = {
        0x6A, 0x00,                          // push 0
        0x89, 0xE3,                          // mov ebx, esp
        0xFF, 0x15, 0x00, 0x20, 0x40, 0x00,  // call dword ptr [0x402000]
        0x89, 0xE0,                          // mov eax, esp
        0x29, 0xD8,                          // sub eax, ebx
        0xC3,                                // ret
    };
    const std::string ir_push = lift_delta_ir(code_push, "iat_push_safe");
    EXPECT_NE(ir_push.find("ret i32 4"), std::string::npos) << ir_push;
    EXPECT_NE(ir_push.find("@__karyo_iat_Sleep"), std::string::npos) << ir_push;

    // mov [edx], ecx; mov ebx, esp; call [0x402000]; mov eax, esp; sub eax, ebx; ret
    const std::vector<uint8_t> code_alias_store = {
        0x89, 0x0A,                          // mov [edx], ecx
        0x89, 0xE3,                          // mov ebx, esp
        0xFF, 0x15, 0x00, 0x20, 0x40, 0x00,  // call dword ptr [0x402000]
        0x89, 0xE0,                          // mov eax, esp
        0x29, 0xD8,                          // sub eax, ebx
        0xC3,                                // ret
    };
    const std::string ir_alias = lift_delta_ir(code_alias_store, "iat_alias_store");
    EXPECT_NE(ir_alias.find("ret i32 0"), std::string::npos) << ir_alias;
    EXPECT_EQ(ir_alias.find("@__karyo_iat_Sleep"), std::string::npos) << ir_alias;

    // mov [0x402000], ecx; mov ebx, esp; call [0x402000]; mov eax, esp; sub eax, ebx; ret
    const std::vector<uint8_t> code_overwrite = {
        0x89, 0x0D, 0x00, 0x20, 0x40, 0x00,  // mov [0x402000], ecx
        0x89, 0xE3,                          // mov ebx, esp
        0xFF, 0x15, 0x00, 0x20, 0x40, 0x00,  // call dword ptr [0x402000]
        0x89, 0xE0,                          // mov eax, esp
        0x29, 0xD8,                          // sub eax, ebx
        0xC3,                                // ret
    };
    const std::string ir_overwrite = lift_delta_ir(code_overwrite, "iat_direct_overwrite");
    EXPECT_NE(ir_overwrite.find("ret i32 0"), std::string::npos) << ir_overwrite;
    EXPECT_EQ(ir_overwrite.find("@__karyo_iat_Sleep"), std::string::npos) << ir_overwrite;

    // mov eax, [0x402000]; cpuid; mov ebx, esp; call eax; mov eax, esp; sub eax, ebx; ret
    const std::vector<uint8_t> code_cpuid = {
        0xA1, 0x00, 0x20, 0x40, 0x00,  // mov eax, [0x402000]
        0x0F, 0xA2,                    // cpuid (clobbers EAX)
        0x89, 0xE3,                    // mov ebx, esp
        0xFF, 0xD0,                    // call eax
        0x89, 0xE0,                    // mov eax, esp
        0x29, 0xD8,                    // sub eax, ebx
        0xC3,                          // ret
    };
    const std::string ir_cpuid = lift_delta_ir(code_cpuid, "iat_cpuid_clobber");
    EXPECT_NE(ir_cpuid.find("ret i32 0"), std::string::npos) << ir_cpuid;
    EXPECT_EQ(ir_cpuid.find("@__karyo_iat_Sleep"), std::string::npos) << ir_cpuid;
  }

  // 2. Shared resolve_iat_load_target rejects narrowed PtrToInt casts using DataLayout pointer size.
  {
    llvm::LLVMContext ctx;
    llvm::Module mod("iat_narrow", ctx);
    mod.setDataLayout("e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128");
    const llvm::DataLayout& dl = mod.getDataLayout();
    auto* i64_ty = llvm::Type::getInt64Ty(ctx);
    auto* i32_ty = llvm::Type::getInt32Ty(ctx);
    auto* ptr1_ty = llvm::PointerType::get(ctx, 1);
    auto* ptr0_ty = llvm::PointerType::get(ctx, 0);
    auto* fn = llvm::Function::Create(llvm::FunctionType::get(i64_ty, {}, false), llvm::Function::ExternalLinkage,
                                      "test", mod);
    auto* entry = llvm::BasicBlock::Create(ctx, "entry", fn);
    llvm::IRBuilder<> builder(entry);
    constexpr karyo::VA kIatSlot = 0x140003000ULL;
    auto* slot = builder.CreateIntToPtr(llvm::ConstantInt::get(i64_ty, kIatSlot), ptr1_ty);
    auto* ld = builder.CreateAlignedLoad(i64_ty, slot, llvm::Align(8));
    auto* as_ptr = builder.CreateIntToPtr(ld, ptr0_ty);
    auto* narrow32 = builder.CreatePtrToInt(as_ptr, i32_ty);
    auto* reext64 = builder.CreateZExt(narrow32, i64_ty);
    builder.CreateRet(reext64);

    std::unordered_map<karyo::VA, karyo::IATImportBinding> iat_imports;
    karyo::IATImportBinding imp;
    imp.dll = "kernel32.dll";
    imp.name = "GetCurrentProcessId";
    imp.iat_va = kIatSlot;
    imp.synth_va = karyo::PEImage::kSyntheticImportBase;
    iat_imports[kIatSlot] = imp;

    EXPECT_NE(karyo::resolve_iat_load_target(ld, dl, karyo::Arch::X86_64, iat_imports, {}).binding, nullptr);
    EXPECT_EQ(karyo::resolve_iat_load_target(narrow32, dl, karyo::Arch::X86_64, iat_imports, {}).binding, nullptr);
    EXPECT_EQ(karyo::resolve_iat_load_target(reext64, dl, karyo::Arch::X86_64, iat_imports, {}).binding, nullptr);
  }

  // 3. SegVal wraps sub-pointer arithmetic at output width and confines unique tags to defining BB.
  {
    constexpr karyo::VA kEntryVa = 0x140001000ULL;
    karyo::LLVMLifter lifter(karyo::Arch::X86_64);
    auto gs_vn = lifter.sleigh().register_varnode("GS_OFFSET");
    auto rax_vn = lifter.sleigh().register_varnode("RAX");
    auto rbx_vn = lifter.sleigh().register_varnode("RBX");
    auto rip_vn = lifter.sleigh().register_varnode("RIP");
    ASSERT_TRUE(gs_vn.has_value());
    ASSERT_TRUE(rax_vn.has_value());
    ASSERT_TRUE(rbx_vn.has_value());
    ASSERT_TRUE(rip_vn.has_value());
    const karyo::PCodeVarnode space_id{karyo::VarnodeSpace::Const, 0, 4, ""};
    const karyo::PCodeVarnode zero4{karyo::VarnodeSpace::Const, 0, 4, ""};
    const karyo::PCodeVarnode c16{karyo::VarnodeSpace::Const, 16, 4, ""};
    const karyo::PCodeVarnode cneg16{karyo::VarnodeSpace::Const, 0xFFFFFFF0ULL, 4, ""};

    // 3a: 32-bit INT_ADD wraps (16 + 0xFFFFFFF0 == 0 mod 2^32) instead of 0x100000000 in 64-bit.
    {
      karyo::CFG cfg;
      cfg.entry_va = kEntryVa;
      karyo::BasicBlock bb;
      bb.start_va = kEntryVa;
      bb.end_va = kEntryVa + 1;
      bb.is_return_block = true;
      cfg.blocks[kEntryVa] = bb;

      const karyo::PCodeVarnode u_gs32{karyo::VarnodeSpace::Unique, 0x9000, 4, ""};
      const karyo::PCodeVarnode u_step1{karyo::VarnodeSpace::Unique, 0x9010, 4, ""};
      const karyo::PCodeVarnode u_step2{karyo::VarnodeSpace::Unique, 0x9020, 4, ""};
      const karyo::PCodeVarnode u_val{karyo::VarnodeSpace::Unique, 0x9030, 8, ""};

      karyo::PCodeInsn pi;
      pi.va = kEntryVa;
      pi.length = 1;
      pi.ops = {
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), u_gs32, {*gs_vn, zero4}},
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_INT_ADD), u_step1, {u_gs32, c16}},
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_INT_ADD), u_step2, {u_step1, cneg16}},
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_LOAD), u_val, {space_id, u_step2}},
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), *rax_vn, {u_val}},
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_RETURN), std::nullopt, {*rip_vn}},
      };

      std::map<karyo::VA, karyo::PCodeBlock> pblocks;
      pblocks[kEntryVa].start_va = kEntryVa;
      pblocks[kEntryVa].insns.push_back(std::move(pi));

      karyo::OverlayMap ov;
      karyo::LiftOptions lopts;
      lopts.eliminate_dead_flags = false;
      auto lm = lifter.lift_pcode_cfg(cfg, pblocks, ov, "segval_wrap32", lopts);
      const std::string ir = lm->to_ir_string();
      EXPECT_NE(ir.find("addrspace(256) null"), std::string::npos) << ir;
      EXPECT_EQ(ir.find("4294967296"), std::string::npos) << ir;
    }

    // 3b: Intra-instruction CBRANCH skips unique=GS_OFFSET into target block; join load must not force addrspace(256).
    {
      karyo::CFG cfg;
      cfg.entry_va = kEntryVa;
      karyo::BasicBlock bb;
      bb.start_va = kEntryVa;
      bb.end_va = kEntryVa + 1;
      bb.is_return_block = true;
      cfg.blocks[kEntryVa] = bb;

      const karyo::PCodeVarnode u_ptr{karyo::VarnodeSpace::Unique, 0x9100, 8, ""};
      const karyo::PCodeVarnode u_val{karyo::VarnodeSpace::Unique, 0x9110, 8, ""};
      const karyo::PCodeVarnode br_3{karyo::VarnodeSpace::Const, 3, 4, ""};
      const karyo::PCodeVarnode br_1{karyo::VarnodeSpace::Const, 1, 4, ""};

      karyo::PCodeInsn pi;
      pi.va = kEntryVa;
      pi.length = 1;
      pi.ops = {
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), u_ptr, {*rbx_vn}},
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_CBRANCH), std::nullopt, {br_3, *rax_vn}},
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), u_ptr, {*gs_vn}},
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_BRANCH), std::nullopt, {br_1}},
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_LOAD), u_val, {space_id, u_ptr}},
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), *rax_vn, {u_val}},
          karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_RETURN), std::nullopt, {*rip_vn}},
      };

      std::map<karyo::VA, karyo::PCodeBlock> pblocks;
      pblocks[kEntryVa].start_va = kEntryVa;
      pblocks[kEntryVa].insns.push_back(std::move(pi));

      karyo::OverlayMap ov;
      karyo::LiftOptions lopts;
      lopts.eliminate_dead_flags = false;
      auto lm = lifter.lift_pcode_cfg(cfg, pblocks, ov, "segval_bb_scope", lopts);
      const std::string ir = lm->to_ir_string();
      EXPECT_NE(ir.find("addrspace(1)"), std::string::npos) << ir;
      EXPECT_EQ(ir.find("addrspace(256)"), std::string::npos) << ir;
    }
  }
}

TEST(SleighLLVMTest, EscapedStackXchgRespectsSymbolicStoreInvalidatesStack) {
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::SleighEngine sleigh(karyo::Arch::X86_64);

  // 1. Escape RSP to [rcx] (setting stack_addr_escaped = true), then perform a local-stack `xchg [rsp], esi`:
  //    mov [rcx], rsp; sub rsp, 8; mov qword ptr [rsp], 0x2B103F82; mov esi, 0xFFD4EF81;
  //    xchg dword ptr [rsp], esi; mov eax, esi; add rsp, 8; ret
  const std::vector<uint8_t> stack_xchg = {
      0x48, 0x89, 0x21,                                // mov [rcx], rsp
      0x48, 0x83, 0xEC, 0x08,                          // sub rsp, 8
      0x48, 0xC7, 0x04, 0x24, 0x82, 0x3F, 0x10, 0x2B,  // mov qword ptr [rsp], 0x2B103F82
      0xBE, 0x81, 0xEF, 0xD4, 0xFF,                    // mov esi, 0xFFD4EF81
      0x87, 0x34, 0x24,                                // xchg dword ptr [rsp], esi
      0x89, 0xF0,                                      // mov eax, esi
      0x48, 0x83, 0xC4, 0x08,                          // add rsp, 8
      0xC3,                                            // ret
  };
  {
    const auto pe = build_regression_pe64(stack_xchg);
    auto img = karyo::PEImage::load_bytes(pe, "escaped_stk_xchg.exe");
    karyo::OverlayMap ov = img->base_overlay();
    karyo::ConcolicExplorer explorer(*img, dis, sleigh);

    // With symbolic_store_invalidates_stack = false: propagates concrete shadow cleanly.
    karyo::ConcolicOptions opts_prop;
    opts_prop.entry_va = 0x140001000ULL;
    opts_prop.func_name = "stk_xchg_prop";
    opts_prop.num_args = 1;
    opts_prop.memory.symbolic_store_invalidates_stack = false;
    opts_prop.node_key.track_rsp_in_ranges = {{0x140001000ULL, 0x140002000ULL}};
    auto rep_prop = explorer.explore(ov, opts_prop);
    ASSERT_NE(rep_prop.module, nullptr);
    EXPECT_EQ(rep_prop.first_rsp_lost_va, 0u);
    const std::string ir_prop = rep_prop.module->to_ir_string();
    EXPECT_EQ(ir_prop.find("atomicrmw"), std::string::npos) << ir_prop;
    EXPECT_NE(ir_prop.find("ret i64 722485122"), std::string::npos) << ir_prop;

    // With symbolic_store_invalidates_stack = true (default): soundly emits atomicrmw xchg.
    karyo::ConcolicOptions opts_safe = opts_prop;
    opts_safe.func_name = "stk_xchg_safe";
    opts_safe.memory.symbolic_store_invalidates_stack = true;
    auto rep_safe = explorer.explore(ov, opts_safe);
    ASSERT_NE(rep_safe.module, nullptr);
    const std::string ir_safe = rep_safe.module->to_ir_string();
    EXPECT_NE(ir_safe.find("atomicrmw xchg ptr"), std::string::npos) << ir_safe;
    EXPECT_EQ(ir_safe.find("ret i64 722485122"), std::string::npos) << ir_safe;
  }

  // 2. Non-stack `xchg [rcx], esi` MUST still emit `atomicrmw xchg` even when symbolic_store_invalidates_stack=false.
  {
    const std::vector<uint8_t> heap_xchg = {
        0x87, 0x31,  // xchg dword ptr [rcx], esi
        0x89, 0xF0,  // mov eax, esi
        0xC3,        // ret
    };
    const auto pe = build_regression_pe64(heap_xchg);
    auto img = karyo::PEImage::load_bytes(pe, "heap_xchg.exe");
    karyo::OverlayMap ov = img->base_overlay();
    karyo::ConcolicExplorer explorer(*img, dis, sleigh);
    karyo::ConcolicOptions opts;
    opts.entry_va = 0x140001000ULL;
    opts.func_name = "heap_xchg";
    opts.num_args = 2;
    opts.memory.symbolic_store_invalidates_stack = false;
    auto rep = explorer.explore(ov, opts);
    ASSERT_NE(rep.module, nullptr);
    EXPECT_NE(rep.module->to_ir_string().find("atomicrmw xchg ptr"), std::string::npos) << rep.module->to_ir_string();
  }

  // 3. Branchless two-valued stack-address load fork (`cmovne` between `[rsp]` and `[rsp+8]`)
  //    compares against `%karyo_cstack_base`-relative pointer (never raw synthetic VA constant)
  //    and simplifies cleanly to `select i1 ..., i64 22, i64 11` under Full post_opt.
  {
    const std::vector<uint8_t> two_val_stk_code = {
        0x48, 0x83, 0xEC, 0x10,                                // sub rsp, 16
        0x48, 0xC7, 0x04, 0x24, 0x0B, 0x00, 0x00, 0x00,        // mov qword ptr [rsp], 11
        0x48, 0xC7, 0x44, 0x24, 0x08, 0x16, 0x00, 0x00, 0x00,  // mov qword ptr [rsp + 8], 22
        0x48, 0x8D, 0x04, 0x24,                                // lea rax, [rsp]
        0x48, 0x8D, 0x54, 0x24, 0x08,                          // lea rdx, [rsp + 8]
        0x85, 0xC9,                                            // test ecx, ecx
        0x48, 0x0F, 0x45, 0xC2,                                // cmovne rax, rdx
        0x48, 0x8B, 0x00,                                      // mov rax, [rax]
        0x48, 0x83, 0xC4, 0x10,                                // add rsp, 16
        0xC3,                                                  // ret
    };
    const auto pe = build_regression_pe64(two_val_stk_code);
    auto img = karyo::PEImage::load_bytes(pe, "twoval_stk_fork.exe");
    karyo::OverlayMap ov = img->base_overlay();
    karyo::ConcolicExplorer explorer(*img, dis, sleigh);
    karyo::ConcolicOptions opts;
    opts.entry_va = 0x140001000ULL;
    opts.func_name = "twoval_stk_fork";
    opts.num_args = 1;
    opts.fork_policy.enable(karyo::ConcolicOptions::ForkTrigger::TwoValLoad);
    opts.post_opt.level = karyo::ConcolicOptLevel::Full;
    auto rep = explorer.explore(ov, opts);
    ASSERT_NE(rep.module, nullptr);
    const std::string ir = rep.module->to_ir_string();
    EXPECT_EQ(ir.find("8796093"), std::string::npos) << ir;
    EXPECT_NE(ir.find("select i1"), std::string::npos) << ir;
    EXPECT_NE(ir.find("i64 22"), std::string::npos) << ir;
    EXPECT_NE(ir.find("i64 11"), std::string::npos) << ir;
  }
}

TEST(SleighLLVMTest, EmulatorInitializesX87AndSseControlWords) {
  // 1. x86-64: verify FINIT/reset defaults (FPCW=0x037F, MXCSR=0x1F80) and that fnstcw+fldcw
  //    preserves full x87 precision on -32767 * 32767 = -1073676289 (0xC000FFFF, not 24-bit 0xC0010000).
  {
    const std::vector<uint8_t> code = {
        0x48, 0x83, 0xEC, 0x20,        // sub rsp, 0x20
        0xD9, 0x7C, 0x24, 0x00,        // fnstcw [rsp]
        0x0F, 0xAE, 0x5C, 0x24, 0x04,  // stmxcsr [rsp+4]
        0xD9, 0x6C, 0x24, 0x00,        // fldcw [rsp]
        0x89, 0x4C, 0x24, 0x08,        // mov [rsp+8], ecx
        0x89, 0x54, 0x24, 0x0C,        // mov [rsp+12], edx
        0xDB, 0x44, 0x24, 0x08,        // fild dword ptr [rsp+8]
        0xDA, 0x4C, 0x24, 0x0C,        // fimul dword ptr [rsp+12]
        0xDB, 0x5C, 0x24, 0x10,        // fistp dword ptr [rsp+16]
        0x0F, 0xB7, 0x44, 0x24, 0x00,  // movzx eax, word ptr [rsp]       (FPCW)
        0x8B, 0x5C, 0x24, 0x04,        // mov ebx, [rsp+4]                (MXCSR -> r10 below)
        0x41, 0x89, 0xDA,              // mov r10d, ebx
        0x44, 0x8B, 0x5C, 0x24, 0x10,  // mov r11d, [rsp+16]              (product)
        0x48, 0x83, 0xC4, 0x20,        // add rsp, 0x20
        0xC3,                          // ret
    };
    const auto pe = build_regression_pe64(code);
    auto img = karyo::PEImage::load_bytes(pe, "fpcw64.exe");
    karyo::MicroEmulator emu(karyo::Arch::X86_64);
    karyo::EmulationOptions eopts;
    eopts.initial_regs["RCX"] = 0xFFFF8001ULL;  // -32767
    eopts.initial_regs["RDX"] = 0x00007FFFULL;  // +32767
    auto er = emu.emulate(*img, 0x140001000ULL, nullptr, eopts);
    ASSERT_TRUE(er.halted_cleanly) << er.error;
    EXPECT_EQ(er.final_regs.at("rax"), 0x037FULL);
    EXPECT_EQ(er.final_regs.at("r10"), 0x1F80ULL);
    EXPECT_EQ(er.final_regs.at("r11"), 0xC000FFFFULL);

    // Explicit FPCW override (e.g. 24-bit single precision 0x007F) must take effect.
    eopts.initial_regs["fpcw"] = 0x007FULL;
    auto er24 = emu.emulate(*img, 0x140001000ULL, nullptr, eopts);
    ASSERT_TRUE(er24.halted_cleanly) << er24.error;
    EXPECT_EQ(er24.final_regs.at("rax"), 0x007FULL);
    EXPECT_EQ(er24.final_regs.at("r11"), 0xC0010000ULL);
  }

  // 2. x86-32: verify the same FINIT/reset defaults and precision preservation on PE32.
  {
    const std::vector<uint8_t> code32 = {
        0x83, 0xEC, 0x18,              // sub esp, 0x18
        0xD9, 0x7C, 0x24, 0x00,        // fnstcw [esp]
        0x0F, 0xAE, 0x5C, 0x24, 0x04,  // stmxcsr [esp+4]
        0xD9, 0x6C, 0x24, 0x00,        // fldcw [esp]
        0x89, 0x4C, 0x24, 0x08,        // mov [esp+8], ecx
        0x89, 0x54, 0x24, 0x0C,        // mov [esp+12], edx
        0xDB, 0x44, 0x24, 0x08,        // fild dword ptr [esp+8]
        0xDA, 0x4C, 0x24, 0x0C,        // fimul dword ptr [esp+12]
        0xDB, 0x5C, 0x24, 0x10,        // fistp dword ptr [esp+16]
        0x0F, 0xB7, 0x44, 0x24, 0x00,  // movzx eax, word ptr [esp]
        0x8B, 0x4C, 0x24, 0x04,        // mov ecx, [esp+4]
        0x8B, 0x54, 0x24, 0x10,        // mov edx, [esp+16]
        0x83, 0xC4, 0x18,              // add esp, 0x18
        0xC3,                          // ret
    };
    const auto pe32 = build_regression_pe32(code32);
    auto img32 = karyo::PEImage::load_bytes(pe32, "fpcw32.exe");
    karyo::MicroEmulator emu32(karyo::Arch::X86);
    karyo::EmulationOptions eopts;
    eopts.initial_regs["ECX"] = 0xFFFF8001ULL;
    eopts.initial_regs["EDX"] = 0x00007FFFULL;
    auto er = emu32.emulate(*img32, 0x00401000ULL, nullptr, eopts);
    ASSERT_TRUE(er.halted_cleanly) << er.error;
    EXPECT_EQ(er.final_regs.at("eax") & 0xFFFFFFFFULL, 0x037FULL);
    EXPECT_EQ(er.final_regs.at("ecx") & 0xFFFFFFFFULL, 0x1F80ULL);
    EXPECT_EQ(er.final_regs.at("edx") & 0xFFFFFFFFULL, 0xC000FFFFULL);
  }
}

TEST(SleighLLVMTest, PackedIntMulUseropsLowerCleanlyInLifterAndConcolic) {
  auto pmulld_ref = [](uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi) -> std::pair<uint64_t, uint64_t> {
    auto mul2 = [](uint64_t x, uint64_t y) -> uint64_t {
      uint32_t l0 = static_cast<uint32_t>(x) * static_cast<uint32_t>(y);
      uint32_t l1 = static_cast<uint32_t>(x >> 32) * static_cast<uint32_t>(y >> 32);
      return static_cast<uint64_t>(l0) | (static_cast<uint64_t>(l1) << 32);
    };
    return {mul2(a_lo, b_lo), mul2(a_hi, b_hi)};
  };
  auto pmullw_ref = [](uint64_t a_lo, uint64_t b_lo) -> uint64_t {
    uint64_t out = 0;
    for (int i = 0; i < 4; ++i) {
      uint16_t xa = static_cast<uint16_t>(a_lo >> (i * 16));
      uint16_t xb = static_cast<uint16_t>(b_lo >> (i * 16));
      out |= static_cast<uint64_t>(static_cast<uint16_t>(xa * xb)) << (i * 16);
    }
    return out;
  };

  // 1. SSE4.1 pmulld: lower, compile COFF, patch, and verify bit-exact match of patched PE
  //    in Unicorn against the 4x32-bit packed multiply reference across both LLVMLifter and ConcolicExplorer.
  const std::vector<uint8_t> code = {
      0x66, 0x48, 0x0F, 0x6E, 0xC1,  // movq xmm0, rcx
      0x66, 0x48, 0x0F, 0x6E, 0xCA,  // movq xmm1, rdx
      0x66, 0x0F, 0x6C, 0xC1,        // punpcklqdq xmm0, xmm1
      0x66, 0x49, 0x0F, 0x6E, 0xD0,  // movq xmm2, r8
      0x66, 0x49, 0x0F, 0x6E, 0xD9,  // movq xmm3, r9
      0x66, 0x0F, 0x6C, 0xD3,        // punpcklqdq xmm2, xmm3
      0x66, 0x0F, 0x38, 0x40, 0xC2,  // pmulld xmm0, xmm2
      0x66, 0x0F, 0x38, 0x40, 0xC2,  // pmulld xmm0, xmm2
      0x66, 0x48, 0x0F, 0x7E, 0xC0,  // movq rax, xmm0
      0x66, 0x0F, 0x73, 0xD8, 0x08,  // psrldq xmm0, 8
      0x66, 0x48, 0x0F, 0x7E, 0xC2,  // movq rdx, xmm0
      0x48, 0x31, 0xD0,              // xor rax, rdx
      0xC3,                          // ret
  };
  const auto pe = build_regression_pe64(code);
  auto img = karyo::PEImage::load_bytes(pe, "pmulld_test.exe");
  karyo::OverlayMap ov = img->base_overlay();
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::MicroEmulator emu(karyo::Arch::X86_64);

  auto verify_module = [&](karyo::LiftedModule& mod, const char* label) {
    const std::string ir = mod.to_ir_string();
    EXPECT_EQ(ir.find("karyo.x86.userop."), std::string::npos) << label << ":\n" << ir;
    std::string err;
    ASSERT_TRUE(mod.verify(&err)) << label << ": " << err;
    auto coff = mod.emit_coff_object();
    ASSERT_FALSE(coff.empty()) << label;
    karyo::FunctionPatchSpec spec{0x140001000ULL, "pmulld_fn", std::move(coff)};
    auto [rep, patched_bytes] = karyo::PEPatcher::patch_pe_to_memory(pe, {spec});
    auto patched_img = karyo::PEImage::load_bytes(patched_bytes, "pmulld_patched.exe");
    const std::vector<std::array<uint64_t, 4>> vecs = {
        {0x0000000300000002ULL, 0x0000000500000004ULL, 0x0000000700000006ULL, 0x0000000B00000009ULL},
        {0xFFFFFFFF80000001ULL, 0xDEADBEEFCAFEBABEULL, 0x123456789ABCDEF0ULL, 0x0F0F0F0FF0F0F0F0ULL},
    };
    for (const auto& a : vecs) {
      auto [p1_lo, p1_hi] = pmulld_ref(a[0], a[1], a[2], a[3]);
      auto [p2_lo, p2_hi] = pmulld_ref(p1_lo, p1_hi, a[2], a[3]);
      const uint64_t expected = p2_lo ^ p2_hi;
      karyo::EmulationOptions eo;
      eo.initial_regs["RCX"] = a[0];
      eo.initial_regs["RDX"] = a[1];
      eo.initial_regs["R8"] = a[2];
      eo.initial_regs["R9"] = a[3];
      auto e2 = emu.emulate(*patched_img, 0x140001000ULL, nullptr, eo);
      ASSERT_TRUE(e2.halted_cleanly) << label << ": " << e2.error;
      EXPECT_EQ(e2.final_regs.at("rax"), expected) << label;
    }
  };

  auto cfg = dis.build_cfg(ov, 0x140001000ULL, {}, 64);
  karyo::LiftOptions lopts;
  lopts.opt_pipeline = "mem2reg,instcombine,dce";
  auto lmod = lifter.lift_cfg(cfg, ov, "pmulld_fn", lopts);
  ASSERT_NE(lmod, nullptr);
  verify_module(*lmod, "LLVMLifter");

  karyo::ConcolicExplorer explorer(*img, dis, lifter.sleigh());
  karyo::ConcolicOptions copts;
  copts.entry_va = 0x140001000ULL;
  copts.func_name = "pmulld_fn";
  copts.num_args = 4;
  copts.symbolic_regs = {"RCX", "RDX", "R8", "R9"};
  copts.post_opt.level = karyo::ConcolicOptLevel::Full;
  auto crep = explorer.explore(ov, copts);
  ASSERT_NE(crep.module, nullptr);
  verify_module(*crep.module, "ConcolicExplorer");

  // 2. AVX/AVX2 vpmulld + vpmullw (128-bit & 256-bit): verify lowering leaves zero userops,
  //    emits valid COFF, and patched PE matches exact packed-lane semantics in Unicorn.
  const std::vector<uint8_t> avx_code = {
      0x66, 0x48, 0x0F, 0x6E, 0xC1,  // movq xmm0, rcx
      0x66, 0x48, 0x0F, 0x6E, 0xCA,  // movq xmm1, rdx
      0xC4, 0xE2, 0x71, 0x40, 0xC0,  // vpmulld xmm0, xmm1, xmm0
      0xC5, 0xF1, 0xD5, 0xC0,        // vpmullw xmm0, xmm1, xmm0
      0xC4, 0xE2, 0x75, 0x40, 0xC0,  // vpmulld ymm0, ymm1, ymm0
      0xC5, 0xF5, 0xD5, 0xC0,        // vpmullw ymm0, ymm1, ymm0
      0x66, 0x48, 0x0F, 0x7E, 0xC0,  // movq rax, xmm0
      0xC3,                          // ret
  };
  const auto avx_pe = build_regression_pe64(avx_code);
  auto avx_img = karyo::PEImage::load_bytes(avx_pe, "vpmull_test.exe");
  karyo::OverlayMap avx_ov = avx_img->base_overlay();
  auto verify_avx = [&](karyo::LiftedModule& mod, const char* label) {
    EXPECT_EQ(mod.to_ir_string().find("karyo.x86.userop."), std::string::npos) << label << ":\n" << mod.to_ir_string();
    auto coff = mod.emit_coff_object();
    ASSERT_FALSE(coff.empty()) << label;
    karyo::FunctionPatchSpec spec{0x140001000ULL, "vpmull_fn", std::move(coff)};
    auto [prep, patched_bytes] = karyo::PEPatcher::patch_pe_to_memory(avx_pe, {spec});
    auto patched_img = karyo::PEImage::load_bytes(patched_bytes, "vpmull_patched.exe");
    const uint64_t rcx = 0x123456789ABCDEF1ULL;
    const uint64_t rdx = 0x000300050007000BULL;
    uint64_t v = pmulld_ref(rdx, 0, rcx, 0).first;
    v = pmullw_ref(rdx, v);
    v = pmulld_ref(rdx, 0, v, 0).first;
    v = pmullw_ref(rdx, v);
    karyo::EmulationOptions eo;
    eo.initial_regs["RCX"] = rcx;
    eo.initial_regs["RDX"] = rdx;
    auto e2 = emu.emulate(*patched_img, 0x140001000ULL, nullptr, eo);
    ASSERT_TRUE(e2.halted_cleanly) << label << ": " << e2.error;
    EXPECT_EQ(e2.final_regs.at("rax"), v) << label;
  };
  auto avx_cfg = dis.build_cfg(avx_ov, 0x140001000ULL, {}, 64);
  auto avx_mod = lifter.lift_cfg(avx_cfg, avx_ov, "vpmull_fn", lopts);
  ASSERT_NE(avx_mod, nullptr);
  verify_avx(*avx_mod, "LLVMLifter-AVX");

  karyo::ConcolicExplorer avx_explorer(*avx_img, dis, lifter.sleigh());
  copts.func_name = "vpmull_fn";
  auto avx_crep = avx_explorer.explore(avx_ov, copts);
  ASSERT_NE(avx_crep.module, nullptr);
  verify_avx(*avx_crep.module, "ConcolicExplorer-AVX");

  // 3. Direct call followed by full SSE XMM0..XMM3 re-init must not leave dead upper ZMM
  //    @karyo.intrinsic.clobber_reg.i128 calls alive when only 128-bit XMM ops are used.
  {
    const std::vector<uint8_t> call_sse_code = {
        0x48, 0x83, 0xEC, 0x28,        // sub rsp, 0x28
        0xE8, 0x37, 0x00, 0x00, 0x00,  // call +0x37 (0x140001040)
        0x48, 0x83, 0xC4, 0x28,        // add rsp, 0x28
        0x48, 0x89, 0xC1,              // mov rcx, rax
        0x48, 0x8D, 0x50, 0x11,        // lea rdx, [rax+0x11]
        0x66, 0x48, 0x0F, 0x6E, 0xC1,  // movq xmm0, rcx
        0x66, 0x48, 0x0F, 0x6E, 0xCA,  // movq xmm1, rdx
        0x66, 0x0F, 0x6C, 0xC1,        // punpcklqdq xmm0, xmm1
        0x66, 0x0F, 0xEF, 0xC1,        // pxor xmm0, xmm1
        0x66, 0x48, 0x0F, 0x7E, 0xC0,  // movq rax, xmm0
        0x66, 0x0F, 0x73, 0xD8, 0x08,  // psrldq xmm0, 8
        0x66, 0x48, 0x0F, 0x7E, 0xC2,  // movq rdx, xmm0
        0x48, 0x31, 0xD0,              // xor rax, rdx
        0xC3,                          // ret
    };
    const auto call_pe = build_regression_pe64(call_sse_code);
    auto call_img = karyo::PEImage::load_bytes(call_pe, "call_sse_clobber.exe");
    karyo::OverlayMap call_ov = call_img->base_overlay();
    auto call_cfg = dis.build_cfg(call_ov, 0x140001000ULL, {}, 64);
    auto call_mod = lifter.lift_cfg(call_cfg, call_ov, "call_sse_fn", lopts);
    ASSERT_NE(call_mod, nullptr);
    for (const llvm::Function& f : call_mod->module()) {
      if (f.getName().starts_with(karyo::intrinsics::kClobberRegPrefix)) {
        EXPECT_TRUE(f.use_empty()) << "Live clobber_reg call survived in:\n" << call_mod->to_ir_string();
      }
    }
    EXPECT_FALSE(call_mod->emit_coff_object().empty());
  }
}

TEST(SleighLLVMTest, ConcolicRepMovsbCompactsStackAndEliminatesDeadEntryRegSpills) {
  // push rdi; push rsi; bounded rep movsb inside [rsp+0x10..rsp+0x40); pop rsi; pop rdi.
  // The bounded loop indices must not retain dead callee-saved @karyo.intrinsic.entry_reg spills.
  const std::vector<uint8_t> code = {
      0x48, 0x83, 0xEC, 0x40,        // sub rsp, 0x40
      0x48, 0x89, 0x0C, 0x24,        // mov [rsp], rcx
      0x48, 0x89, 0x54, 0x24, 0x08,  // mov [rsp+0x08], rdx
      0x4C, 0x89, 0x44, 0x24, 0x10,  // mov [rsp+0x10], r8
      0x4C, 0x89, 0x4C, 0x24, 0x18,  // mov [rsp+0x18], r9
      0x48, 0x89, 0x4C, 0x24, 0x20,  // mov [rsp+0x20], rcx
      0x48, 0x89, 0x54, 0x24, 0x28,  // mov [rsp+0x28], rdx
      0x4C, 0x89, 0x44, 0x24, 0x30,  // mov [rsp+0x30], r8
      0x4C, 0x89, 0x4C, 0x24, 0x38,  // mov [rsp+0x38], r9
      0x57,                          // push rdi
      0x56,                          // push rsi
      0x48, 0x8D, 0x7C, 0x24, 0x10,  // lea rdi, [rsp+0x10]
      0x48, 0x8D, 0x74, 0x24, 0x30,  // lea rsi, [rsp+0x30]
      0x48, 0x83, 0xE1, 0x0F,        // and rcx, 0x0F
      0xFC,                          // cld
      0xF3, 0xA4,                    // rep movsb
      0x5E,                          // pop rsi
      0x5F,                          // pop rdi
      0x10, 0xD5,                    // adc ch, dl (triggers byte-split RCX countdown)
      0x48, 0x8B, 0x04, 0x24,        // mov rax, [rsp]
      0x48, 0x03, 0x44, 0x24, 0x08,  // add rax, [rsp+0x08]
      0x48, 0x31, 0xC8,              // xor rax, rcx
      0x48, 0x83, 0xC4, 0x40,        // add rsp, 0x40
      0xC3,                          // ret
  };
  const auto pe = build_regression_pe64(code);
  auto img = karyo::PEImage::load_bytes(pe, "rep_movsb_ereg.exe");
  karyo::OverlayMap ov = img->base_overlay();
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::SleighEngine sleigh(karyo::Arch::X86_64);
  karyo::ConcolicExplorer explorer(*img, dis, sleigh);
  karyo::ConcolicOptions copts;
  copts.entry_va = 0x140001000ULL;
  copts.func_name = "rep_movsb_fn";
  copts.num_args = 4;
  copts.symbolic_regs = {"RCX", "RDX", "R8", "R9"};
  copts.post_opt.level = karyo::ConcolicOptLevel::Full;
  auto rep = explorer.explore(ov, copts);
  ASSERT_NE(rep.module, nullptr);

  const std::string ir = rep.module->to_ir_string();
  EXPECT_EQ(ir.find("karyo.intrinsic.entry_reg"), std::string::npos) << ir;
  // Compacted %karyo_cstack_frame must synchronize !karyo.local_frame bounds (never leave stale 64KB bounds).
  if (auto* nmd = rep.module->module().getNamedMetadata(karyo::intrinsics::kMdLocalFrame);
      nmd && nmd->getNumOperands() > 0) {
    auto* md = nmd->getOperand(0);
    ASSERT_GE(md->getNumOperands(), 5u);
    auto* lo_cm = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(md->getOperand(2).get());
    auto* hi_cm = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(md->getOperand(3).get());
    ASSERT_NE(lo_cm, nullptr);
    ASSERT_NE(hi_cm, nullptr);
    const uint64_t span = hi_cm->getZExtValue() - lo_cm->getZExtValue();
    EXPECT_LE(span, 256ULL) << "Stale uncompacted !karyo.local_frame span=" << span << "\n" << ir;
  }
  auto coff = rep.module->emit_coff_object();
  ASSERT_FALSE(coff.empty());

  karyo::FunctionPatchSpec spec{0x140001000ULL, "rep_movsb_fn", std::move(coff)};
  auto [prep, patched_bytes] = karyo::PEPatcher::patch_pe_to_memory(pe, {spec});
  auto patched_img = karyo::PEImage::load_bytes(patched_bytes, "rep_movsb_patched.exe");
  karyo::MicroEmulator emu(karyo::Arch::X86_64);
  for (uint64_t rcx : {0ULL, 1ULL, 2ULL, 7ULL, 15ULL, 0x105ULL}) {
    karyo::EmulationOptions eo;
    eo.initial_regs["RCX"] = rcx;
    eo.initial_regs["RDX"] = 0x1122334455667788ULL;
    eo.initial_regs["R8"] = 0xAABBCCDDEEFF0011ULL;
    eo.initial_regs["R9"] = 0x0102030405060708ULL;
    auto e1 = emu.emulate(*img, 0x140001000ULL, nullptr, eo);
    auto e2 = emu.emulate(*patched_img, 0x140001000ULL, nullptr, eo);
    ASSERT_TRUE(e1.halted_cleanly) << e1.error;
    ASSERT_TRUE(e2.halted_cleanly) << e2.error;
    EXPECT_EQ(e2.final_regs.at("rax"), e1.final_regs.at("rax")) << "rcx=" << rcx;
  }
}

TEST(SleighLLVMTest, RclRcrOneBitUpdatesOverflowFlagAndPreservesOtherwise) {
  karyo::Disassembler dis64(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter64(karyo::Arch::X86_64);
  karyo::LiftOptions opts;
  opts.opt_pipeline = "default<O2>";

  // Sets CF = (r8 & 1) and OF = (r9 & 1) without clobbering RCX or RDX:
  //   and r9d, 1; lea r10d, [r9+0x7e]; and r8d, 1; neg r8d; inc r10b
  const std::vector<uint8_t> setup = {
      0x41, 0x83, 0xE1, 0x01,  // and r9d, 1
      0x45, 0x8D, 0x51, 0x7E,  // lea r10d, [r9+0x7e]
      0x41, 0x83, 0xE0, 0x01,  // and r8d, 1
      0x41, 0xF7, 0xD8,        // neg r8d (CF = r8 & 1)
      0x41, 0xFE, 0xC2,        // inc r10b (OF = r9 & 1, preserves CF)
  };
  // Reads OF into RAX: seto al; movzx eax, al; ret
  const std::vector<uint8_t> epilogue = {0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3};

  auto make_seq = [&](const std::vector<uint8_t>& body) {
    std::vector<uint8_t> out = setup;
    out.insert(out.end(), body.begin(), body.end());
    out.insert(out.end(), epilogue.begin(), epilogue.end());
    return out;
  };

  struct RotCase {
    const char* name;
    std::vector<uint8_t> body;
    const char* expected_ir;
  };

  const std::vector<RotCase> cases64 = {
      // Immediate count == 1 (and masked count == 1 via 33 / 65) across 8/16/32/64-bit reg & mem
      {"rcl_r8_imm1",
       {0xC0, 0xD2, 0x01},  // rcl dl, 1
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %b7 = lshr i64 %rdx, 7
           %b6 = lshr i64 %rdx, 6
           %x = xor i64 %b7, %b6
           %res = and i64 %x, 1
           ret i64 %res
         }
       )"},
      {"rcl_r8_imm33",
       {0xC0, 0xD2, 0x21},  // rcl dl, 33  (33 & 0x1F == 1)
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %b7 = lshr i64 %rdx, 7
           %b6 = lshr i64 %rdx, 6
           %x = xor i64 %b7, %b6
           %res = and i64 %x, 1
           ret i64 %res
         }
       )"},
      {"rcl_r16_imm1",
       {0x66, 0xC1, 0xD2, 0x01},  // rcl dx, 1
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %b15 = lshr i64 %rdx, 15
           %b14 = lshr i64 %rdx, 14
           %x = xor i64 %b15, %b14
           %res = and i64 %x, 1
           ret i64 %res
         }
       )"},
      {"rcl_r32_imm1",
       {0xC1, 0xD2, 0x01},  // rcl edx, 1
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %b31 = lshr i64 %rdx, 31
           %b30 = lshr i64 %rdx, 30
           %x = xor i64 %b31, %b30
           %res = and i64 %x, 1
           ret i64 %res
         }
       )"},
      {"rcl_r64_imm1",
       {0x48, 0xC1, 0xD2, 0x01},  // rcl rdx, 1
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %b63 = lshr i64 %rdx, 63
           %b62 = lshr i64 %rdx, 62
           %x = xor i64 %b63, %b62
           %res = and i64 %x, 1
           ret i64 %res
         }
       )"},
      {"rcl_r64_imm65",
       {0x48, 0xC1, 0xD2, 0x41},  // rcl rdx, 65 (65 & 0x3F == 1)
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %b63 = lshr i64 %rdx, 63
           %b62 = lshr i64 %rdx, 62
           %x = xor i64 %b63, %b62
           %res = and i64 %x, 1
           ret i64 %res
         }
       )"},
      {"rcl_r64_imm0_preserves_of",
       {0x48, 0xC1, 0xD2, 0x00},  // rcl rdx, 0
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %res = and i64 %r9, 1
           ret i64 %res
         }
       )"},
      {"rcr_r8_imm1",
       {0xC0, 0xDA, 0x01},  // rcr dl, 1
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %b7 = lshr i64 %rdx, 7
           %x = xor i64 %b7, %r8
           %res = and i64 %x, 1
           ret i64 %res
         }
       )"},
      {"rcr_r16_imm1",
       {0x66, 0xC1, 0xDA, 0x01},  // rcr dx, 1
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %b15 = lshr i64 %rdx, 15
           %x = xor i64 %b15, %r8
           %res = and i64 %x, 1
           ret i64 %res
         }
       )"},
      {"rcr_r32_imm1",
       {0xC1, 0xDA, 0x01},  // rcr edx, 1
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %b31 = lshr i64 %rdx, 31
           %x = xor i64 %b31, %r8
           %res = and i64 %x, 1
           ret i64 %res
         }
       )"},
      {"rcr_r64_imm1",
       {0x48, 0xC1, 0xDA, 0x01},  // rcr rdx, 1
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %b63 = lshr i64 %rdx, 63
           %x = xor i64 %b63, %r8
           %res = and i64 %x, 1
           ret i64 %res
         }
       )"},
      {"rcr_m8_imm1",
       {0x88, 0x54, 0x24, 0xF8, 0xC0, 0x5C, 0x24, 0xF8, 0x01},  // mov [rsp-8], dl; rcr byte ptr [rsp-8], 1
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %b7 = lshr i64 %rdx, 7
           %x = xor i64 %b7, %r8
           %res = and i64 %x, 1
           ret i64 %res
         }
       )"},
      // Dynamic CL across 8/16/32/64-bit reg, mem, and self-CL (`rcl cl, cl`)
      {"rcl_r8_cl",
       {0xD2, 0xD2},  // rcl dl, cl
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %cnt = and i64 %rcx, 31
           %is1 = icmp eq i64 %cnt, 1
           %b7 = lshr i64 %rdx, 7
           %b6 = lshr i64 %rdx, 6
           %x = xor i64 %b7, %b6
           %new_of = and i64 %x, 1
           %old_of = and i64 %r9, 1
           %res = select i1 %is1, i64 %new_of, i64 %old_of
           ret i64 %res
         }
       )"},
      {"rcl_r16_cl",
       {0x66, 0xD3, 0xD2},  // rcl dx, cl
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %cnt = and i64 %rcx, 31
           %is1 = icmp eq i64 %cnt, 1
           %b15 = lshr i64 %rdx, 15
           %b14 = lshr i64 %rdx, 14
           %x = xor i64 %b15, %b14
           %new_of = and i64 %x, 1
           %old_of = and i64 %r9, 1
           %res = select i1 %is1, i64 %new_of, i64 %old_of
           ret i64 %res
         }
       )"},
      {"rcl_r32_cl",
       {0xD3, 0xD2},  // rcl edx, cl
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %cnt = and i64 %rcx, 31
           %is1 = icmp eq i64 %cnt, 1
           %b31 = lshr i64 %rdx, 31
           %b30 = lshr i64 %rdx, 30
           %x = xor i64 %b31, %b30
           %new_of = and i64 %x, 1
           %old_of = and i64 %r9, 1
           %res = select i1 %is1, i64 %new_of, i64 %old_of
           ret i64 %res
         }
       )"},
      {"rcl_r64_cl",
       {0x48, 0xD3, 0xD2},  // rcl rdx, cl
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %cnt = and i64 %rcx, 63
           %is1 = icmp eq i64 %cnt, 1
           %b63 = lshr i64 %rdx, 63
           %b62 = lshr i64 %rdx, 62
           %x = xor i64 %b63, %b62
           %new_of = and i64 %x, 1
           %old_of = and i64 %r9, 1
           %res = select i1 %is1, i64 %new_of, i64 %old_of
           ret i64 %res
         }
       )"},
      {"rcr_r8_cl",
       {0xD2, 0xDA},  // rcr dl, cl
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %cnt = and i64 %rcx, 31
           %is1 = icmp eq i64 %cnt, 1
           %b7 = lshr i64 %rdx, 7
           %x = xor i64 %b7, %r8
           %new_of = and i64 %x, 1
           %old_of = and i64 %r9, 1
           %res = select i1 %is1, i64 %new_of, i64 %old_of
           ret i64 %res
         }
       )"},
      {"rcr_r64_cl",
       {0x48, 0xD3, 0xDA},  // rcr rdx, cl
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %cnt = and i64 %rcx, 63
           %is1 = icmp eq i64 %cnt, 1
           %b63 = lshr i64 %rdx, 63
           %x = xor i64 %b63, %r8
           %new_of = and i64 %x, 1
           %old_of = and i64 %r9, 1
           %res = select i1 %is1, i64 %new_of, i64 %old_of
           ret i64 %res
         }
       )"},
      {"rcl_m64_cl",
       {0x48, 0x89, 0x54, 0x24, 0xF8, 0x48, 0xD3, 0x54, 0x24, 0xF8},  // mov [rsp-8], rdx; rcl qword [rsp-8], cl
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %cnt = and i64 %rcx, 63
           %is1 = icmp eq i64 %cnt, 1
           %b63 = lshr i64 %rdx, 63
           %b62 = lshr i64 %rdx, 62
           %x = xor i64 %b63, %b62
           %new_of = and i64 %x, 1
           %old_of = and i64 %r9, 1
           %res = select i1 %is1, i64 %new_of, i64 %old_of
           ret i64 %res
         }
       )"},
      {"rcr_m32_cl",
       {0x89, 0x54, 0x24, 0xF8, 0xD3, 0x5C, 0x24, 0xF8},  // mov [rsp-8], edx; rcr dword [rsp-8], cl
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %cnt = and i64 %rcx, 31
           %is1 = icmp eq i64 %cnt, 1
           %b31 = lshr i64 %rdx, 31
           %x = xor i64 %b31, %r8
           %new_of = and i64 %x, 1
           %old_of = and i64 %r9, 1
           %res = select i1 %is1, i64 %new_of, i64 %old_of
           ret i64 %res
         }
       )"},
      {"rcl_cl_cl",
       {0xD2, 0xD1},  // rcl cl, cl (destination aliases count register)
       R"(
         define i64 @exp(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
           %cnt = and i64 %rcx, 31
           %is1 = icmp eq i64 %cnt, 1
           %b7 = lshr i64 %rcx, 7
           %b6 = lshr i64 %rcx, 6
           %x = xor i64 %b7, %b6
           %new_of = and i64 %x, 1
           %old_of = and i64 %r9, 1
           %res = select i1 %is1, i64 %new_of, i64 %old_of
           ret i64 %res
         }
       )"},
  };

  for (const auto& tc : cases64) {
    karyo::OverlayMap ov;
    ov.add_region(0x140001000ULL, make_seq(tc.body), karyo::MemoryMutability::Constant);
    auto lifted = lifter64.lift_cfg(dis64.build_cfg(ov, 0x140001000ULL), ov, tc.name, opts);
    std::string err;
    ASSERT_TRUE(lifted->verify(&err)) << tc.name << ": " << err;
    auto expected = karyo::LiftedModule::from_ir(tc.expected_ir, karyo::Arch::X86_64);
    ASSERT_NE(expected, nullptr) << tc.name;
    auto proof = karyo::SmtEngine::verify_equiv(*lifted, *expected);
    EXPECT_TRUE(proof.equivalent) << tc.name << " failed SMT equiv: " << proof.reason << "\nIR:\n"
                                  << lifted->to_ir_string();
  }

  // x86-32 coverage: register + memory RCL/RCR with CL and imm8 == 1
  karyo::Disassembler dis32(karyo::Arch::X86);
  karyo::LLVMLifter lifter32(karyo::Arch::X86);
  const std::vector<RotCase> cases32 = {
      // mov eax, edx; and eax, 1; neg eax (CF=edx&1, OF=0); rcl edx, cl; seto al; movzx eax, al; ret
      {"x86_rcl_r32_cl",
       {0x89, 0xD0, 0x83, 0xE0, 0x01, 0xF7, 0xD8, 0xD3, 0xD2, 0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3},
       R"(
         define x86_fastcallcc i32 @exp32(i32 inreg %ecx, i32 inreg %edx) {
           %cnt = and i32 %ecx, 31
           %is1 = icmp eq i32 %cnt, 1
           %b31 = lshr i32 %edx, 31
           %b30 = lshr i32 %edx, 30
           %x = xor i32 %b31, %b30
           %new_of = and i32 %x, 1
           %res = select i1 %is1, i32 %new_of, i32 0
           ret i32 %res
         }
       )"},
      // mov [esp-4], ecx; mov eax, edx; and eax, 1; neg eax; rcr dword [esp-4], 1; seto al; movzx eax, al; ret
      {"x86_rcr_m32_imm1",
       {0x89, 0x4C, 0x24, 0xFC, 0x89, 0xD0, 0x83, 0xE0, 0x01, 0xF7, 0xD8, 0xC1,
        0x5C, 0x24, 0xFC, 0x01, 0x0F, 0x90, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3},
       R"(
         define x86_fastcallcc i32 @exp32(i32 inreg %ecx, i32 inreg %edx) {
           %b31 = lshr i32 %ecx, 31
           %x = xor i32 %b31, %edx
           %res = and i32 %x, 1
           ret i32 %res
         }
       )"},
  };
  for (const auto& tc : cases32) {
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, tc.body, karyo::MemoryMutability::Constant);
    auto lifted = lifter32.lift_cfg(dis32.build_cfg(ov, 0x00401000ULL), ov, tc.name, opts);
    std::string err;
    ASSERT_TRUE(lifted->verify(&err)) << tc.name << ": " << err;
    auto expected = karyo::LiftedModule::from_ir(tc.expected_ir, karyo::Arch::X86);
    ASSERT_NE(expected, nullptr) << tc.name;
    auto proof = karyo::SmtEngine::verify_equiv(*lifted, *expected);
    EXPECT_TRUE(proof.equivalent) << tc.name << " failed SMT equiv: " << proof.reason << "\nIR:\n"
                                  << lifted->to_ir_string();
  }
}

TEST(SleighLLVMTest, SegmentTagPreservedAcrossIntraInsnCbranch) {
  auto count_addrspace_mem_ops = [](const llvm::Module& mod, unsigned target_as, bool count_loads, bool count_stores) {
    size_t n = 0;
    for (const auto& F : mod) {
      for (const auto& BB : F) {
        for (const auto& I : BB) {
          if (count_loads) {
            if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I); ld && ld->getPointerAddressSpace() == target_as) {
              ++n;
            }
          }
          if (count_stores) {
            if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(&I); st && st->getPointerAddressSpace() == target_as) {
              ++n;
            }
          }
        }
      }
    }
    return n;
  };

  // 1. Real x86-64 GS:-prefixed CMPXCHG / CMPXCHG16B instructions must keep addrspace(256) on the
  //    post-CBRANCH store instead of dropping to NULL-page addrspace(1).
  {
    karyo::Disassembler dis64(karyo::Arch::X86_64);
    karyo::LLVMLifter lifter64(karyo::Arch::X86_64);
    karyo::LiftOptions opts;
    opts.opt_pipeline = "default<O2>";
    const std::vector<std::pair<const char*, std::vector<uint8_t>>> seg_cases64 = {
        {"cmpxchg_gs_abs", {0x65, 0x48, 0x0F, 0xB1, 0x14, 0x25, 0x30, 0x00, 0x00, 0x00, 0xC3}},
        {"cmpxchg_gs_reg_disp", {0x65, 0x48, 0x0F, 0xB1, 0x51, 0x30, 0xC3}},
        {"cmpxchg16b_gs_reg_disp", {0x65, 0x48, 0x0F, 0xC7, 0x49, 0x30, 0xC3}},
    };
    for (const auto& [name, code] : seg_cases64) {
      karyo::OverlayMap ov;
      ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant);
      auto lm = lifter64.lift_cfg(dis64.build_cfg(ov, 0x140001000ULL), ov, name, opts);
      ASSERT_NE(lm, nullptr) << name;
      std::string err;
      ASSERT_TRUE(lm->verify(&err)) << name << ": " << err;
      EXPECT_GE(count_addrspace_mem_ops(lm->module(), karyo::kX64GsAS, true, false), 1u)
          << name << " missing gs: load:\n"
          << lm->to_ir_string();
      EXPECT_GE(count_addrspace_mem_ops(lm->module(), karyo::kX64GsAS, false, true), 1u)
          << name << " missing gs: store after intra-insn CBRANCH:\n"
          << lm->to_ir_string();
      EXPECT_EQ(count_addrspace_mem_ops(lm->module(), 1u, false, true), 0u)
          << name << " leaked flat addrspace(1) store:\n"
          << lm->to_ir_string();
    }
  }

  // 2. Real x86-32 FS:-prefixed CMPXCHG / CMPXCHG8B instructions must keep addrspace(257) on the
  //    post-CBRANCH store.
  {
    karyo::Disassembler dis32(karyo::Arch::X86);
    karyo::LLVMLifter lifter32(karyo::Arch::X86);
    karyo::LiftOptions opts;
    opts.opt_pipeline = "default<O2>";
    const std::vector<std::pair<const char*, std::vector<uint8_t>>> seg_cases32 = {
        {"cmpxchg_fs_reg_disp", {0x64, 0x0F, 0xB1, 0x51, 0x30, 0xC3}},
        {"cmpxchg8b_fs_reg_disp", {0x64, 0x0F, 0xC7, 0x49, 0x30, 0xC3}},
    };
    for (const auto& [name, code] : seg_cases32) {
      karyo::OverlayMap ov;
      ov.add_region(0x00401000ULL, code, karyo::MemoryMutability::Constant);
      auto lm = lifter32.lift_cfg(dis32.build_cfg(ov, 0x00401000ULL), ov, name, opts);
      ASSERT_NE(lm, nullptr) << name;
      std::string err;
      ASSERT_TRUE(lm->verify(&err)) << name << ": " << err;
      EXPECT_GE(count_addrspace_mem_ops(lm->module(), karyo::kX86FsAS, true, false), 1u)
          << name << " missing fs: load:\n"
          << lm->to_ir_string();
      EXPECT_GE(count_addrspace_mem_ops(lm->module(), karyo::kX86FsAS, false, true), 1u)
          << name << " missing fs: store after intra-insn CBRANCH:\n"
          << lm->to_ir_string();
      EXPECT_EQ(count_addrspace_mem_ops(lm->module(), 1u, false, true), 0u)
          << name << " leaked flat addrspace(1) store:\n"
          << lm->to_ir_string();
    }
  }

  // 3. Synthetic intra-instruction CFG soundness:
  //    (a) Diamond with distinct non-dominating GS offsets fails closed (no dominance violation).
  //    (b) Intra-instruction back-edge loop that overwrites a pre-loop GS unique kills its tag.
  //    (c) Intra-instruction back-edge loop that does NOT overwrite a pre-loop GS unique preserves addrspace(256).
  {
    constexpr karyo::VA kEntryVa = 0x140001000ULL;
    karyo::LLVMLifter lifter(karyo::Arch::X86_64);
    auto gs_vn = lifter.sleigh().register_varnode("GS_OFFSET");
    auto rax_vn = lifter.sleigh().register_varnode("RAX");
    auto rbx_vn = lifter.sleigh().register_varnode("RBX");
    auto rcx_vn = lifter.sleigh().register_varnode("RCX");
    auto rdx_vn = lifter.sleigh().register_varnode("RDX");
    auto rip_vn = lifter.sleigh().register_varnode("RIP");
    ASSERT_TRUE(gs_vn && rax_vn && rbx_vn && rcx_vn && rdx_vn && rip_vn);

    const karyo::PCodeVarnode space_id{karyo::VarnodeSpace::Const, 0, 4, ""};
    const karyo::PCodeVarnode u_ptr{karyo::VarnodeSpace::Unique, 0x9200, 8, ""};
    const karyo::PCodeVarnode u_val{karyo::VarnodeSpace::Unique, 0x9210, 8, ""};

    auto lift_synth = [&](const char* name, std::vector<karyo::PCodeOp> ops) {
      karyo::CFG cfg;
      cfg.entry_va = kEntryVa;
      karyo::BasicBlock bb;
      bb.start_va = kEntryVa;
      bb.end_va = kEntryVa + 1;
      bb.is_return_block = true;
      cfg.blocks[kEntryVa] = bb;

      karyo::PCodeInsn pi;
      pi.va = kEntryVa;
      pi.length = 1;
      pi.ops = std::move(ops);
      std::map<karyo::VA, karyo::PCodeBlock> pblocks;
      pblocks[kEntryVa].start_va = kEntryVa;
      pblocks[kEntryVa].insns.push_back(std::move(pi));

      karyo::OverlayMap ov;
      karyo::LiftOptions lopts;
      lopts.eliminate_dead_flags = false;
      auto lm = lifter.lift_pcode_cfg(cfg, pblocks, ov, name, lopts);
      EXPECT_NE(lm, nullptr) << name;
      if (lm) {
        std::string err;
        EXPECT_TRUE(lm->verify(&err)) << name << ": " << err;
      }
      return lm;
    };

    // (a) Diamond with distinct SSA offsets (`GS+rcx` vs `GS+rdx`) -> join load fails closed without dominance error.
    {
      auto lm = lift_synth("seg_diamond_diff_off",
                           {
                               karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_CBRANCH),
                                              std::nullopt,
                                              {karyo::PCodeVarnode{karyo::VarnodeSpace::Const, 3, 4, ""}, *rax_vn}},
                               karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_INT_ADD), u_ptr, {*gs_vn, *rcx_vn}},
                               karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_BRANCH),
                                              std::nullopt,
                                              {karyo::PCodeVarnode{karyo::VarnodeSpace::Const, 2, 4, ""}}},
                               karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_INT_ADD), u_ptr, {*gs_vn, *rdx_vn}},
                               karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_LOAD), u_val, {space_id, u_ptr}},
                               karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), *rax_vn, {u_val}},
                               karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_RETURN), std::nullopt, {*rip_vn}},
                           });
      EXPECT_EQ(count_addrspace_mem_ops(lm->module(), karyo::kX64GsAS, true, true), 0u) << lm->to_ir_string();
    }

    // (b) Intra-instruction backward loop overwriting `u_ptr` kills pre-loop GS tag at loop header.
    {
      auto lm = lift_synth(
          "seg_loop_overwrite",
          {
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_INT_ADD), u_ptr, {*gs_vn, *rcx_vn}},
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_LOAD), u_val, {space_id, u_ptr}},
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), u_ptr, {*rbx_vn}},
              karyo::PCodeOp{
                  static_cast<uint32_t>(ghidra::CPUI_CBRANCH),
                  std::nullopt,
                  {karyo::PCodeVarnode{karyo::VarnodeSpace::Const, static_cast<uint64_t>(-2), 8, ""}, *rax_vn}},
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), *rax_vn, {u_val}},
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_RETURN), std::nullopt, {*rip_vn}},
          });
      EXPECT_EQ(count_addrspace_mem_ops(lm->module(), karyo::kX64GsAS, true, true), 0u) << lm->to_ir_string();
    }

    // (c) Intra-instruction backward loop NOT overwriting `u_ptr` preserves pre-loop GS tag inside loop.
    {
      auto lm = lift_synth(
          "seg_loop_invariant",
          {
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_INT_ADD), u_ptr, {*gs_vn, *rcx_vn}},
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_STORE), std::nullopt, {space_id, u_ptr, *rdx_vn}},
              karyo::PCodeOp{
                  static_cast<uint32_t>(ghidra::CPUI_CBRANCH),
                  std::nullopt,
                  {karyo::PCodeVarnode{karyo::VarnodeSpace::Const, static_cast<uint64_t>(-1), 8, ""}, *rax_vn}},
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_RETURN), std::nullopt, {*rip_vn}},
          });
      ASSERT_NE(lm, nullptr);
      EXPECT_GE(count_addrspace_mem_ops(lm->module(), karyo::kX64GsAS, false, true), 1u) << lm->to_ir_string();
      EXPECT_EQ(count_addrspace_mem_ops(lm->module(), 1u, false, true), 0u) << lm->to_ir_string();
    }

    // (d) Irreducible multi-entry intra-instruction loop: forward branch skips GS def and jumps into
    //     loop body which back-edges to loop header; loop header must drop non-dominating GS tag.
    {
      auto lm = lift_synth(
          "seg_irreducible_loop",
          {
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), u_ptr, {*rbx_vn}},
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_CBRANCH),
                             std::nullopt,
                             {karyo::PCodeVarnode{karyo::VarnodeSpace::Const, 3, 4, ""}, *rax_vn}},
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_INT_ADD), u_ptr, {*gs_vn, *rcx_vn}},
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_LOAD), u_val, {space_id, u_ptr}},
              karyo::PCodeOp{
                  static_cast<uint32_t>(ghidra::CPUI_CBRANCH),
                  std::nullopt,
                  {karyo::PCodeVarnode{karyo::VarnodeSpace::Const, static_cast<uint64_t>(-1), 8, ""}, *rdx_vn}},
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_COPY), *rax_vn, {u_val}},
              karyo::PCodeOp{static_cast<uint32_t>(ghidra::CPUI_RETURN), std::nullopt, {*rip_vn}},
          });
      ASSERT_NE(lm, nullptr);
      EXPECT_EQ(count_addrspace_mem_ops(lm->module(), karyo::kX64GsAS, true, true), 0u) << lm->to_ir_string();
      EXPECT_GE(count_addrspace_mem_ops(lm->module(), 1u, true, false), 1u) << lm->to_ir_string();
    }
  }
}

TEST(SleighLLVMTest, MaskedShiftsAndFunnelShiftCanonicalization) {
  // 1. Direct emit_pcode_shl/lshr/ashr fast-path when count is provably < bitwidth
  //    (zero select/icmp boilerplate), while preserving the overshift guard when count can >= bw.
  {
    auto lm = std::make_unique<karyo::LiftedModule>(karyo::Arch::X86_64, "masked_shifts", 0x140001000ULL);
    auto& ctx = lm->context();
    auto* i64_ty = llvm::Type::getInt64Ty(ctx);
    auto* i8_ty = llvm::Type::getInt8Ty(ctx);
    auto* fn = llvm::Function::Create(llvm::FunctionType::get(i64_ty, {i64_ty, i8_ty}, false),
                                      llvm::Function::ExternalLinkage, "masked_fast", lm->module());
    auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
    llvm::IRBuilder<> b(bb);
    llvm::Value* cnt63 = b.CreateAnd(fn->getArg(1), b.getInt8(63));
    llvm::Value* s1 = karyo::emit_pcode_shl(b, fn->getArg(0), cnt63);
    llvm::Value* s2 = karyo::emit_pcode_lshr(b, s1, cnt63);
    llvm::Value* s3 = karyo::emit_pcode_ashr(b, s2, cnt63);
    b.CreateRet(s3);
    std::string verr;
    ASSERT_TRUE(lm->verify(&verr)) << verr;
    const std::string ir = lm->to_ir_string();
    EXPECT_EQ(ir.find("select "), std::string::npos) << ir;
    EXPECT_EQ(ir.find("icmp "), std::string::npos) << ir;

    // 8-bit shift with count masked to 31 (can be 8..31 >= 8): MUST keep overshift select guard!
    auto* fn8 = llvm::Function::Create(llvm::FunctionType::get(i8_ty, {i8_ty, i8_ty}, false),
                                       llvm::Function::ExternalLinkage, "unguarded_i8", lm->module());
    auto* bb8 = llvm::BasicBlock::Create(ctx, "entry", fn8);
    llvm::IRBuilder<> b8(bb8);
    llvm::Value* cnt31 = b8.CreateAnd(fn8->getArg(1), b8.getInt8(31));
    b8.CreateRet(karyo::emit_pcode_shl(b8, fn8->getArg(0), cnt31));
    ASSERT_TRUE(lm->verify(&verr)) << verr;
    EXPECT_NE(lm->to_ir_string().find("icmp ult i8"), std::string::npos) << lm->to_ir_string();
  }

  // 2. End-to-end lifted x86-64 variable-count rotates (8/16/32/64-bit) and funnel shifts (32/64-bit):
  //    must fold into llvm.fshl / llvm.fshr AND prove Bitwuzla SMT equivalence against raw lifter IR.
  struct RotateCase {
    const char* name;
    std::vector<uint8_t> code;
    const char* expected_intrinsic;
    bool expect_fold;
  };
  const std::vector<RotateCase> cases = {
      {"rol_r64_cl", {0x48, 0x89, 0xD0, 0x48, 0xD3, 0xC0, 0xC3}, "@llvm.fshl.i64", true},
      {"ror_r64_cl", {0x48, 0x89, 0xD0, 0x48, 0xD3, 0xC8, 0xC3}, "@llvm.fshr.i64", true},
      {"rol_r32_cl", {0x89, 0xD0, 0xD3, 0xC0, 0xC3}, "@llvm.fshl.i32", true},
      {"ror_r32_cl", {0x89, 0xD0, 0xD3, 0xC8, 0xC3}, "@llvm.fshr.i32", true},
      {"rol_r16_cl", {0x89, 0xD0, 0x66, 0xD3, 0xC0, 0xC3}, "@llvm.fshl.i16", true},
      {"ror_r16_cl", {0x89, 0xD0, 0x66, 0xD3, 0xC8, 0xC3}, "@llvm.fshr.i16", true},
      {"rol_r8_cl", {0x89, 0xD0, 0xD2, 0xC0, 0xC3}, "@llvm.fshl.i8", true},
      {"ror_r8_cl", {0x89, 0xD0, 0xD2, 0xC8, 0xC3}, "@llvm.fshr.i8", true},
      {"shld_r64_cl", {0x48, 0x89, 0xD0, 0x4C, 0x0F, 0xA5, 0xC0, 0xC3}, "@llvm.fshl.i64", true},
      {"shrd_r64_cl", {0x48, 0x89, 0xD0, 0x4C, 0x0F, 0xAD, 0xC0, 0xC3}, "@llvm.fshr.i64", true},
      {"shld_r32_cl", {0x89, 0xD0, 0x44, 0x0F, 0xA5, 0xC0, 0xC3}, "@llvm.fshl.i32", true},
      {"shrd_r32_cl", {0x89, 0xD0, 0x44, 0x0F, 0xAD, 0xC0, 0xC3}, "@llvm.fshr.i32", true},
      // 16-bit shld masks CL by 31 (>= 16): MUST NOT fold to llvm.fshl.i16!
      {"shld_r16_cl_neg", {0x89, 0xD0, 0x66, 0x44, 0x0F, 0xA5, 0xC0, 0xC3}, "@llvm.fshl.i16", false},
  };

  constexpr karyo::VA kEntryVa = 0x140001000ULL;
  karyo::Disassembler dis(karyo::Arch::X86_64);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    const auto pe = build_regression_pe64(tc.code);
    auto img = karyo::PEImage::load_bytes(pe, std::string(tc.name) + ".exe");
    auto cfg = dis.build_cfg(img->base_overlay(), kEntryVa);

    karyo::LiftOptions raw_opts;
    raw_opts.opt_pipeline = "";
    auto raw_mod = lifter.lift_cfg(cfg, img->base_overlay(), tc.name, raw_opts);
    raw_mod->run_passes("mem2reg,dce");
    // Raw pre-partial_reg_cleanup module keeps un-folded guarded shifts (non-tautological SMT baseline).
    EXPECT_EQ(raw_mod->to_ir_string().find("llvm.fsh"), std::string::npos) << raw_mod->to_ir_string();

    karyo::LiftOptions opt_opts;
    opt_opts.opt_pipeline = "instcombine<max-iterations=8;no-verify-fixpoint>,dce";
    auto opt_mod = lifter.lift_cfg(cfg, img->base_overlay(), tc.name, opt_opts);

    std::string verr;
    ASSERT_TRUE(opt_mod->verify(&verr)) << verr;
    const std::string ir = opt_mod->to_ir_string();
    if (tc.expect_fold) {
      EXPECT_NE(ir.find(tc.expected_intrinsic), std::string::npos) << ir;
    } else {
      EXPECT_EQ(ir.find(tc.expected_intrinsic), std::string::npos) << ir;
    }

    auto eq = karyo::SmtEngine::verify_equiv(*raw_mod, *opt_mod);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason << "\nOPT IR:\n" << ir;
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT IR:\n" << ir;
  }

  // 3. Adversarial IR tests for try_fold_funnel_shift_or via partial_reg_cleanup:
  //    (a) Non-full-mod mask (c & 7 on i64) preserves the `& 7` mask (must NOT drop to bare %c).
  {
    const char* ir_submask = R"(
define i64 @submask(i64 noundef %a, i64 noundef %b, i64 noundef %c) {
  %m = and i64 %c, 7
  %s1 = shl i64 %a, %m
  %z = icmp eq i64 %m, 0
  %inv = sub i64 64, %m
  %safe = select i1 %z, i64 0, i64 %inv
  %sh2 = lshr i64 %b, %safe
  %s2 = select i1 %z, i64 0, i64 %sh2
  %r = or i64 %s1, %s2
  ret i64 %r
})";
    auto orig = karyo::LiftedModule::from_ir(ir_submask, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir_submask, karyo::Arch::X86_64);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    opt->run_passes("partial_reg_cleanup,dce");
    const std::string ir = opt->to_ir_string();
    EXPECT_NE(ir.find("@llvm.fshl.i64"), std::string::npos) << ir;
    EXPECT_NE(ir.find("and i64 %c, 7"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("freeze"), std::string::npos) << ir;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_EQ(eq.status, karyo::EquivStatus::Proven) << eq.reason;
    EXPECT_TRUE(eq.equivalent);
  }

  //    (b) Secondary operand `B != A` without `noundef` emits `freeze` (poison-on-zero-count guard),
  //        while `A == B` (rotate) emits zero `freeze`.
  {
    const char* ir_poison_guard = R"(
define i64 @shld_poison(i64 %a, i64 %b, i64 %c) {
  %m = and i64 %c, 63
  %s1 = shl i64 %a, %m
  %z = icmp eq i64 %m, 0
  %inv = sub i64 64, %m
  %safe = select i1 %z, i64 0, i64 %inv
  %sh2 = lshr i64 %b, %safe
  %s2 = select i1 %z, i64 0, i64 %sh2
  %r = or i64 %s1, %s2
  ret i64 %r
})";
    auto opt = karyo::LiftedModule::from_ir(ir_poison_guard, karyo::Arch::X86_64);
    ASSERT_NE(opt, nullptr);
    opt->run_passes("partial_reg_cleanup,dce");
    const std::string ir = opt->to_ir_string();
    EXPECT_NE(ir.find("@llvm.fshl.i64"), std::string::npos) << ir;
    EXPECT_NE(ir.find("freeze i64 %b"), std::string::npos) << ir;
  }

  //    (c) Unreachable trunc/zext cycle must terminate cleanly without hanging.
  {
    const char* ir_cycle = R"(
define i64 @unreachable_trunc_zext_cycle(i64 %a, i64 %b) {
entry:
  ret i64 0
dead:
  %t = trunc i64 %z to i32
  %z = zext i32 %t to i64
  %m = and i64 %z, 63
  %s1 = shl i64 %a, %m
  %is0 = icmp eq i64 %m, 0
  %inv = sub i64 64, %m
  %sh2 = lshr i64 %b, %inv
  %s2 = select i1 %is0, i64 0, i64 %sh2
  %r = or i64 %s1, %s2
  br label %dead
})";
    auto opt = karyo::LiftedModule::from_ir(ir_cycle, karyo::Arch::X86_64);
    ASSERT_NE(opt, nullptr);
    opt->run_passes("partial_reg_cleanup");
    std::string verr;
    EXPECT_TRUE(opt->verify(&verr)) << verr;
  }

  //    (c) Negative cases: wrong subtraction constant (`63 - m`) and non-zero select arm (`1`) must NOT fold.
  {
    const char* ir_bad_sub = R"(
define i64 @bad_sub(i64 noundef %a, i64 noundef %c) {
  %m = and i64 %c, 63
  %s1 = shl i64 %a, %m
  %z = icmp eq i64 %m, 0
  %inv = sub i64 63, %m
  %sh2 = lshr i64 %a, %inv
  %s2 = select i1 %z, i64 0, i64 %sh2
  %r = or i64 %s1, %s2
  ret i64 %r
})";
    auto opt = karyo::LiftedModule::from_ir(ir_bad_sub, karyo::Arch::X86_64);
    ASSERT_NE(opt, nullptr);
    opt->run_passes("partial_reg_cleanup,dce");
    EXPECT_EQ(opt->to_ir_string().find("llvm.fsh"), std::string::npos) << opt->to_ir_string();

    const char* ir_bad_zero = R"(
define i64 @bad_zero(i64 noundef %a, i64 noundef %c) {
  %m = and i64 %c, 63
  %s1 = shl i64 %a, %m
  %z = icmp eq i64 %m, 0
  %inv = sub i64 64, %m
  %sh2 = lshr i64 %a, %inv
  %s2 = select i1 %z, i64 1, i64 %sh2
  %r = or i64 %s1, %s2
  ret i64 %r
})";
    auto opt2 = karyo::LiftedModule::from_ir(ir_bad_zero, karyo::Arch::X86_64);
    ASSERT_NE(opt2, nullptr);
    opt2->run_passes("partial_reg_cleanup,dce");
    EXPECT_EQ(opt2->to_ir_string().find("llvm.fsh"), std::string::npos) << opt2->to_ir_string();
  }
}
