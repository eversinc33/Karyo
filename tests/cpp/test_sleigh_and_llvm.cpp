#include <gtest/gtest.h>
#include <karyo/disasm.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/sleigh_engine.hpp>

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
