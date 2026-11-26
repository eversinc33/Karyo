#include <gtest/gtest.h>
#include <karyo/disasm.hpp>
#include <karyo/overlay.hpp>

TEST(DisasmCFGTest, DiamondCFGAndExtraEdgeResolution) {
  // x86-64 diamond function at 0x140001000:
  //   0x1000: test rcx, rcx        (48 85 c9)
  //   0x1003: jz +6 (-> 0x100b)    (74 06)
  //   0x1005: mov eax, 1           (b8 01 00 00 00)
  //   0x100a: ret                  (c3)
  //   0x100b: mov eax, 2           (b8 02 00 00 00)
  //   0x1010: ret                  (c3)
  std::vector<uint8_t> code = {
      0x48, 0x85, 0xC9,
      0x74, 0x06,
      0xB8, 0x01, 0x00, 0x00, 0x00,
      0xC3,
      0xB8, 0x02, 0x00, 0x00, 0x00,
      0xC3,
  };

  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant, ".text");

  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(ov, 0x140001000ULL);
  ASSERT_EQ(cfg.blocks.size(), 3u);
  EXPECT_TRUE(cfg.unresolved_indirect_blocks.empty());
  EXPECT_EQ(cfg.blocks.at(0x140001000ULL).successors.size(), 2u);
  EXPECT_TRUE(cfg.blocks.at(0x140001005ULL).is_return_block);
  EXPECT_TRUE(cfg.blocks.at(0x14000100BULL).is_return_block);

  // Indirect jump tracking + interleaved extra_edges resolution:
  //   0x2000: jmp rax    (ff e0)
  //   0x2010: mov eax, 7; ret
  karyo::OverlayMap ov2;
  ov2.add_region(0x140002000ULL, {0xFF, 0xE0}, karyo::MemoryMutability::Constant);
  ov2.add_region(0x140002010ULL, {0xB8, 0x07, 0x00, 0x00, 0x00, 0xC3},
                 karyo::MemoryMutability::Constant);

  auto cfg_unres = dis.build_cfg(ov2, 0x140002000ULL);
  ASSERT_EQ(cfg_unres.blocks.size(), 1u);
  ASSERT_EQ(cfg_unres.unresolved_indirect_blocks.size(), 1u);

  // Feed resolved indirect target back into CFG
  auto cfg_res = dis.build_cfg(ov2, 0x140002000ULL, {{0x140002000ULL, {0x140002010ULL}}});
  ASSERT_EQ(cfg_res.blocks.size(), 2u);
  EXPECT_TRUE(cfg_res.unresolved_indirect_blocks.empty());

  // Triage scoring: indirect branch scores higher than simple diamond
  auto score_clean = karyo::Disassembler::score_function(cfg, "clean");
  auto score_ind = karyo::Disassembler::score_function(cfg_unres, "vm_dispatch");
  EXPECT_GT(score_ind.obfuscation_score, score_clean.obfuscation_score);
}

TEST(DisasmCFGTest, EncodeDetourJmpRel32) {
  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto jmp = dis.encode_jmp_rel32(0x140001000ULL, 0x140005000ULL);
  ASSERT_EQ(jmp.size(), 5u);

  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, jmp, karyo::MemoryMutability::Constant);
  auto insn = dis.decode_one(ov, 0x140001000ULL);
  ASSERT_TRUE(insn.has_value());
  EXPECT_TRUE(insn->is_branch);
  EXPECT_FALSE(insn->is_conditional);
  ASSERT_TRUE(insn->direct_target.has_value());
  EXPECT_EQ(*insn->direct_target, 0x140005000ULL);
}
